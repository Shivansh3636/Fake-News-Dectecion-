import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import numpy as np
import pickle
import os
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

class NewsDataset(Dataset):
    def __init__(self, texts, features, labels, tokenizer, max_length=512):
        self.texts = texts
        self.features = features
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts.iloc[idx])
        features = torch.tensor(self.features.iloc[idx].values, dtype=torch.float32)
        label = torch.tensor(self.labels.iloc[idx], dtype=torch.long)
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'features': features,
            'label': label
        }

class AdvancedFakeNewsDetector(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_features=4, num_classes=2, dropout_rate=0.3):
        super(AdvancedFakeNewsDetector, self).__init__()
        
        # BERT backbone
        self.bert = AutoModel.from_pretrained(model_name)
        self.bert_hidden_size = self.bert.config.hidden_size
        
        # BiLSTM layer for sequence modeling
        self.lstm = nn.LSTM(
            input_size=self.bert_hidden_size,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=dropout_rate,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=512,  # BiLSTM output size (256 * 2)
            num_heads=8,
            dropout=dropout_rate,
            batch_first=True
        )
        
        # Feature processing for numerical features
        self.feature_processor = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(512 + 32, 256),  # LSTM output + processed features
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization"""
        for module in [self.feature_processor, self.fusion, self.classifier]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
    
    def forward(self, input_ids, attention_mask, features):
        # BERT encoding
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = bert_output.last_hidden_state
        
        # BiLSTM processing
        lstm_output, _ = self.lstm(sequence_output)
        
        # Self-attention
        attended_output, _ = self.attention(lstm_output, lstm_output, lstm_output)
        
        # Global max pooling
        pooled_output = torch.max(attended_output, dim=1)[0]
        
        # Process numerical features
        processed_features = self.feature_processor(features)
        
        # Fusion
        combined = torch.cat([pooled_output, processed_features], dim=1)
        fused_output = self.fusion(combined)
        
        # Classification
        logits = self.classifier(fused_output)
        
        return logits

class EnsembleModel:
    def __init__(self):
        self.models = {}
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),
            stop_words='english'
        )
        
    def add_traditional_models(self, X_train_text, X_train_features, y_train):
        """Add traditional ML models to ensemble"""
        print("Training traditional ML models...")
        
        # TF-IDF features
        tfidf_features = self.tfidf_vectorizer.fit_transform(X_train_text)
        
        # Combine TF-IDF with numerical features
        combined_features = np.hstack([
            tfidf_features.toarray(),
            X_train_features.values
        ])
        
        # Random Forest
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        )
        self.models['random_forest'].fit(combined_features, y_train)
        
        # Gradient Boosting
        self.models['gradient_boosting'] = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=10,
            random_state=42
        )
        self.models['gradient_boosting'].fit(combined_features, y_train)
        
        # Logistic Regression
        self.models['logistic_regression'] = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        )
        self.models['logistic_regression'].fit(combined_features, y_train)
        
        print("Traditional models trained successfully!")
    
    def predict_traditional(self, X_text, X_features):
        """Get predictions from traditional models"""
        # TF-IDF features
        tfidf_features = self.tfidf_vectorizer.transform(X_text)
        
        # Combine features
        combined_features = np.hstack([
            tfidf_features.toarray(),
            X_features.values
        ])
        
        predictions = {}
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                predictions[name] = model.predict_proba(combined_features)[:, 1]
            else:
                predictions[name] = model.predict(combined_features)
        
        return predictions

class FakeNewsModelTrainer:
    def __init__(self, model_name='bert-base-uncased', device=None):
        self.model_name = model_name
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None
        self.ensemble = EnsembleModel()
        
        print(f"Using device: {self.device}")
    
    def load_data(self):
        """Load preprocessed data"""
        print("Loading preprocessed data...")
        
        X_train = pd.read_pickle('processed_data/X_train.pkl')
        X_val = pd.read_pickle('processed_data/X_val.pkl')
        X_test = pd.read_pickle('processed_data/X_test.pkl')
        y_train = pd.read_pickle('processed_data/y_train.pkl')
        y_val = pd.read_pickle('processed_data/y_val.pkl')
        y_test = pd.read_pickle('processed_data/y_test.pkl')
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_data_loaders(self, X_train, X_val, X_test, y_train, y_val, y_test, batch_size=16):
        """Create PyTorch data loaders"""
        print("Creating data loaders...")
        
        # Extract features for ensemble models
        feature_cols = ['title_length', 'text_length', 'word_count', 'subject_encoded']
        
        train_dataset = NewsDataset(
            X_train['processed_text'], 
            X_train[feature_cols], 
            y_train, 
            self.tokenizer
        )
        val_dataset = NewsDataset(
            X_val['processed_text'], 
            X_val[feature_cols], 
            y_val, 
            self.tokenizer
        )
        test_dataset = NewsDataset(
            X_test['processed_text'], 
            X_test[feature_cols], 
            y_test, 
            self.tokenizer
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader
    
    def initialize_model(self):
        """Initialize the advanced model"""
        print("Initializing advanced fake news detection model...")
        
        self.model = AdvancedFakeNewsDetector(
            model_name=self.model_name,
            num_features=4,
            num_classes=2,
            dropout_rate=0.3
        ).to(self.device)
        
        return self.model
    
    def save_model_info(self):
        """Save model architecture information"""
        os.makedirs('models', exist_ok=True)
        
        model_info = {
            'model_name': self.model_name,
            'architecture': 'BERT + BiLSTM + Attention + Feature Fusion',
            'device': str(self.device),
            'total_parameters': sum(p.numel() for p in self.model.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        }
        
        with open('models/model_info.pkl', 'wb') as f:
            pickle.dump(model_info, f)
        
        return model_info

def main():
    print("=== Advanced Fake News Detection Model Architecture ===")
    
    # Initialize trainer
    trainer = FakeNewsModelTrainer()
    
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.load_data()
    
    # Initialize model
    model = trainer.initialize_model()
    
    # Save model info
    model_info = trainer.save_model_info()
    
    print("\n=== Model Architecture Summary ===")
    for key, value in model_info.items():
        print(f"{key}: {value}")
    
    print("\nModel architecture setup completed!")

if __name__ == "__main__":
    main()
