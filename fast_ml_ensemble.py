import pandas as pd
import numpy as np
import pickle
import os
import time
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
import xgboost as xgb
import lightgbm as lgb
from scipy.sparse import hstack
import matplotlib.pyplot as plt
import seaborn as sns
from textstat import flesch_reading_ease, flesch_kincaid_grade
import re
import string
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class AdvancedFeatureExtractor:
    """Extract comprehensive features from text data"""
    
    def __init__(self):
        self.sentiment_words_positive = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'awesome', 
            'brilliant', 'outstanding', 'perfect', 'incredible', 'marvelous', 'superb'
        }
        self.sentiment_words_negative = {
            'bad', 'terrible', 'awful', 'horrible', 'disgusting', 'hate', 'worst', 
            'pathetic', 'stupid', 'ridiculous', 'disaster', 'failure', 'catastrophe'
        }
        self.urgency_words = {
            'breaking', 'urgent', 'alert', 'emergency', 'crisis', 'shocking', 'exclusive',
            'must', 'immediately', 'now', 'today', 'asap', 'quickly', 'rush'
        }
        self.fake_indicators = {
            'allegedly', 'reportedly', 'claims', 'sources say', 'rumor', 'unconfirmed',
            'leaked', 'insider', 'anonymous', 'shocking truth', "they don't want you to know"
        }
    
    def extract_readability_features(self, text):
        """Extract readability metrics"""
        if not text or len(text) < 10:
            return {
                'flesch_reading_ease': 0,
                'flesch_kincaid_grade': 0,
                'avg_sentence_length': 0,
                'avg_word_length': 0
            }
        
        try:
            sentences = re.split(r'[.!?]+', text)
            words = re.findall(r'\b\w+\b', text.lower())
            
            if not sentences or not words:
                return {
                    'flesch_reading_ease': 0,
                    'flesch_kincaid_grade': 0,
                    'avg_sentence_length': 0,
                    'avg_word_length': 0
                }
            
            avg_sentence_length = len(words) / max(len([s for s in sentences if s.strip()]), 1)
            avg_word_length = sum(len(word) for word in words) / len(words)
            
            return {
                'flesch_reading_ease': flesch_reading_ease(text),
                'flesch_kincaid_grade': flesch_kincaid_grade(text),
                'avg_sentence_length': avg_sentence_length,
                'avg_word_length': avg_word_length
            }
        except:
            return {
                'flesch_reading_ease': 0,
                'flesch_kincaid_grade': 0,
                'avg_sentence_length': 0,
                'avg_word_length': 0
            }
    
    def extract_linguistic_features(self, text):
        """Extract linguistic and stylistic features"""
        if not text:
            return {
                'exclamation_count': 0,
                'question_count': 0,
                'caps_ratio': 0,
                'digit_ratio': 0,
                'punctuation_ratio': 0,
                'sentiment_positive': 0,
                'sentiment_negative': 0,
                'urgency_score': 0,
                'fake_indicators': 0
            }
        
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        # Count features
        exclamation_count = text.count('!')
        question_count = text.count('?')
        caps_count = sum(1 for c in text if c.isupper())
        digit_count = sum(1 for c in text if c.isdigit())
        punct_count = sum(1 for c in text if c in string.punctuation)
        
        # Ratios
        text_len = len(text) if text else 1
        caps_ratio = caps_count / text_len
        digit_ratio = digit_count / text_len
        punctuation_ratio = punct_count / text_len
        
        # Sentiment features
        sentiment_positive = sum(1 for word in words if word in self.sentiment_words_positive)
        sentiment_negative = sum(1 for word in words if word in self.sentiment_words_negative)
        
        # Urgency and fake indicators
        urgency_score = sum(1 for word in words if word in self.urgency_words)
        fake_indicators = sum(1 for phrase in self.fake_indicators if phrase in text_lower)
        
        return {
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'caps_ratio': caps_ratio,
            'digit_ratio': digit_ratio,
            'punctuation_ratio': punctuation_ratio,
            'sentiment_positive': sentiment_positive,
            'sentiment_negative': sentiment_negative,
            'urgency_score': urgency_score,
            'fake_indicators': fake_indicators
        }
    
    def extract_structural_features(self, title, text):
        """Extract structural features"""
        features = {}
        
        # Length features
        features['title_length'] = len(title) if title else 0
        features['text_length'] = len(text) if text else 0
        features['title_word_count'] = len(title.split()) if title else 0
        features['text_word_count'] = len(text.split()) if text else 0
        
        # Ratio features
        total_length = features['title_length'] + features['text_length']
        features['title_text_ratio'] = features['title_length'] / max(total_length, 1)
        
        # Combined text features
        combined = f"{title} {text}" if title and text else (title or text or "")
        features['total_word_count'] = len(combined.split())
        features['unique_word_ratio'] = len(set(combined.lower().split())) / max(len(combined.split()), 1)
        
        return features
    
    def extract_all_features(self, df):
        """Extract all features for the dataset"""
        print("Extracting advanced features...")
        
        features_list = []
        
        for idx, row in df.iterrows():
            title = str(row.get('title', ''))
            text = str(row.get('processed_text', ''))
            combined = f"{title} {text}"
            
            # Extract different types of features
            readability = self.extract_readability_features(combined)
            linguistic = self.extract_linguistic_features(combined)
            structural = self.extract_structural_features(title, text)
            
            # Combine all features
            all_features = {**readability, **linguistic, **structural}
            
            # Add existing features if available
            for col in ['title_length', 'text_length', 'word_count', 'subject_encoded']:
                if col in df.columns:
                    all_features[f'orig_{col}'] = row[col]
            
            features_list.append(all_features)
            
            if (idx + 1) % 1000 == 0:
                print(f"Processed {idx + 1} samples...")
        
        features_df = pd.DataFrame(features_list)
        print(f"Extracted {len(features_df.columns)} features")
        return features_df

class FastMLEnsemble:
    """Fast ML ensemble with XGBoost, LightGBM, and other optimized algorithms"""
    
    def __init__(self):
        self.models = {}
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.feature_extractor = AdvancedFeatureExtractor()
        self.feature_names = []
    
    def create_text_features(self, texts, fit=True):
        """Create TF-IDF and Count vectorizer features"""
        print("Creating text features...")
        
        if fit:
            # TF-IDF with optimized parameters
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=5000,  # Reduced for speed
                ngram_range=(1, 3),
                stop_words='english',
                max_df=0.95,
                min_df=5,
                sublinear_tf=True
            )
            tfidf_features = self.tfidf_vectorizer.fit_transform(texts)
            
            # Count vectorizer for different perspective
            self.count_vectorizer = CountVectorizer(
                max_features=2000,
                ngram_range=(1, 2),
                stop_words='english',
                max_df=0.9,
                min_df=3
            )
            count_features = self.count_vectorizer.fit_transform(texts)
        else:
            tfidf_features = self.tfidf_vectorizer.transform(texts)
            count_features = self.count_vectorizer.transform(texts)
        
        return tfidf_features, count_features
    
    def prepare_features(self, df, fit=True):
        """Prepare all features for training"""
        print("Preparing features...")
        
        # Extract advanced features
        advanced_features = self.feature_extractor.extract_all_features(df)
        
        # Create text features
        texts = df['processed_text'].astype(str)
        tfidf_features, count_features = self.create_text_features(texts, fit=fit)
        
        # Combine all features
        combined_features = hstack([
            tfidf_features,
            count_features,
            advanced_features.values
        ])
        
        if fit:
            self.feature_names = (
                [f'tfidf_{i}' for i in range(tfidf_features.shape[1])] +
                [f'count_{i}' for i in range(count_features.shape[1])] +
                list(advanced_features.columns)
            )
        
        print(f"Total features: {combined_features.shape[1]}")
        return combined_features
    
    def train_models(self, X_train, y_train, X_val=None, y_val=None):
        """Train all models in the ensemble"""
        print("Training ensemble models...")
        
        # Convert to dense array for some models
        X_train_dense = X_train.toarray() if hasattr(X_train, 'toarray') else X_train
        X_val_dense = X_val.toarray() if X_val is not None and hasattr(X_val, 'toarray') else X_val
        
        # 1. XGBoost (optimized for speed)
        print("Training XGBoost...")
        self.models['xgboost'] = xgb.XGBClassifier(
            n_estimators=20,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss'
        )
        
        if X_val is not None:
            self.models['xgboost'].fit(
                X_train_dense, y_train,
                eval_set=[(X_val_dense, y_val)]
            )
        else:
            self.models['xgboost'].fit(X_train_dense, y_train)
        
        # 2. LightGBM (very fast)
        print("Training LightGBM...")
        self.models['lightgbm'] = lgb.LGBMClassifier(
            n_estimators=20,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        
        if X_val is not None:
            self.models['lightgbm'].fit(
                X_train_dense, y_train,
                eval_set=[(X_val_dense, y_val)],
                callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
            )
        else:
            self.models['lightgbm'].fit(X_train_dense, y_train)
        
        # 3. Random Forest (fast with limited trees)
        print("Training Random Forest...")
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        self.models['random_forest'].fit(X_train_dense, y_train)
        
        # 4. Logistic Regression (very fast)
        print("Training Logistic Regression...")
        self.models['logistic'] = LogisticRegression(
            C=1.0,
            max_iter=500,
            random_state=42,
            n_jobs=-1
        )
        self.models['logistic'].fit(X_train, y_train)  # Can handle sparse
        
        # 5. Voting Classifier (ensemble of ensembles)
        print("Creating meta-ensemble...")
        self.models['voting'] = VotingClassifier(
            estimators=[
                ('xgb', self.models['xgboost']),
                ('lgb', self.models['lightgbm']),
                ('rf', self.models['random_forest'])
            ],
            voting='soft',
            n_jobs=-1
        )
        self.models['voting'].fit(X_train_dense, y_train)
        
        print("All models trained successfully!")
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all models"""
        print("Evaluating models...")
        
        X_test_dense = X_test.toarray() if hasattr(X_test, 'toarray') else X_test
        results = {}
        
        for name, model in self.models.items():
            start_time = time.time()
            
            if name == 'logistic':
                # Logistic regression can handle sparse matrices
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)
            else:
                y_pred = model.predict(X_test_dense)
                y_pred_proba = model.predict_proba(X_test_dense)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_test, y_pred, average='weighted'
            )
            
            inference_time = time.time() - start_time
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'inference_time': inference_time,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
        
        return results
    
    def get_feature_importance(self, model_name='xgboost', top_k=20):
        """Get feature importance from tree-based models"""
        if model_name not in self.models or model_name == 'logistic':
            return None
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'feature_importance'):
            importance = model.feature_importance()
        else:
            return None
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names[:len(importance)],
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_k)
        
        return importance_df
    
    def save_ensemble(self, path='models/fast_ensemble.pkl'):
        """Save the trained ensemble"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        ensemble_data = {
            'models': self.models,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'count_vectorizer': self.count_vectorizer,
            'feature_extractor': self.feature_extractor,
            'feature_names': self.feature_names
        }
        
        with open(path, 'wb') as f:
            pickle.dump(ensemble_data, f)
        
        print(f"Ensemble saved to {path}")
    
    def load_ensemble(self, path='models/fast_ensemble.pkl'):
        """Load a trained ensemble"""
        with open(path, 'rb') as f:
            ensemble_data = pickle.load(f)
        
        self.models = ensemble_data['models']
        self.tfidf_vectorizer = ensemble_data['tfidf_vectorizer']
        self.count_vectorizer = ensemble_data['count_vectorizer']
        self.feature_extractor = ensemble_data['feature_extractor']
        self.feature_names = ensemble_data['feature_names']
        
        print(f"Ensemble loaded from {path}")

def plot_results(results):
    """Plot model comparison results"""
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    models = list(results.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for i, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        bars = axes[i].bar(models, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
        axes[i].set_title(f'{metric.replace("_", " ").title()}')
        axes[i].set_ylabel('Score')
        axes[i].set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{value:.4f}', ha='center', va='bottom')
        
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('models/ensemble_results.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main training function"""
    print("=== Fast ML Ensemble Training ===")
    
    # Load data
    print("Loading data...")
    X_train = pd.read_pickle('processed_data/X_train.pkl')
    X_val = pd.read_pickle('processed_data/X_val.pkl')
    X_test = pd.read_pickle('processed_data/X_test.pkl')
    y_train = pd.read_pickle('processed_data/y_train.pkl')
    y_val = pd.read_pickle('processed_data/y_val.pkl')
    y_test = pd.read_pickle('processed_data/y_test.pkl')
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Initialize ensemble
    ensemble = FastMLEnsemble()
    
    # Prepare features
    start_time = time.time()
    train_features = ensemble.prepare_features(X_train, fit=True)
    val_features = ensemble.prepare_features(X_val, fit=False)
    test_features = ensemble.prepare_features(X_test, fit=False)
    
    feature_time = time.time() - start_time
    print(f"Feature extraction completed in {feature_time:.2f} seconds")
    
    # Train models
    start_time = time.time()
    ensemble.train_models(train_features, y_train, val_features, y_val)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    
    # Evaluate models
    results = ensemble.evaluate_models(test_features, y_test)
    
    # Print results
    print("\n=== Model Performance ===")
    print("-" * 80)
    print(f"{'Model':<15} {'Accuracy':<10} {'Precision':<12} {'Recall':<10} {'F1-Score':<10} {'Time (s)':<10}")
    print("-" * 80)
    
    for model_name, metrics in results.items():
        print(f"{model_name:<15} {metrics['accuracy']:<10.4f} {metrics['precision']:<12.4f} "
              f"{metrics['recall']:<10.4f} {metrics['f1_score']:<10.4f} {metrics['inference_time']:<10.4f}")
    
    # Find best model
    best_model = max(results.keys(), key=lambda x: results[x]['f1_score'])
    print(f"\nBest model: {best_model} (F1-Score: {results[best_model]['f1_score']:.4f})")
    
    # Feature importance
    importance_df = ensemble.get_feature_importance('xgboost', top_k=20)
    if importance_df is not None:
        print(f"\nTop 20 Important Features (XGBoost):")
        print(importance_df.to_string(index=False))
    
    # Save ensemble
    ensemble.save_ensemble()
    
    # Plot results
    plot_results(results)
    
    print(f"\n=== Training Summary ===")
    print(f"Total training time: {training_time:.2f} seconds")
    print(f"Feature extraction time: {feature_time:.2f} seconds")
    print(f"Best model accuracy: {results[best_model]['accuracy']:.4f}")
    print("Ensemble saved successfully!")

if __name__ == "__main__":
    main()
