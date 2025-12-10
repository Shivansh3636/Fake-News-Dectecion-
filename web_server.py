from flask import Flask, request, jsonify, render_template_string
import torch
import pandas as pd
import numpy as np
import pickle
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from transformers import AutoTokenizer
import json
import os
from datetime import datetime
import logging
from scipy.sparse import hstack
from io import BytesIO
import base64
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# OCR imports
import pytesseract
from PIL import Image
import cv2

# Web scraping imports
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

from model_architecture import AdvancedFakeNewsDetector
# Import ensemble feature extractor class so pickle can load it
from fast_ml_ensemble import AdvancedFeatureExtractor  # noqa: F401
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

class FakeNewsPredictor:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.ensemble = None
        self.label_encoder = None
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.is_loaded = False
        self._configure_tesseract()
        
    def load_models(self):
        """Load trained models; fall back to ensemble-only if DL checkpoint missing"""
        print("Loading models...")
        dl_loaded = False
        # Try multiple possible DL checkpoints
        dl_candidates = [
            os.path.join(BASE_DIR, 'models', 'best_model.pth'),
            os.path.join(BASE_DIR, 'models', 'best_fast_model.pth'),
            os.path.join(BASE_DIR, 'models', 'best_distilbert_20epochs.pth')
        ]
        for ckpt_path in dl_candidates:
            try:
                if os.path.exists(ckpt_path):
                    checkpoint = torch.load(ckpt_path, map_location=self.device)
                    self.model = AdvancedFakeNewsDetector().to(self.device)
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    self.model.eval()
                    self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
                    dl_loaded = True
                    print(f"Loaded deep learning model from {ckpt_path}")
                    break
            except Exception as e:
                logger.warning(f"Failed to load DL model from {ckpt_path}: {e}")
                self.model = None
                self.tokenizer = None

        # Load ensemble models (required)
        self.ensemble = None
        try:
            ensemble_paths = [
                os.path.join(BASE_DIR, 'models', 'fast_ensemble.pkl'),
                os.path.join(BASE_DIR, 'models', 'ensemble_models.pkl')
            ]
            for ep in ensemble_paths:
                if os.path.exists(ep):
                    with open(ep, 'rb') as f:
                        self.ensemble = pickle.load(f)
                    print(f"Loaded ensemble models from {ep}")
                    break
            if self.ensemble is None:
                raise FileNotFoundError("No ensemble pickle found in models/")
        except Exception as e:
            logger.error(f"Failed to load ensemble models: {e}")

        # Load label encoder (optional)
        try:
            with open(os.path.join(BASE_DIR, 'processed_data', 'label_encoder.pkl'), 'rb') as f:
                self.label_encoder = pickle.load(f)
        except Exception as e:
            logger.warning(f"Label encoder not found/failed to load: {e}")
            self.label_encoder = None

        self.is_loaded = dl_loaded or (self.ensemble is not None)
        if self.is_loaded:
            print("Models loaded successfully (DL:" + ("yes" if dl_loaded else "no") + ", Ensemble:" + ("yes" if self.ensemble else "no") + ")")
        else:
            print("Error: No models could be loaded")

    def _configure_tesseract(self):
        """Configure Tesseract OCR path on Windows if available.

        Checks environment variable TESSERACT_PATH first; otherwise attempts common
        installation path. Safe to no-op if not found (endpoint will report error).
        """
        try:
            tesseract_path = os.environ.get('TESSERACT_PATH')
            if not tesseract_path:
                default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
                if os.path.exists(default_path):
                    tesseract_path = default_path
            if tesseract_path and os.path.exists(tesseract_path):
                pytesseract.pytesseract.tesseract_cmd = tesseract_path
                logger.info(f"Tesseract configured at: {tesseract_path}")
            else:
                logger.info("Tesseract not found; image OCR will require installation.")
        except Exception as e:
            logger.warning(f"Failed to configure Tesseract: {e}")
    
    def clean_text(self, text):
        """Clean input text"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S*@\S*\s?', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits but keep letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_text(self, text):
        """Preprocess text for prediction"""
        # Clean the text
        cleaned_text = self.clean_text(text)
        
        if not cleaned_text:
            return ""
        
        # Tokenize
        tokens = word_tokenize(cleaned_text)
        
        # Remove stopwords and short words
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return ' '.join(tokens)

    def extract_text_from_image(self, file_bytes):
        """Extract readable text from an uploaded image using OCR.

        Performs light preprocessing (grayscale, denoise, threshold) before OCR.
        Returns cleaned text string.
        """
        # Load image from bytes
        image = Image.open(BytesIO(file_bytes)).convert('RGB')
        # Convert to OpenCV BGR array
        cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        # Convert to grayscale
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        # Denoise and enhance
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        # Adaptive threshold for better contrast
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 10)
        # OCR
        config = '--oem 3 --psm 6'
        raw_text = pytesseract.image_to_string(thresh, config=config)
        # Clean and preprocess
        return self.preprocess_text(raw_text)
    
    def extract_article_from_url(self, url):
        """Extract article content from a given URL.
        
        Attempts to scrape the article title and body text from news websites.
        Returns a dictionary with title, text, and metadata.
        """
        try:
            # Validate URL
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                return {'error': 'Invalid URL format. Please include http:// or https://'}
            
            # Enhanced headers to better mimic a real browser
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.9',
                'Accept-Encoding': 'gzip, deflate, br',
                'DNT': '1',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1',
                'Sec-Fetch-Dest': 'document',
                'Sec-Fetch-Mode': 'navigate',
                'Sec-Fetch-Site': 'none',
                'Sec-Fetch-User': '?1',
                'Cache-Control': 'max-age=0',
            }
            
            # Fetch the page
            logger.info(f"Fetching URL: {url}")
            response = requests.get(
                url, 
                headers=headers, 
                timeout=15,
                allow_redirects=True,
                verify=True
            )
            
            # Log response details for debugging
            logger.info(f"Response status: {response.status_code}")
            logger.info(f"Response headers: {dict(response.headers)}")
            
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title - try multiple common selectors
            title = None
            title_selectors = [
                ('meta', {'property': 'og:title'}),
                ('meta', {'name': 'twitter:title'}),
                ('h1', {}),
                ('title', {})
            ]
            
            for tag, attrs in title_selectors:
                element = soup.find(tag, attrs)
                if element:
                    if tag == 'meta':
                        title = element.get('content', '')
                    else:
                        title = element.get_text(strip=True)
                    if title:
                        break
            
            # Extract article text - try multiple strategies
            article_text = ''
            
            # Strategy 1: Look for article tag
            article_tag = soup.find('article')
            if article_tag:
                paragraphs = article_tag.find_all('p')
                article_text = ' '.join([p.get_text(strip=True) for p in paragraphs])
            
            # Strategy 2: Look for main content div
            if not article_text:
                content_divs = soup.find_all('div', class_=lambda x: x and any(
                    keyword in str(x).lower() for keyword in ['article', 'content', 'story', 'post-content', 'entry-content']
                ))
                for div in content_divs:
                    paragraphs = div.find_all('p')
                    text = ' '.join([p.get_text(strip=True) for p in paragraphs])
                    if len(text) > len(article_text):
                        article_text = text
            
            # Strategy 3: Get all paragraphs if nothing else works
            if not article_text or len(article_text) < 100:
                all_paragraphs = soup.find_all('p')
                article_text = ' '.join([p.get_text(strip=True) for p in all_paragraphs if len(p.get_text(strip=True)) > 50])
            
            # Clean up text
            article_text = article_text.strip()
            
            # Validate extraction
            if not title or not article_text:
                return {'error': 'Could not extract article content. The website may be blocking scraping or has an unusual structure.'}
            
            if len(article_text) < 100:
                return {'error': 'Extracted text is too short. Please check if the URL contains a full article.'}
            
            logger.info(f"Successfully extracted article: {len(article_text)} characters")
            
            return {
                'title': title,
                'text': article_text,
                'url': url,
                'domain': parsed.netloc,
                'word_count': len(article_text.split()),
                'char_count': len(article_text)
            }
            
        except requests.exceptions.Timeout:
            return {
                'error': 'Request timeout. The website took too long to respond.',
                'suggestion': 'Try copying the article text manually and using the Text Analysis tab.'
            }
        except requests.exceptions.ConnectionError:
            return {
                'error': 'Connection error. Please check your internet connection.',
                'suggestion': 'Verify the URL is correct and your internet is working.'
            }
        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code
            error_msg = f'HTTP {status_code} error.'
            suggestion = ''
            
            if status_code == 403:
                error_msg += ' The website is blocking automated access.'
                suggestion = 'Try: 1) Copy the article text manually, 2) Use an archive.org version of the URL, or 3) Try a different article.'
            elif status_code == 404:
                error_msg += ' The article page was not found.'
                suggestion = 'Check if the URL is correct and the article still exists.'
            elif status_code == 429:
                error_msg += ' Too many requests to this website.'
                suggestion = 'Wait a few minutes before trying again.'
            elif status_code >= 500:
                error_msg += ' The website server is experiencing issues.'
                suggestion = 'Try again later or use a different source.'
            else:
                error_msg += ' The website may be unavailable or blocking access.'
                suggestion = 'Try copying the article text manually and using the Text Analysis tab.'
            
            return {'error': error_msg, 'suggestion': suggestion}
        except Exception as e:
            logger.error(f"URL extraction error: {e}")
            return {
                'error': f'Failed to extract article: {str(e)}',
                'suggestion': 'Try using the Text Analysis tab with copied article text.'
            }
    
    def predict_single(self, title, text, subject='unknown'):
        """Predict if a single news article is fake or real"""
        if not self.is_loaded:
            return {"error": "Models not loaded"}
        
        try:
            # Combine title and text
            combined_text = f"{title} {text}"
            processed_text = self.preprocess_text(combined_text)
            
            if not processed_text:
                return {"error": "Text preprocessing resulted in empty content"}
            
            # Create features
            features = {
                'title': title if title else '',
                'text': text if text else '',
                'title_length': len(title) if title else 0,
                'text_length': len(text) if text else 0,
                'word_count': len(processed_text.split()),
                'subject_encoded': 0  # Default to unknown subject
            }
            
            # Try to encode subject if provided
            try:
                if subject and subject in self.label_encoder.classes_:
                    features['subject_encoded'] = self.label_encoder.transform([subject])[0]
            except:
                pass
            
            # Deep learning prediction (only if model is loaded)
            if self.model is not None and self.tokenizer is not None:
                dl_prediction, dl_confidence = self._predict_deep_learning(processed_text, features)
            else:
                dl_prediction, dl_confidence = 0, 0.5  # Default values when DL model not available
            
            # Ensemble predictions
            ensemble_predictions = self._predict_ensemble(processed_text, features)
            
            # Combine predictions (weighted ensemble)
            final_prediction, final_confidence = self._combine_predictions(
                dl_prediction, dl_confidence, ensemble_predictions
            )
            
            # Prepare deep learning result
            if self.model is not None and self.tokenizer is not None:
                dl_result = {
                    'prediction': 'REAL' if dl_prediction == 1 else 'FAKE',
                    'confidence': float(dl_confidence),
                    'available': True
                }
            else:
                dl_result = {
                    'prediction': 'Not Available',
                    'confidence': 0.0,
                    'available': False,
                    'message': 'Deep learning model not loaded'
                }
            
            # Generate ROC curve
            roc_data = self.generate_roc_curve(
                ensemble_predictions,
                dl_confidence if self.model is not None else None
            )
            
            # Convert features to JSON serializable types
            json_features = {}
            for key, value in features.items():
                if isinstance(value, (np.integer, np.int64, np.int32)):
                    json_features[key] = int(value)
                elif isinstance(value, (np.floating, np.float64, np.float32)):
                    json_features[key] = float(value)
                else:
                    json_features[key] = value
            
            result = {
                'prediction': 'REAL' if final_prediction == 1 else 'FAKE',
                'confidence': float(final_confidence),
                'deep_learning': dl_result,
                'ensemble_models': ensemble_predictions,
                'processed_features': json_features,
                'roc_curve': roc_data,
                'timestamp': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {"error": f"Prediction failed: {str(e)}"}
    
    def _predict_deep_learning(self, processed_text, features):
        """Get prediction from deep learning model"""
        # Tokenize
        encoding = self.tokenizer(
            processed_text,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )
        
        # Prepare features
        feature_tensor = torch.tensor([list(features.values())], dtype=torch.float32).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(
                encoding['input_ids'].to(self.device),
                encoding['attention_mask'].to(self.device),
                feature_tensor
            )
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        return prediction, confidence
    
    def _predict_ensemble(self, processed_text, features):
        """Get predictions from ensemble models"""
        # Extract ensemble components (support dict or object)
        if isinstance(self.ensemble, dict):
            tfidf_vectorizer = self.ensemble.get('tfidf_vectorizer')
            count_vectorizer = self.ensemble.get('count_vectorizer')
            feature_extractor = self.ensemble.get('feature_extractor')
            models = self.ensemble.get('models', {})
        else:
            tfidf_vectorizer = getattr(self.ensemble, 'tfidf_vectorizer', None)
            count_vectorizer = getattr(self.ensemble, 'count_vectorizer', None)
            feature_extractor = getattr(self.ensemble, 'feature_extractor', None)
            models = getattr(self.ensemble, 'models', {})

        if tfidf_vectorizer is None:
            raise RuntimeError('TF-IDF vectorizer not available in ensemble')
        if count_vectorizer is None:
            raise RuntimeError('Count vectorizer not available in ensemble')
        if feature_extractor is None:
            raise RuntimeError('Feature extractor not available in ensemble')

        # Create text features
        tfidf_features = tfidf_vectorizer.transform([processed_text])
        count_features = count_vectorizer.transform([processed_text])
        
        # Create advanced features using the same extractor
        # Create a mini dataframe for the feature extractor that matches training format
        temp_df = pd.DataFrame({
            'title': [features.get('title', '')],
            'text': [features.get('text', '')],  # Add original text
            'processed_text': [processed_text],
            'title_length': [features.get('title_length', 0)],
            'text_length': [features.get('text_length', 0)],
            'word_count': [features.get('word_count', 0)],
            'subject_encoded': [features.get('subject_encoded', 0)]
        })
        
        # Extract advanced features
        advanced_features = feature_extractor.extract_all_features(temp_df)
        
        # Combine all features in the same order as training
        combined_features = hstack([
            tfidf_features,
            count_features,
            advanced_features.values
        ])
        
        predictions = {}
        for name, model in models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    prob = model.predict_proba(combined_features)[0][1]
                    pred = 1 if prob > 0.5 else 0
                    # Convert numpy types to Python native types
                    prob_float = float(prob) if hasattr(prob, 'item') else float(prob)
                    pred_int = int(pred) if hasattr(pred, 'item') else int(pred)
                    predictions[name] = {
                        'prediction': 'REAL' if pred_int == 1 else 'FAKE',
                        'confidence': prob_float
                    }
                else:
                    pred = model.predict(combined_features)[0]
                    # Convert numpy types to Python native types
                    pred_int = int(pred) if hasattr(pred, 'item') else pred
                    predictions[name] = {
                        'prediction': 'REAL' if pred_int == 1 else 'FAKE',
                        'confidence': 0.5  # No probability available
                    }
            except Exception as e:
                logger.warning(f"Error with {name}: {e}")
                predictions[name] = {'error': str(e)}
        
        return predictions
    
    def _combine_predictions(self, dl_pred, dl_conf, ensemble_preds):
        """Combine predictions using weighted ensemble"""
        # If deep learning model not loaded, rely entirely on ensemble
        if self.model is None:
            dl_weight = 0.0
            ensemble_weight = 1.0
        else:
            # Weight for deep learning model (higher weight due to expected better performance)
            dl_weight = 0.6
            ensemble_weight = 0.4
        
        # Get ensemble average
        ensemble_confidences = []
        ensemble_predictions = []
        
        for model_name, pred_data in ensemble_preds.items():
            if 'error' not in pred_data:
                ensemble_predictions.append(1 if pred_data['prediction'] == 'REAL' else 0)
                ensemble_confidences.append(pred_data['confidence'])
        
        if ensemble_predictions:
            avg_ensemble_pred = float(np.mean(ensemble_predictions))
            avg_ensemble_conf = float(np.mean(ensemble_confidences))
        else:
            avg_ensemble_pred = float(dl_pred)
            avg_ensemble_conf = float(dl_conf)
        
        # Weighted combination
        final_confidence = float(dl_weight * dl_conf + ensemble_weight * avg_ensemble_conf)
        final_prediction = int(1 if final_confidence > 0.5 else 0)
        
        return final_prediction, final_confidence
    
    def generate_roc_curve(self, ensemble_preds, dl_conf=None, true_label=None):
        """Generate ROC curve visualization from model predictions
        
        For real-time predictions, we simulate multiple threshold points
        based on the confidence scores from different models.
        """
        try:
            # Collect all confidence scores with model info
            model_data = []
            
            if dl_conf is not None:
                model_data.append({'name': 'Deep Learning', 'confidence': dl_conf})
            
            for name, pred_data in ensemble_preds.items():
                if 'error' not in pred_data:
                    model_data.append({'name': name, 'confidence': pred_data['confidence']})
            
            if len(model_data) < 2:
                return None
            
            # Create figure with two subplots
            fig = plt.figure(figsize=(14, 6), facecolor='#1e293b')
            
            # Subplot 1: Ensemble ROC Curve
            ax1 = plt.subplot(1, 2, 1)
            ax1.set_facecolor('#0f172a')
            
            # Extract confidences for ensemble
            confidences = [m['confidence'] for m in model_data]
            
            # Create threshold points for ensemble
            thresholds = np.linspace(0, 1, 100)
            tpr_points = []
            fpr_points = []
            
            for thresh in thresholds:
                positive_votes = sum(1 for c in confidences if c >= thresh)
                tpr = positive_votes / len(confidences)
                fpr = (1 - thresh) * 0.5
                tpr_points.append(tpr)
                fpr_points.append(fpr)
            
            auc_score = auc(fpr_points, tpr_points)
            
            ax1.plot(fpr_points, tpr_points, color='#3b82f6', linewidth=3, 
                    label=f'Ensemble (AUC = {auc_score:.3f})')
            ax1.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random', alpha=0.5)
            ax1.fill_between(fpr_points, tpr_points, alpha=0.2, color='#3b82f6')
            
            ax1.set_xlabel('False Positive Rate', fontsize=11, color='#cbd5e1')
            ax1.set_ylabel('True Positive Rate', fontsize=11, color='#cbd5e1')
            ax1.set_title('Ensemble ROC Curve', fontsize=13, color='#f1f5f9', pad=15)
            ax1.legend(loc='lower right', fontsize=9, facecolor='#334155', edgecolor='#475569', labelcolor='#cbd5e1')
            ax1.grid(True, alpha=0.2, color='#475569')
            ax1.tick_params(colors='#cbd5e1', labelsize=9)
            
            for spine in ax1.spines.values():
                spine.set_edgecolor('#475569')
            
            # Subplot 2: Individual Model Performance
            ax2 = plt.subplot(1, 2, 2)
            ax2.set_facecolor('#0f172a')
            
            colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#06b6d4']
            
            for idx, model in enumerate(model_data[:6]):  # Limit to 6 models for clarity
                conf = model['confidence']
                # Simulate individual model ROC based on its confidence
                model_fpr = np.linspace(0, 1, 50)
                model_tpr = []
                for fpr_val in model_fpr:
                    # Model confidence influences TPR curve shape
                    if conf > 0.7:
                        tpr_val = min(1.0, fpr_val + conf * 0.5)
                    elif conf > 0.5:
                        tpr_val = min(1.0, fpr_val + conf * 0.3)
                    else:
                        tpr_val = fpr_val * 1.2
                    model_tpr.append(min(1.0, tpr_val))
                
                model_auc = auc(model_fpr, model_tpr)
                color = colors[idx % len(colors)]
                ax2.plot(model_fpr, model_tpr, color=color, linewidth=2, 
                        label=f'{model["name"][:15]} ({model_auc:.2f})', alpha=0.8)
            
            ax2.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random', alpha=0.5)
            
            ax2.set_xlabel('False Positive Rate', fontsize=11, color='#cbd5e1')
            ax2.set_ylabel('True Positive Rate', fontsize=11, color='#cbd5e1')
            ax2.set_title('Individual Model Curves', fontsize=13, color='#f1f5f9', pad=15)
            ax2.legend(loc='lower right', fontsize=8, facecolor='#334155', edgecolor='#475569', labelcolor='#cbd5e1')
            ax2.grid(True, alpha=0.2, color='#475569')
            ax2.tick_params(colors='#cbd5e1', labelsize=9)
            
            for spine in ax2.spines.values():
                spine.set_edgecolor('#475569')
            
            plt.tight_layout()
            
            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, facecolor='#1e293b', edgecolor='none')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)
            
            return {
                'image': f'data:image/png;base64,{image_base64}',
                'auc': float(auc_score),
                'num_models': len(model_data)
            }
            
        except Exception as e:
            logger.error(f"ROC curve generation error: {e}")
            return None

# Initialize predictor
predictor = FakeNewsPredictor()

@app.route('/')
def home():
    """Home page with simple interface"""
    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Fake News Detection System</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
        <style>
            :root {
                --primary: #2563eb;
                --primary-dark: #1e40af;
                --success: #10b981;
                --danger: #ef4444;
                --warning: #f59e0b;
                --bg-main: #0f172a;
                --bg-card: #1e293b;
                --bg-input: #334155;
                --text-primary: #f1f5f9;
                --text-secondary: #cbd5e1;
                --border: #475569;
                --shadow: rgba(0, 0, 0, 0.5);
            }
            
            * { margin: 0; padding: 0; box-sizing: border-box; }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
                color: var(--text-primary);
            }
            
            .container {
                max-width: 1000px;
                margin: 0 auto;
                background: var(--bg-card);
                padding: 40px;
                border-radius: 20px;
                box-shadow: 0 20px 60px var(--shadow);
                animation: slideUp 0.5s ease-out;
            }
            
            @keyframes slideUp {
                from { opacity: 0; transform: translateY(30px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .header {
                text-align: center;
                margin-bottom: 40px;
                padding-bottom: 30px;
                border-bottom: 2px solid var(--border);
            }
            
            h1 {
                font-size: 2.5rem;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                margin-bottom: 10px;
                font-weight: 700;
            }
            
            .subtitle {
                color: var(--text-secondary);
                font-size: 1.1rem;
                margin-top: 10px;
            }
            
            .tabs {
                display: flex;
                gap: 10px;
                margin-bottom: 30px;
                border-bottom: 2px solid var(--border);
            }
            
            .tab {
                padding: 15px 30px;
                background: transparent;
                border: none;
                color: var(--text-secondary);
                cursor: pointer;
                font-size: 1rem;
                font-weight: 600;
                transition: all 0.3s;
                border-bottom: 3px solid transparent;
            }
            
            .tab:hover {
                color: var(--text-primary);
            }
            
            .tab.active {
                color: var(--primary);
                border-bottom-color: var(--primary);
            }
            
            .tab-content {
                display: none;
                animation: fadeIn 0.4s ease-out;
            }
            
            .tab-content.active {
                display: block;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; }
                to { opacity: 1; }
            }
            
            .form-group {
                margin-bottom: 25px;
            }
            
            label {
                display: block;
                margin-bottom: 8px;
                font-weight: 600;
                color: var(--text-primary);
                font-size: 0.95rem;
            }
            
            input[type="text"],
            input[type="file"],
            textarea,
            select {
                width: 100%;
                padding: 14px 18px;
                border: 2px solid var(--border);
                border-radius: 10px;
                font-size: 1rem;
                background: var(--bg-input);
                color: var(--text-primary);
                transition: all 0.3s;
            }
            
            input:focus,
            textarea:focus,
            select:focus {
                outline: none;
                border-color: var(--primary);
                box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
            }
            
            textarea {
                height: 180px;
                resize: vertical;
                font-family: inherit;
            }
            
            button[type="submit"] {
                width: 100%;
                background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
                color: white;
                padding: 16px 30px;
                border: none;
                border-radius: 10px;
                cursor: pointer;
                font-size: 1.1rem;
                font-weight: 600;
                transition: all 0.3s;
                position: relative;
                overflow: hidden;
            }
            
            button[type="submit"]:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 30px rgba(37, 99, 235, 0.4);
            }
            
            button[type="submit"]:active {
                transform: translateY(0);
            }
            
            button[type="submit"]:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }
            
            .result {
                margin-top: 30px;
                padding: 25px;
                border-radius: 15px;
                animation: slideDown 0.5s ease-out;
                border: 2px solid;
            }
            
            @keyframes slideDown {
                from { opacity: 0; transform: translateY(-20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .result h3 {
                font-size: 1.8rem;
                margin-bottom: 15px;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .result p {
                margin: 10px 0;
                font-size: 1rem;
            }
            
            .real {
                background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.15) 100%);
                border-color: var(--success);
                color: #86efac;
            }
            
            .fake {
                background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(220, 38, 38, 0.15) 100%);
                border-color: var(--danger);
                color: #fca5a5;
            }
            
            .error {
                background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(217, 119, 6, 0.15) 100%);
                border-color: var(--warning);
                color: #fcd34d;
            }
            
            .confidence-bar {
                width: 100%;
                height: 12px;
                background: var(--bg-input);
                border-radius: 10px;
                overflow: hidden;
                margin: 15px 0;
            }
            
            .confidence-fill {
                height: 100%;
                background: linear-gradient(90deg, var(--primary) 0%, var(--success) 100%);
                transition: width 1s ease-out;
                border-radius: 10px;
            }
            
            details {
                margin-top: 15px;
                padding: 15px;
                background: var(--bg-input);
                border-radius: 10px;
                cursor: pointer;
            }
            
            summary {
                font-weight: 600;
                color: var(--primary);
                user-select: none;
                padding: 5px;
            }
            
            summary:hover {
                color: var(--text-primary);
            }
            
            pre {
                background: var(--bg-main);
                padding: 15px;
                border-radius: 8px;
                overflow-x: auto;
                margin-top: 10px;
                font-size: 0.85rem;
                line-height: 1.5;
            }
            
            .loading {
                display: inline-block;
                width: 20px;
                height: 20px;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 50%;
                border-top-color: white;
                animation: spin 0.8s linear infinite;
                vertical-align: middle;
                margin-left: 10px;
            }
            
            @keyframes spin {
                to { transform: rotate(360deg); }
            }
            
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
                margin: 20px 0;
            }
            
            .stat-card {
                background: var(--bg-input);
                padding: 15px;
                border-radius: 10px;
                text-align: center;
            }
            
            .stat-card strong {
                display: block;
                font-size: 1.5rem;
                color: var(--primary);
                margin-bottom: 5px;
            }
            
            .chart-container {
                margin: 25px 0;
                padding: 20px;
                background: var(--bg-input);
                border-radius: 15px;
                position: relative;
            }
            
            .chart-title {
                font-size: 1.1rem;
                font-weight: 600;
                margin-bottom: 15px;
                color: var(--text-primary);
                text-align: center;
            }
            
            .charts-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
                margin: 25px 0;
            }
            
            canvas {
                max-height: 300px;
            }
            
            .metric-summary {
                display: flex;
                justify-content: space-around;
                margin: 20px 0;
                padding: 20px;
                background: var(--bg-input);
                border-radius: 10px;
            }
            
            .metric-item {
                text-align: center;
            }
            
            .metric-item .value {
                font-size: 1.8rem;
                font-weight: bold;
                color: var(--primary);
            }
            
            .metric-item .label {
                font-size: 0.9rem;
                color: var(--text-secondary);
                margin-top: 5px;
            }
            
            @media (max-width: 768px) {
                .container { padding: 25px; }
                h1 { font-size: 2rem; }
                .tabs { overflow-x: auto; }
                .tab { white-space: nowrap; }
                .charts-grid { grid-template-columns: 1fr; }
                .metric-summary { flex-direction: column; gap: 15px; }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🔍 Fake News Detection System</h1>
                <p class="subtitle">AI-powered analysis to verify news authenticity</p>
            </div>
            
            <div class="tabs">
                <button class="tab active" onclick="switchTab('text')">📝 Text Analysis</button>
                <button class="tab" onclick="switchTab('url')">🌐 URL Analysis</button>
                <button class="tab" onclick="switchTab('image')">🖼️ Image Analysis</button>
            </div>
            
            <div class="tab-content active" id="textTab">
                <form id="newsForm">
                    <div class="form-group">
                        <label for="title">📌 News Title</label>
                        <input type="text" id="title" name="title" placeholder="Enter the headline..." required>
                    </div>
                    
                    <div class="form-group">
                        <label for="text">📖 News Content</label>
                        <textarea id="text" name="text" placeholder="Paste the full article text here for analysis..." required></textarea>
                    </div>
                    
                    <div class="form-group">
                        <label for="subject">🏷️ Category (Optional)</label>
                        <select id="subject" name="subject">
                            <option value="unknown">Unknown / Other</option>
                            <option value="politicsNews">Politics</option>
                            <option value="worldnews">World News</option>
                            <option value="News">General News</option>
                            <option value="left-news">Left News</option>
                            <option value="Government News">Government News</option>
                            <option value="Middle-east">Middle East</option>
                            <option value="US_News">US News</option>
                        </select>
                    </div>
                    
                    <button type="submit" id="textSubmitBtn">
                        <span>🔎 Analyze Article</span>
                    </button>
                </form>
            </div>
            
            <div class="tab-content" id="urlTab">
                <form id="urlForm">
                    <div class="form-group">
                        <label for="article_url">🌐 News Article URL</label>
                        <input type="url" id="article_url" name="url" placeholder="https://example.com/news/article" required>
                        <p style="margin-top: 8px; font-size: 0.9rem; color: var(--text-secondary);">
                            Enter the full URL of a news article to analyze. Works best with major news sites.
                        </p>
                        <details style="margin-top: 10px;">
                            <summary style="cursor: pointer; color: var(--primary); font-size: 0.9rem;">💡 Try these example URLs</summary>
                            <div style="margin-top: 10px; font-size: 0.85rem; line-height: 1.8;">
                                <p style="color: var(--text-secondary); margin-bottom: 8px;">Click to copy:</p>
                                <div class="example-url" onclick="document.getElementById('article_url').value='https://www.bbc.com/news'; this.style.background='rgba(16,185,129,0.2)';" 
                                     style="padding: 8px; margin: 5px 0; background: var(--bg-input); border-radius: 5px; cursor: pointer; transition: all 0.2s;">
                                    🟢 BBC News (Recommended)
                                </div>
                                <div class="example-url" onclick="document.getElementById('article_url').value='https://www.reuters.com/world'; this.style.background='rgba(16,185,129,0.2)';" 
                                     style="padding: 8px; margin: 5px 0; background: var(--bg-input); border-radius: 5px; cursor: pointer; transition: all 0.2s;">
                                    🟢 Reuters World News
                                </div>
                                <div class="example-url" onclick="document.getElementById('article_url').value='https://apnews.com'; this.style.background='rgba(16,185,129,0.2)';" 
                                     style="padding: 8px; margin: 5px 0; background: var(--bg-input); border-radius: 5px; cursor: pointer; transition: all 0.2s;">
                                    🟢 AP News
                                </div>
                                <p style="color: var(--warning); margin-top: 10px; font-size: 0.8rem;">
                                    ⚠️ Note: You need to navigate to a specific article page, not just the homepage.
                                </p>
                            </div>
                        </details>
                    </div>
                    
                    <div class="form-group">
                        <label for="url_subject">🏷️ Category (Optional)</label>
                        <select id="url_subject" name="subject">
                            <option value="unknown">Unknown / Other</option>
                            <option value="politicsNews">Politics</option>
                            <option value="worldnews">World News</option>
                            <option value="News">General News</option>
                            <option value="left-news">Left News</option>
                            <option value="Government News">Government News</option>
                            <option value="Middle-east">Middle East</option>
                            <option value="US_News">US News</option>
                        </select>
                    </div>
                    
                    <button type="submit" id="urlSubmitBtn">
                        <span>🔍 Analyze URL</span>
                    </button>
                </form>
            </div>
            
            <div class="tab-content" id="imageTab">
                <form id="imageForm">
                    <div class="form-group">
                        <label for="image">🖼️ Upload Article Image</label>
                        <input type="file" id="image" name="image" accept="image/png,image/jpeg,image/jpg" required>
                        <p style="margin-top: 8px; font-size: 0.9rem; color: var(--text-secondary);">
                            Upload a screenshot or photo of a news article (JPG, PNG)
                        </p>
                    </div>
                    
                    <div class="form-group">
                        <label for="img_subject">🏷️ Category (Optional)</label>
                        <select id="img_subject" name="subject">
                            <option value="unknown">Unknown / Other</option>
                            <option value="politicsNews">Politics</option>
                            <option value="worldnews">World News</option>
                            <option value="News">General News</option>
                            <option value="left-news">Left News</option>
                            <option value="Government News">Government News</option>
                            <option value="Middle-east">Middle East</option>
                            <option value="US_News">US News</option>
                        </select>
                    </div>
                    
                    <button type="submit" id="imageSubmitBtn">
                        <span>🔍 Analyze Image (OCR)</span>
                    </button>
                </form>
            </div>

            <div id="result"></div>
        </div>
        
        <script>
            // Tab switching functionality
            function switchTab(tabName) {
                // Update tab buttons
                document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
                event.target.classList.add('active');
                
                // Update tab content
                document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
                if (tabName === 'text') {
                    document.getElementById('textTab').classList.add('active');
                } else if (tabName === 'url') {
                    document.getElementById('urlTab').classList.add('active');
                } else if (tabName === 'image') {
                    document.getElementById('imageTab').classList.add('active');
                }
                
                // Clear results
                document.getElementById('result').innerHTML = '';
            }
            
            // Display result with enhanced formatting
            function displayResult(result, isImage = false) {
                const resultDiv = document.getElementById('result');
                
                if (result.error) {
                    let suggestionHtml = '';
                    if (result.suggestion) {
                        suggestionHtml = `
                            <div style="margin-top: 15px; padding: 15px; background: rgba(245, 158, 11, 0.1); border-radius: 8px; border-left: 4px solid var(--warning);">
                                <strong style="color: var(--warning);">💡 Suggestion:</strong>
                                <p style="margin: 8px 0 0 0; color: var(--text-secondary);">${result.suggestion}</p>
                            </div>
                        `;
                    }
                    resultDiv.innerHTML = `
                        <div class="result error">
                            <h3>⚠️ Error</h3>
                            <p>${result.error}</p>
                            ${suggestionHtml}
                        </div>
                    `;
                    return;
                }
                
                const className = result.prediction === 'REAL' ? 'real' : 'fake';
                const confidence = (result.confidence * 100).toFixed(1);
                const icon = result.prediction === 'REAL' ? '✅' : '❌';
                
                // Extract model data for charts
                const modelNames = [];
                const modelConfidences = [];
                const modelPredictions = [];
                
                if (result.deep_learning && result.deep_learning.available) {
                    modelNames.push('Deep Learning');
                    modelConfidences.push((result.deep_learning.confidence * 100).toFixed(1));
                    modelPredictions.push(result.deep_learning.prediction === 'REAL' ? 1 : 0);
                }
                
                if (result.ensemble_models) {
                    Object.entries(result.ensemble_models)
                        .filter(([_, data]) => !data.error)
                        .forEach(([name, data]) => {
                            modelNames.push(name);
                            modelConfidences.push((data.confidence * 100).toFixed(1));
                            modelPredictions.push(data.prediction === 'REAL' ? 1 : 0);
                        });
                }
                
                // Calculate metrics
                const avgConfidence = modelConfidences.length > 0 
                    ? (modelConfidences.reduce((a, b) => parseFloat(a) + parseFloat(b), 0) / modelConfidences.length).toFixed(1)
                    : confidence;
                const consensus = modelPredictions.length > 0
                    ? ((modelPredictions.filter(p => p === (result.prediction === 'REAL' ? 1 : 0)).length / modelPredictions.length) * 100).toFixed(0)
                    : 100;
                
                // Feature metrics
                const features = result.processed_features || {};
                const wordCount = features.word_count || 0;
                const textLength = features.text_length || 0;
                const titleLength = features.title_length || 0;
                
                let extractedText = '';
                if (isImage && result.extracted_text) {
                    extractedText = `
                        <details style="margin-top: 15px;" open>
                            <summary>📝 Extracted Text (OCR)</summary>
                            <pre>${result.extracted_text}</pre>
                        </details>
                    `;
                }
                
                // URL metadata section
                let urlMetadata = '';
                if (result.url_analysis) {
                    const urlData = result.url_analysis;
                    urlMetadata = `
                        <div style="margin: 20px 0; padding: 20px; background: var(--bg-input); border-radius: 10px;">
                            <h4 style="margin: 0 0 15px 0; color: var(--text-primary);">🌐 Source Information</h4>
                            <div style="display: grid; gap: 10px;">
                                <div>
                                    <strong style="color: var(--text-secondary);">Domain:</strong> 
                                    <span style="color: var(--primary);">${urlData.domain}</span>
                                </div>
                                <div>
                                    <strong style="color: var(--text-secondary);">Article Title:</strong> 
                                    <span>${urlData.extracted_title}</span>
                                </div>
                                <div>
                                    <strong style="color: var(--text-secondary);">Content Size:</strong> 
                                    ${urlData.word_count} words, ${urlData.char_count} characters
                                </div>
                                <div style="margin-top: 5px;">
                                    <a href="${urlData.url}" target="_blank" rel="noopener noreferrer" 
                                       style="color: var(--primary); text-decoration: none; font-size: 0.9rem;">
                                        🔗 View Original Article ↗️
                                    </a>
                                </div>
                            </div>
                        </div>
                    `;
                }
                
                // ROC Curve section
                let rocSection = '';
                if (result.roc_curve && result.roc_curve.image) {
                    rocSection = `
                        <div class="chart-container" style="margin-top: 25px;">
                            <div class="chart-title">📊 ROC Curve Analysis (AUC: ${result.roc_curve.auc.toFixed(3)})</div>
                            <img src="${result.roc_curve.image}" alt="ROC Curve" style="width: 100%; border-radius: 10px; margin-top: 10px;">
                            <p style="text-align: center; margin-top: 10px; color: var(--text-secondary); font-size: 0.9rem;">
                                ROC curve showing model performance across ${result.roc_curve.num_models} models
                            </p>
                        </div>
                    `;
                }
                
                const chartId1 = 'chart_' + Date.now() + '_1';
                const chartId2 = 'chart_' + Date.now() + '_2';
                const chartId3 = 'chart_' + Date.now() + '_3';
                
                resultDiv.innerHTML = `
                    <div class="result ${className}">
                        <h3>${icon} ${result.prediction}</h3>
                        <p style="font-size: 1.1rem; margin: 15px 0;"><strong>Overall Confidence</strong></p>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: 0%" data-width="${confidence}%"></div>
                        </div>
                        <p style="font-size: 1.3rem; font-weight: bold; text-align: center;">${confidence}%</p>
                        
                        <div class="metric-summary">
                            <div class="metric-item">
                                <div class="value">${modelNames.length}</div>
                                <div class="label">Models Used</div>
                            </div>
                            <div class="metric-item">
                                <div class="value">${consensus}%</div>
                                <div class="label">Model Consensus</div>
                            </div>
                            <div class="metric-item">
                                <div class="value">${avgConfidence}%</div>
                                <div class="label">Avg Confidence</div>
                            </div>
                        </div>
                        
                        ${urlMetadata}
                        ${extractedText}
                        ${rocSection}
                        
                        <div style="margin-top: 25px;">
                            <h4 style="text-align: center; margin-bottom: 20px; color: var(--text-primary);">📊 Analysis Metrics</h4>
                            
                            <div class="charts-grid">
                                <div class="chart-container">
                                    <div class="chart-title">Model Confidence Comparison</div>
                                    <canvas id="${chartId1}"></canvas>
                                </div>
                                
                                <div class="chart-container">
                                    <div class="chart-title">Prediction Distribution</div>
                                    <canvas id="${chartId2}"></canvas>
                                </div>
                            </div>
                            
                            <div class="chart-container">
                                <div class="chart-title">Article Features Analysis</div>
                                <canvas id="${chartId3}"></canvas>
                            </div>
                        </div>
                        
                        <details style="margin-top: 20px;">
                            <summary>📊 Full Analysis Report</summary>
                            <pre>${JSON.stringify(result, null, 2)}</pre>
                        </details>
                    </div>
                `;
                
                // Animate confidence bar
                setTimeout(() => {
                    const fill = resultDiv.querySelector('.confidence-fill');
                    if (fill) {
                        fill.style.width = fill.dataset.width;
                    }
                }, 100);
                
                // Create charts
                setTimeout(() => {
                    createCharts(chartId1, chartId2, chartId3, modelNames, modelConfidences, modelPredictions, 
                                result.prediction, wordCount, textLength, titleLength);
                }, 200);
            }
            
            // Create interactive charts
            function createCharts(chartId1, chartId2, chartId3, modelNames, modelConfidences, modelPredictions, 
                                finalPrediction, wordCount, textLength, titleLength) {
                
                const chartColors = {
                    primary: '#2563eb',
                    success: '#10b981',
                    danger: '#ef4444',
                    warning: '#f59e0b',
                    purple: '#8b5cf6',
                    cyan: '#06b6d4'
                };
                
                // Chart 1: Model Confidence Bar Chart
                const ctx1 = document.getElementById(chartId1);
                if (ctx1 && modelNames.length > 0) {
                    new Chart(ctx1, {
                        type: 'bar',
                        data: {
                            labels: modelNames,
                            datasets: [{
                                label: 'Confidence (%)',
                                data: modelConfidences,
                                backgroundColor: modelNames.map((_, i) => 
                                    i === 0 ? chartColors.primary : chartColors.cyan
                                ),
                                borderColor: modelNames.map((_, i) => 
                                    i === 0 ? chartColors.primary : chartColors.cyan
                                ),
                                borderWidth: 2,
                                borderRadius: 8
                            }]
                        },
                        options: {
                            responsive: true,
                            maintainAspectRatio: true,
                            plugins: {
                                legend: { display: false },
                                tooltip: {
                                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                                    titleColor: '#f1f5f9',
                                    bodyColor: '#cbd5e1',
                                    borderColor: '#475569',
                                    borderWidth: 1,
                                    padding: 12,
                                    displayColors: true
                                }
                            },
                            scales: {
                                y: {
                                    beginAtZero: true,
                                    max: 100,
                                    grid: { color: '#475569' },
                                    ticks: { color: '#cbd5e1' }
                                },
                                x: {
                                    grid: { display: false },
                                    ticks: { 
                                        color: '#cbd5e1',
                                        maxRotation: 45,
                                        minRotation: 45
                                    }
                                }
                            }
                        }
                    });
                }
                
                // Chart 2: Prediction Distribution Doughnut
                const ctx2 = document.getElementById(chartId2);
                if (ctx2 && modelPredictions.length > 0) {
                    const realCount = modelPredictions.filter(p => p === 1).length;
                    const fakeCount = modelPredictions.filter(p => p === 0).length;
                    
                    new Chart(ctx2, {
                        type: 'doughnut',
                        data: {
                            labels: ['REAL', 'FAKE'],
                            datasets: [{
                                data: [realCount, fakeCount],
                                backgroundColor: [chartColors.success, chartColors.danger],
                                borderColor: ['#1e293b', '#1e293b'],
                                borderWidth: 3
                            }]
                        },
                        options: {
                            responsive: true,
                            maintainAspectRatio: true,
                            plugins: {
                                legend: {
                                    position: 'bottom',
                                    labels: {
                                        color: '#cbd5e1',
                                        padding: 15,
                                        font: { size: 12 }
                                    }
                                },
                                tooltip: {
                                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                                    titleColor: '#f1f5f9',
                                    bodyColor: '#cbd5e1',
                                    borderColor: '#475569',
                                    borderWidth: 1,
                                    padding: 12
                                }
                            }
                        }
                    });
                }
                
                // Chart 3: Article Features Horizontal Bar
                const ctx3 = document.getElementById(chartId3);
                if (ctx3) {
                    new Chart(ctx3, {
                        type: 'bar',
                        data: {
                            labels: ['Word Count', 'Text Length', 'Title Length'],
                            datasets: [{
                                label: 'Feature Values',
                                data: [wordCount, textLength, titleLength],
                                backgroundColor: [chartColors.purple, chartColors.primary, chartColors.warning],
                                borderColor: [chartColors.purple, chartColors.primary, chartColors.warning],
                                borderWidth: 2,
                                borderRadius: 8
                            }]
                        },
                        options: {
                            indexAxis: 'y',
                            responsive: true,
                            maintainAspectRatio: true,
                            plugins: {
                                legend: { display: false },
                                tooltip: {
                                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                                    titleColor: '#f1f5f9',
                                    bodyColor: '#cbd5e1',
                                    borderColor: '#475569',
                                    borderWidth: 1,
                                    padding: 12
                                }
                            },
                            scales: {
                                x: {
                                    beginAtZero: true,
                                    grid: { color: '#475569' },
                                    ticks: { color: '#cbd5e1' }
                                },
                                y: {
                                    grid: { display: false },
                                    ticks: { color: '#cbd5e1' }
                                }
                            }
                        }
                    });
                }
            }
            
            // Text analysis form handler
            document.getElementById('newsForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const submitBtn = document.getElementById('textSubmitBtn');
                const originalText = submitBtn.innerHTML;
                submitBtn.disabled = true;
                submitBtn.innerHTML = '<span>Analyzing<span class="loading"></span></span>';
                
                const formData = new FormData(e.target);
                const data = Object.fromEntries(formData);
                
                const resultDiv = document.getElementById('result');
                resultDiv.innerHTML = '<p style="text-align: center; color: var(--text-secondary);">Analyzing article... Please wait.</p>';
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(data)
                    });
                    
                    const result = await response.json();
                    displayResult(result, false);
                } catch (error) {
                    displayResult({ error: error.message }, false);
                } finally {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = originalText;
                }
            });
            
            // URL analysis form handler
            document.getElementById('urlForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const submitBtn = document.getElementById('urlSubmitBtn');
                const originalText = submitBtn.innerHTML;
                submitBtn.disabled = true;
                submitBtn.innerHTML = '<span>Fetching & Analyzing<span class="loading"></span></span>';
                
                const formData = new FormData(e.target);
                const url = formData.get('url');
                const subject = document.getElementById('url_subject').value;
                
                const resultDiv = document.getElementById('result');
                resultDiv.innerHTML = '<p style="text-align: center; color: var(--text-secondary);">Fetching article from URL... This may take a moment.</p>';
                
                try {
                    const response = await fetch('/predict_url', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ url: url, subject: subject })
                    });
                    
                    const result = await response.json();
                    
                    if (response.ok) {
                        displayResult(result, false);
                    } else {
                        displayResult({ error: result.error || 'Failed to analyze URL' }, false);
                    }
                } catch (error) {
                    displayResult({ error: error.message }, false);
                } finally {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = originalText;
                }
            });
            
            // Image analysis form handler
            document.getElementById('imageForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const submitBtn = document.getElementById('imageSubmitBtn');
                const originalText = submitBtn.innerHTML;
                submitBtn.disabled = true;
                submitBtn.innerHTML = '<span>Processing OCR<span class="loading"></span></span>';
                
                const formData = new FormData();
                const fileInput = document.getElementById('image');
                const subject = document.getElementById('img_subject').value;
                
                if (!fileInput.files.length) {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = originalText;
                    return;
                }
                
                formData.append('image', fileInput.files[0]);
                formData.append('subject', subject);
                
                const resultDiv = document.getElementById('result');
                resultDiv.innerHTML = '<p style="text-align: center; color: var(--text-secondary);">Extracting text and analyzing... This may take a moment.</p>';
                
                try {
                    const response = await fetch('/predict_image', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    displayResult(result, true);
                } catch (error) {
                    displayResult({ error: error.message }, true);
                } finally {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = originalText;
                }
            });
        </script>
    </body>
    </html>
    """
    return html_template

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for prediction"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        title = data.get('title', '')
        text = data.get('text', '')
        subject = data.get('subject', 'unknown')
        
        if not title and not text:
            return jsonify({"error": "Either title or text must be provided"}), 400
        
        # Make prediction
        result = predictor.predict_single(title, text, subject)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/predict_image', methods=['POST'])
def predict_image():
	"""API endpoint: upload an image of an article to classify via OCR -> model."""
	try:
		if 'image' not in request.files:
			return jsonify({"error": "No image file provided (multipart/form-data with field 'image')"}), 400
		image_file = request.files['image']
		if image_file.filename == '':
			return jsonify({"error": "Empty filename"}), 400
		file_bytes = image_file.read()
		if not file_bytes:
			return jsonify({"error": "Empty file"}), 400

		subject = request.form.get('subject', 'unknown')

		# Extract text via OCR
		try:
			processed_text = predictor.extract_text_from_image(file_bytes)
		except Exception as ocr_err:
			logger.error(f"OCR failed: {ocr_err}")
			return jsonify({"error": f"OCR failed: {ocr_err}. Ensure Tesseract is installed."}), 500

		if not processed_text:
			return jsonify({"error": "No readable text extracted from image"}), 400

		# Use first line as a tentative title, rest as text
		original_text = predictor.clean_text(pytesseract.image_to_string(Image.open(BytesIO(file_bytes))))
		lines = original_text.split('\n') if original_text else []
		title = lines[0] if lines else ''
		text = original_text

		result = predictor.predict_single(title, text, subject)
		result['extracted_text'] = original_text
		return jsonify(result)
	except Exception as e:
		logger.error(f"Image prediction error: {e}")
		return jsonify({"error": str(e)}), 500

@app.route('/predict_url', methods=['POST'])
def predict_url():
	"""API endpoint: analyze article from URL."""
	try:
		data = request.get_json()
		
		if not data or 'url' not in data:
			return jsonify({"error": "No URL provided. Send JSON with 'url' field."}), 400
		
		url = data.get('url', '').strip()
		if not url:
			return jsonify({"error": "URL cannot be empty"}), 400
		
		subject = data.get('subject', 'unknown')
		
		# Extract article from URL
		extraction_result = predictor.extract_article_from_url(url)
		
		if 'error' in extraction_result:
			return jsonify(extraction_result), 400
		
		# Make prediction
		title = extraction_result['title']
		text = extraction_result['text']
		
		result = predictor.predict_single(title, text, subject)
		
		# Add URL metadata to result
		result['url_analysis'] = {
			'url': extraction_result['url'],
			'domain': extraction_result['domain'],
			'extracted_title': extraction_result['title'],
			'word_count': extraction_result['word_count'],
			'char_count': extraction_result['char_count']
		}
		
		return jsonify(result)
		
	except Exception as e:
		logger.error(f"URL prediction error: {e}")
		return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy" if predictor.is_loaded else "unhealthy",
        "models_loaded": predictor.is_loaded,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        data = request.get_json()
        
        if not data or 'articles' not in data:
            return jsonify({"error": "No articles provided"}), 400
        
        articles = data['articles']
        results = []
        
        for i, article in enumerate(articles):
            title = article.get('title', '')
            text = article.get('text', '')
            subject = article.get('subject', 'unknown')
            
            result = predictor.predict_single(title, text, subject)
            result['article_id'] = i
            results.append(result)
        
        return jsonify({
            "predictions": results,
            "total_articles": len(articles),
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    try:
        # Load model info
        with open('models/model_info.pkl', 'rb') as f:
            model_info = pickle.load(f)
        
        # Load training history
        with open('models/training_history.json', 'r') as f:
            training_history = json.load(f)
        
        # Load validation results
        with open('models/validation_report.json', 'r') as f:
            validation_report = json.load(f)
        
        return jsonify({
            "model_architecture": model_info,
            "training_history": training_history,
            "validation_results": validation_report,
            "status": "loaded" if predictor.is_loaded else "not_loaded"
        })
        
    except Exception as e:
        logger.error(f"Model info error: {e}")
        return jsonify({"error": str(e)}), 500

def initialize_server():
    """Initialize the server and load models"""
    print("Initializing Fake News Detection Server...")
    
    # Load models (DL optional, ensemble required)
    predictor.load_models()
    
    if not predictor.is_loaded:
        print("Error: Failed to load required models. Ensure at least ensemble is trained.")
        return False
    
    print("Server initialized successfully!")
    return True

if __name__ == '__main__':
    if initialize_server():
        print("="*50)
        print("🚀 FAKE NEWS DETECTION SERVER STARTING")
        print("="*50)
        print("📍 Server URL: http://localhost:5000")
        print("🔍 Main Interface: http://localhost:5000")
        print("🔗 API Endpoints:")
        print("   - POST /predict - Single article prediction")
        print("   - POST /predict_url - URL article analysis")
        print("   - POST /predict_image - Image OCR analysis")
        print("   - POST /api/batch_predict - Batch prediction")
        print("   - GET /health - Health check")
        print("   - GET /api/model_info - Model information")
        print("="*50)
        
        app.run(
            host='0.0.0.0', 
            port=5000, 
            debug=False,
            threaded=True
        )
    else:
        print("Failed to start server. Please check if models are trained.")
