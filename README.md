# 🔍 Advanced Fake News Detection System

A comprehensive machine learning system for detecting fake news using state-of-the-art deep learning models and ensemble techniques.

## 🌟 Features

- **Advanced Model Architecture**: BERT + BiLSTM + Attention mechanism
- **Ensemble Learning**: Multiple ML models for robust predictions
- **Comprehensive Preprocessing**: Text cleaning, tokenization, and feature engineering
- **20-Epoch Training**: Optimized training with checkpointing
- **Modern Web Interface**: Enhanced dark-themed GUI with animations
- **Interactive Visualizations**: Real-time charts and ROC curves for each analysis
- **REST API**: RESTful endpoints for integration
- **Validation Suite**: Comprehensive model evaluation with ROC/AUC analysis
- **OCR Support**: Analyze news from images using Tesseract

## 📁 Project Structure

```
fake news detection/
├── News _dataset/
│   ├── Fake.csv                    # Fake news dataset
│   └── True.csv                    # Real news dataset
├── processed_data/                 # Generated after preprocessing
│   ├── X_train.pkl, X_val.pkl, X_test.pkl
│   ├── y_train.pkl, y_val.pkl, y_test.pkl
│   └── preprocessing_stats.pkl
├── models/                         # Generated after training
│   ├── best_model.pth             # Best trained model
│   ├── checkpoints/               # Training checkpoints
│   ├── ensemble_models.pkl        # Traditional ML models
│   ├── validation_report.txt      # Validation results
│   └── training_history.png       # Training visualizations
├── preprocess_data.py             # Data preprocessing pipeline
├── model_architecture.py         # Model definitions
├── train_model.py                 # Training script
├── validate_model.py              # Validation and evaluation
├── web_server.py                  # Flask web server
├── requirements.txt               # Python dependencies
├── setup.bat                      # Quick setup script
├── run_fake_news_detection.bat   # Main execution script
└── README.md                      # This file
```

## 🚀 Quick Start

### Option 1: Complete Pipeline (Recommended)
```batch
# Run the complete pipeline
run_fake_news_detection.bat
```

### Option 2: Step-by-Step Setup
```batch
# 1. Install dependencies
setup.bat

# 2. Run individual steps
python preprocess_data.py
python train_model.py
python validate_model.py
python web_server.py
```

## 📊 Dataset Information

- **Total Articles**: 44,906
- **Fake News**: 23,489 articles
- **Real News**: 21,417 articles
- **Features**: title, text, subject, date
- **Balanced Dataset**: Good distribution for training

## 🧠 Model Architecture

### Deep Learning Model
- **Base Model**: BERT (Bidirectional Encoder Representations from Transformers)
- **Sequence Processing**: Bidirectional LSTM with 2 layers
- **Attention Mechanism**: Multi-head attention (8 heads)
- **Feature Fusion**: Numerical features integrated with text features
- **Classification**: Multi-layer neural network with dropout

### Ensemble Models
- **Random Forest**: 200 estimators, max depth 20
- **Gradient Boosting**: 200 estimators, learning rate 0.1
- **Logistic Regression**: L2 regularization
- **TF-IDF Features**: Up to 10,000 features with n-grams (1-3)

## 🏋️ Training Configuration

- **Epochs**: 20 (as requested)
- **Batch Size**: 16 (8 for CPU)
- **Learning Rate**: 2e-5 (with differential rates for BERT)
- **Optimizer**: AdamW with weight decay
- **Scheduler**: Linear warmup with decay
- **Checkpointing**: Every 5 epochs + best model
- **Early Stopping**: Based on validation accuracy

## 📊 Performance Metrics

The system evaluates models using:
- **Accuracy**: Overall prediction accuracy
- **Precision**: True positive rate
- **Recall**: Sensitivity measure
- **F1 Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve
- **Confusion Matrix**: Detailed classification results

### 📊 ROC Curve Analysis

Every prediction includes an interactive ROC (Receiver Operating Characteristic) curve visualization:

**Features:**
- **Dual-Panel Display**: Ensemble curve + Individual model curves
- **AUC Score**: Quantifies model performance (0.5 = random, 1.0 = perfect)
- **Multi-Model Comparison**: See how each model contributes
- **Real-Time Generation**: Created dynamically for each analysis
- **Dark Theme**: Matches modern UI design

**Interpretation:**
- AUC > 0.9: Excellent performance
- AUC 0.8-0.9: Good performance  
- AUC 0.7-0.8: Fair performance
- AUC < 0.7: Poor performance

See `ROC_CURVE_IMPLEMENTATION.md` for detailed technical documentation.

## 🌐 Web Interface

### Main Interface
- URL: `http://localhost:5000`
- Features: Simple form for text analysis and image upload (OCR)
- Real-time predictions with confidence scores

### Image Upload (OCR) Support

You can upload a screenshot/photo of a news article and the app will extract text using OCR (Tesseract) and run the classifier.

- Endpoint: `POST /predict_image`
- Content-Type: `multipart/form-data`
- Fields:
  - `image`: the image file (jpg/png)
  - `subject` (optional): one of the known subjects or `unknown`

Example using `curl`:

```bash
curl -F image=@sample.jpg -F subject=worldnews http://localhost:5000/predict_image
```

Response contains the usual prediction fields plus `extracted_text`.

#### Windows Tesseract Installation

Install Tesseract OCR for Windows and ensure the binary is available:

1. Download installer from `https://github.com/UB-Mannheim/tesseract/wiki`.
2. Install to the default path: `C:\Program Files\Tesseract-OCR`.
3. If installed elsewhere, set environment variable `TESSERACT_PATH` to the full path of `tesseract.exe`.

The server will auto-detect `TESSERACT_PATH` or the default path on startup.

### API Endpoints

#### Single Prediction
```http
POST /predict
Content-Type: application/json

{
    "title": "News article title",
    "text": "Full news article content",
    "subject": "politicsNews"
}
```

#### Batch Prediction
```http
POST /api/batch_predict
Content-Type: application/json

{
    "articles": [
        {
            "title": "Title 1",
            "text": "Content 1",
            "subject": "politicsNews"
        },
        {
            "title": "Title 2", 
            "text": "Content 2",
            "subject": "worldnews"
        }
    ]
}
```

#### Health Check
```http
GET /health
```

#### Model Information
#### Image Prediction (OCR)
```http
POST /predict_image
Content-Type: multipart/form-data

image=<file>; subject=unknown
```

Response example:

```json
{
  "prediction": "REAL",
  "confidence": 0.91,
  "extracted_text": "...",
  "timestamp": "2025-10-16T12:34:56.789Z"
}
```
```http
GET /api/model_info
```

## 🔧 System Requirements

### Minimum Requirements
- **Python**: 3.8+
- **RAM**: 8GB (16GB recommended)
- **Storage**: 5GB free space
- **OS**: Windows 10+

### Recommended Requirements
- **Python**: 3.9+
- **RAM**: 16GB+
- **GPU**: NVIDIA GPU with CUDA support
- **Storage**: 10GB+ free space

## 📦 Dependencies

Core libraries used:
- `torch`: Deep learning framework
- `transformers`: BERT and tokenizers
- `scikit-learn`: Traditional ML models
- `pandas`: Data manipulation
- `nltk`: Natural language processing
- `flask`: Web server framework
- `matplotlib/seaborn`: Visualization

## 🎯 Usage Examples

### Command Line Usage
```python
# After training, use the predictor directly
from web_server import FakeNewsPredictor

predictor = FakeNewsPredictor()
predictor.load_models()

result = predictor.predict_single(
    title="Breaking: Important News",
    text="This is the full article content...",
    subject="politicsNews"
)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2f}")
```

### Web Interface Usage
1. Open browser to `http://localhost:5000`
2. Enter news title and content
3. Select subject category (optional)
4. Click "Analyze News Article"
5. View prediction results with confidence scores

## 📋 Troubleshooting

### Common Issues

**"Models not found" Error**
- Ensure training completed successfully
- Check if `models/best_model.pth` exists

**Memory Errors During Training**
- Reduce batch size in `train_model.py`
- Use CPU instead of GPU for training

**Web Server Won't Start**
- Check if port 5000 is available
- Ensure all dependencies are installed
- Verify models are trained and saved

**Low Accuracy**
- Increase training epochs
- Check data quality and preprocessing
- Adjust model hyperparameters

### Performance Tips

**For Faster Training**
- Use GPU if available
- Increase batch size (if memory allows)
- Use smaller BERT model (distilbert-base-uncased)

**For Better Accuracy**
- Increase training epochs beyond 20
- Use larger BERT models (bert-large-uncased)
- Add more ensemble models
- Improve text preprocessing

## 📊 Expected Results

Based on similar datasets, you can expect:
- **Accuracy**: 85-95%
- **F1 Score**: 0.85-0.95
- **Training Time**: 30 minutes - 3 hours
- **Inference Time**: <1 second per article

## 🤝 API Integration Example

```python
import requests

# Single prediction
response = requests.post('http://localhost:5000/predict', json={
    'title': 'Your news title',
    'text': 'Your news content',
    'subject': 'politicsNews'
})

result = response.json()
print(f"Is Fake: {result['prediction'] == 'FAKE'}")
```

## 📝 Notes

- The system uses a weighted ensemble approach combining deep learning and traditional ML
- BERT model provides contextualized understanding of news articles
- Traditional ML models offer fast inference and interpretability
- Web interface provides immediate feedback for users
- All models are saved locally for offline usage

## 🔄 Retraining

To retrain with new data:
1. Replace or update CSV files in `News _dataset/`
2. Run `python preprocess_data.py`
3. Run `python train_model.py`
4. Run `python validate_model.py`

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review log files in the terminal
3. Ensure all dependencies are properly installed
4. Verify dataset integrity

---

**Created**: $(Get-Date)
**Version**: 1.0
**Author**: AI Assistant
**Purpose**: Academic/Research Fake News Detection
