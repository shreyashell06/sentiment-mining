"""BERT-based sentiment analysis."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Tuple
import logging
from pathlib import Path

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """BERT-based sentiment analyzer."""
    
    def __init__(self, model_name: str = None, device: str = None, model_path: str = None):
        """Initialize sentiment analyzer."""
        config = get_config()
        base_model_name = config['model']['name']
        sentiment_model_name = config['model'].get('sentiment_model_name', base_model_name)
        self.model_name = model_name or sentiment_model_name

        configured_device = config['model'].get('device', 'cpu')
        if configured_device == "cuda" and not torch.cuda.is_available():
            configured_device = "cpu"
        self.device = device or configured_device
        self.max_length = config['model']['max_length']
        
        # Check if trained model exists
        trained_model_path = model_path or "./models/sentiment"
        if Path(trained_model_path).exists() and any(Path(trained_model_path).iterdir()):
            logger.info(f"Loading trained model from: {trained_model_path}")
            model_path_to_load = trained_model_path
        else:
            logger.info(f"Trained model not found, using base model: {self.model_name}")
            model_path_to_load = self.model_name
        
        logger.info(f"Loading model: {model_path_to_load} on {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path_to_load)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path_to_load,
            num_labels=3  # positive, negative, neutral
        )
        self.model.to(self.device)
        self.model.eval()
        
        # Sentiment labels
        self.sentiment_labels = {0: "negative", 1: "neutral", 2: "positive"}
    
    def analyze(self, text: str) -> Dict:
        """Analyze sentiment of a single text."""
        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
        
        # Get predicted sentiment
        predicted_id = torch.argmax(probabilities, dim=-1).item()
        sentiment = self.sentiment_labels[predicted_id]
        score = probabilities[0][predicted_id].item()
        
        return {
            "sentiment": sentiment,
            "score": score,
            "probabilities": {
                "positive": probabilities[0][2].item(),
                "neutral": probabilities[0][1].item(),
                "negative": probabilities[0][0].item()
            }
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """Analyze sentiment of multiple texts."""
        results = []
        for text in texts:
            results.append(self.analyze(text))
        return results

