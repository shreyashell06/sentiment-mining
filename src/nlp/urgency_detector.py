"""Urgency detection for feedback."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List
import logging
import re
from pathlib import Path

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class UrgencyDetector:
    """Urgency detection classifier."""
    
    def __init__(self, model_name: str = None, device: str = None, model_path: str = None):
        """Initialize urgency detector."""
        config = get_config()
        base_model_name = config['model']['name']
        urgency_model_name = config['model'].get('urgency_model_name', base_model_name)
        self.model_name = model_name or urgency_model_name

        configured_device = config['model'].get('device', 'cpu')
        if configured_device == "cuda" and not torch.cuda.is_available():
            configured_device = "cpu"
        self.device = device or configured_device
        self.max_length = config['model']['max_length']
        self.urgency_levels = config['urgency']['levels']
        self.threshold_high = config['urgency']['threshold_high']
        self.threshold_critical = config['urgency']['threshold_critical']
        
        # Check if trained model exists
        trained_model_path = model_path or "./models/urgency"
        if Path(trained_model_path).exists() and any(Path(trained_model_path).iterdir()):
            logger.info(f"Loading trained model from: {trained_model_path}")
            model_path_to_load = trained_model_path
        else:
            logger.info(f"Trained model not found, using base model: {self.model_name}")
            model_path_to_load = self.model_name
        
        logger.info(f"Loading urgency detection model: {model_path_to_load} on {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path_to_load)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path_to_load,
            num_labels=4  # low, medium, high, critical
        )
        self.model.to(self.device)
        self.model.eval()
        
        # Urgency keywords
        self.urgency_keywords = {
            "critical": ["emergency", "urgent", "immediate", "critical", "asap", "now", "severe", "crisis"],
            "high": ["important", "soon", "quickly", "priority", "serious", "concern", "as soon as possible"],
            "medium": ["moderate", "somewhat", "fairly", "reasonably", "should", "need"],
            "low": ["minor", "slight", "eventually", "when possible"]
        }
    
    def extract_urgency_keywords(self, text: str) -> List[str]:
        """Extract urgency-related keywords from text."""
        text_lower = text.lower()
        found_keywords = []
        
        for level, keywords in self.urgency_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    found_keywords.append(keyword)
        
        return found_keywords
    
    def detect(self, text: str) -> Dict:
        """Detect urgency level of feedback."""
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
        
        # Get predicted urgency
        predicted_id = torch.argmax(probabilities, dim=-1).item()
        urgency_level = self.urgency_levels[predicted_id]
        score = probabilities[0][predicted_id].item()
        
        # Adjust based on thresholds
        if score >= self.threshold_critical:
            urgency_level = "critical"
        elif score >= self.threshold_high:
            urgency_level = "high"
        
        keywords = self.extract_urgency_keywords(text)
        
        return {
            "urgency_level": urgency_level,
            "score": score,
            "keywords": keywords,
            "probabilities": {
                level: probabilities[0][i].item()
                for i, level in enumerate(self.urgency_levels)
            }
        }

