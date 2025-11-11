"""Aspect-Based Sentiment Analysis (ABSA)."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List
import logging
import re

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class ABSAAnalyzer:
    """Aspect-Based Sentiment Analysis using BERT."""
    
    def __init__(self, model_name: str = None, device: str = None):
        """Initialize ABSA analyzer."""
        config = get_config()
        self.model_name = model_name or config['model']['name']
        self.device = device or (config['model']['device'] if torch.cuda.is_available() else "cpu")
        self.max_length = config['model']['max_length']
        self.aspects = config['absa']['aspects']
        
        logger.info(f"Loading ABSA model: {self.model_name} on {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # For ABSA, we'll use a sequence classification model
        # In production, you might want to use a specialized ABSA model
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=3
        )
        self.model.to(self.device)
        self.model.eval()
        
        # Aspect keywords for extraction
        self.aspect_keywords = {
            "service_quality": ["service", "quality", "professional", "care", "treatment"],
            "response_time": ["response", "time", "wait", "delay", "quick", "fast", "slow"],
            "doctor_expertise": ["doctor", "expertise", "knowledge", "experience", "skill"],
            "platform_usability": ["platform", "app", "website", "interface", "easy", "difficult"],
            "pricing": ["price", "cost", "affordable", "expensive", "payment"],
            "overall_satisfaction": ["satisfied", "happy", "disappointed", "recommend", "overall"]
        }
    
    def extract_aspects(self, text: str) -> Dict[str, List[str]]:
        """Extract aspect-related sentences from text."""
        text_lower = text.lower()
        aspect_sentences = {}
        
        for aspect, keywords in self.aspect_keywords.items():
            sentences = []
            # Simple sentence splitting
            sentence_pattern = r'[.!?]+'
            sentences_list = re.split(sentence_pattern, text)
            
            for sentence in sentences_list:
                sentence_lower = sentence.lower()
                if any(keyword in sentence_lower for keyword in keywords):
                    sentences.append(sentence.strip())
            
            if sentences:
                aspect_sentences[aspect] = sentences
        
        return aspect_sentences
    
    def analyze_aspect(self, text: str, aspect_text: str) -> Dict:
        """Analyze sentiment for a specific aspect."""
        # Combine aspect context with text
        combined_text = f"{aspect_text} {text}"
        
        inputs = self.tokenizer(
            combined_text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
        
        predicted_id = torch.argmax(probabilities, dim=-1).item()
        sentiment_labels = {0: "negative", 1: "neutral", 2: "positive"}
        sentiment = sentiment_labels[predicted_id]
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
    
    def analyze(self, text: str) -> Dict:
        """Perform aspect-based sentiment analysis."""
        aspect_sentences = self.extract_aspects(text)
        aspect_results = {}
        
        for aspect, sentences in aspect_sentences.items():
            if sentences:
                # Analyze the first relevant sentence for each aspect
                aspect_text = " ".join(sentences[:1])
                result = self.analyze_aspect(text, aspect_text)
                aspect_results[aspect] = {
                    **result,
                    "extracted_text": aspect_text
                }
            else:
                # No aspect found, use overall sentiment
                aspect_results[aspect] = {
                    "sentiment": "neutral",
                    "score": 0.5,
                    "extracted_text": None
                }
        
        return {
            "aspects": aspect_results,
            "text": text
        }




