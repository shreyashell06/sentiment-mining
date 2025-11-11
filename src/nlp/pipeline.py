"""Complete NLP pipeline for feedback analysis."""
import logging
from typing import Dict, List
import uuid
from datetime import datetime

from src.nlp.sentiment_analyzer import SentimentAnalyzer
from src.nlp.absa_analyzer import ABSAAnalyzer
from src.nlp.urgency_detector import UrgencyDetector
from src.database.postgres_connector import PostgreSQLConnector
from src.database.models import FeedbackAnalysis, AspectSentiment, UrgencyClassification
from src.database.mongodb_connector import MongoDBConnector

logger = logging.getLogger(__name__)


class NLPPipeline:
    """Complete NLP pipeline for feedback analysis."""
    
    def __init__(self):
        """Initialize NLP pipeline."""
        logger.info("Initializing NLP pipeline...")
        self.sentiment_analyzer = SentimentAnalyzer()
        self.absa_analyzer = ABSAAnalyzer()
        self.urgency_detector = UrgencyDetector()
        self.postgres = PostgreSQLConnector()
        
        # MongoDB is optional
        try:
            self.mongodb = MongoDBConnector()
            self.mongodb_available = True
        except Exception as e:
            logger.warning(f"MongoDB unavailable ({e}), continuing without it")
            self.mongodb = None
            self.mongodb_available = False
        
        logger.info("NLP pipeline initialized")
    
    def process_feedback(self, text: str, metadata: Dict = None) -> Dict:
        """Process a single feedback text through the complete pipeline."""
        feedback_id = str(uuid.uuid4())
        
        # Store raw feedback in MongoDB (if available)
        if self.mongodb_available and self.mongodb:
            try:
                raw_data = {
                    "feedback_id": feedback_id,
                    "text": text,
                    "metadata": metadata or {},
                    "created_at": datetime.utcnow()
                }
                self.mongodb.insert_feedback(raw_data)
            except Exception as e:
                logger.warning(f"Failed to store in MongoDB: {e}")
        
        # Sentiment Analysis
        sentiment_result = self.sentiment_analyzer.analyze(text)
        
        # ABSA Analysis
        absa_result = self.absa_analyzer.analyze(text)
        
        # Urgency Detection
        urgency_result = self.urgency_detector.detect(text)
        
        # Prepare results
        results = {
            "feedback_id": feedback_id,
            "text": text,
            "sentiment": sentiment_result,
            "absa": absa_result,
            "urgency": urgency_result,
            "metadata": metadata
        }
        
        # Store in PostgreSQL
        self._store_results(results)
        
        return results
    
    def process_batch(self, texts: List[str], metadata_list: List[Dict] = None) -> List[Dict]:
        """Process multiple feedback texts."""
        results = []
        metadata_list = metadata_list or [{}] * len(texts)
        
        for text, metadata in zip(texts, metadata_list):
            try:
                result = self.process_feedback(text, metadata)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing feedback: {e}")
                results.append({"error": str(e), "text": text})
        
        return results
    
    def _store_results(self, results: Dict):
        """Store analysis results in PostgreSQL."""
        try:
            with self.postgres.get_session() as session:
                # Store main feedback analysis
                feedback_analysis = FeedbackAnalysis(
                    feedback_id=results["feedback_id"],
                    raw_text=results["text"],
                    overall_sentiment=results["sentiment"]["sentiment"],
                    sentiment_score=results["sentiment"]["score"],
                    urgency_level=results["urgency"]["urgency_level"],
                    urgency_score=results["urgency"]["score"],
                    aspect_sentiments=results["absa"]["aspects"],
                    source=results.get("metadata", {}).get("source"),
                    category=results.get("metadata", {}).get("category")
                )
                session.add(feedback_analysis)
                
                # Store aspect sentiments
                for aspect, aspect_data in results["absa"]["aspects"].items():
                    aspect_sentiment = AspectSentiment(
                        feedback_id=results["feedback_id"],
                        aspect=aspect,
                        sentiment=aspect_data["sentiment"],
                        confidence=aspect_data["score"],
                        extracted_text=aspect_data.get("extracted_text")
                    )
                    session.add(aspect_sentiment)
                
                # Store urgency classification
                urgency_class = UrgencyClassification(
                    feedback_id=results["feedback_id"],
                    urgency_level=results["urgency"]["urgency_level"],
                    urgency_score=results["urgency"]["score"],
                    keywords=results["urgency"]["keywords"]
                )
                session.add(urgency_class)
                
        except Exception as e:
            logger.error(f"Error storing results: {e}")

