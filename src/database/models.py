"""SQLAlchemy models for feedback analysis."""
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()


class FeedbackAnalysis(Base):
    """Feedback analysis results table."""
    __tablename__ = "feedback_analysis"
    
    id = Column(Integer, primary_key=True, index=True)
    feedback_id = Column(String, unique=True, index=True)
    raw_text = Column(Text, nullable=False)
    overall_sentiment = Column(String, nullable=False)  # positive, negative, neutral
    sentiment_score = Column(Float, nullable=False)
    urgency_level = Column(String, nullable=False)  # low, medium, high, critical
    urgency_score = Column(Float, nullable=False)
    
    # Aspect-based sentiment scores (JSON)
    aspect_sentiments = Column(JSON, nullable=True)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Additional metadata
    source = Column(String, nullable=True)
    category = Column(String, nullable=True)


class AspectSentiment(Base):
    """Detailed aspect sentiment analysis."""
    __tablename__ = "aspect_sentiment"
    
    id = Column(Integer, primary_key=True, index=True)
    feedback_id = Column(String, index=True)
    aspect = Column(String, nullable=False)
    sentiment = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    extracted_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class UrgencyClassification(Base):
    """Urgency classification results."""
    __tablename__ = "urgency_classification"
    
    id = Column(Integer, primary_key=True, index=True)
    feedback_id = Column(String, index=True)
    urgency_level = Column(String, nullable=False)
    urgency_score = Column(Float, nullable=False)
    keywords = Column(JSON, nullable=True)  # Keywords that triggered urgency
    created_at = Column(DateTime, default=datetime.utcnow)




