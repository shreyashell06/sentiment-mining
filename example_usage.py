"""Example usage of the feedback analysis pipeline."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.nlp.pipeline import NLPPipeline
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def example_single_feedback():
    """Example: Process a single feedback."""
    logger.info("Example: Processing single feedback")
    
    pipeline = NLPPipeline()
    
    sample_feedback = """
    The consultation was excellent! The doctor was very professional and 
    responded quickly to my concerns. However, the platform interface 
    could be more user-friendly. Overall, I'm satisfied with the service.
    """
    
    result = pipeline.process_feedback(
        sample_feedback,
        metadata={"source": "example", "category": "general"}
    )
    
    print("\n=== Analysis Results ===")
    print(f"Feedback ID: {result['feedback_id']}")
    print(f"\nSentiment: {result['sentiment']['sentiment']} (Score: {result['sentiment']['score']:.2f})")
    print(f"Urgency: {result['urgency']['urgency_level']} (Score: {result['urgency']['score']:.2f})")
    print(f"\nAspect-Based Sentiment:")
    for aspect, data in result['absa']['aspects'].items():
        print(f"  - {aspect}: {data['sentiment']} (Score: {data['score']:.2f})")
    
    return result


def example_batch_feedback():
    """Example: Process multiple feedbacks."""
    logger.info("Example: Processing batch feedback")
    
    pipeline = NLPPipeline()
    
    sample_feedbacks = [
        "Great service! Very satisfied with the consultation.",
        "The response time was too slow. Need improvement.",
        "Excellent doctor expertise and professional care.",
        "Platform is difficult to use. Urgent fix needed!",
        "Good overall experience but pricing is high."
    ]
    
    results = pipeline.process_batch(sample_feedbacks)
    
    print(f"\n=== Processed {len(results)} feedbacks ===")
    for i, result in enumerate(results, 1):
        if 'error' not in result:
            print(f"\n{i}. Sentiment: {result['sentiment']['sentiment']}, "
                  f"Urgency: {result['urgency']['urgency_level']}")
        else:
            print(f"\n{i}. Error: {result['error']}")
    
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("E-Consultation Feedback Analysis - Example Usage")
    print("=" * 60)
    
    # Note: Make sure database is initialized before running
    # Run: python src/database/init_db.py
    
    try:
        # Example 1: Single feedback
        example_single_feedback()
        
        print("\n" + "=" * 60 + "\n")
        
        # Example 2: Batch processing
        example_batch_feedback()
        
    except Exception as e:
        logger.error(f"Error running examples: {e}")
        print("\nNote: Make sure you have:")
        print("1. Initialized the database (python src/database/init_db.py)")
        print("2. Set up your .env file with database credentials")
        print("3. Installed all dependencies (pip install -r requirements.txt)")




