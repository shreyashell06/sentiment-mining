"""Simplified script to process Twitter dataset - quick start version."""
import pandas as pd
import sys
from pathlib import Path
import logging

sys.path.append(str(Path(__file__).parent))

from src.nlp.pipeline import NLPPipeline
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_sample(file_path: str, num_samples: int = 100):
    """
    Process a small sample of the Twitter dataset for testing.
    
    Args:
        file_path: Path to the CSV file
        num_samples: Number of samples to process
    """
    logger.info(f"Processing {num_samples} samples from Twitter dataset...")
    
    # Read sample
    columns = ['sentiment', 'tweet_id', 'date', 'query', 'username', 'text']
    df = pd.read_csv(
        file_path,
        names=columns,
        encoding='latin-1',
        nrows=num_samples,
        quoting=1
    )
    
    logger.info(f"Loaded {len(df)} tweets")
    
    # Initialize pipeline
    pipeline = NLPPipeline()
    
    # Process
    texts = df['text'].astype(str).tolist()
    results = []
    
    logger.info("Processing through NLP pipeline...")
    for text in tqdm(texts, desc="Processing"):
        try:
            metadata = {
                "source": "twitter_dataset",
                "category": "social_media"
            }
            result = pipeline.process_feedback(text, metadata)
            results.append(result)
        except Exception as e:
            logger.error(f"Error processing: {e}")
    
    logger.info(f"Successfully processed {len(results)} tweets")
    logger.info("\nSample results:")
    for i, result in enumerate(results[:5], 1):
        print(f"\n{i}. Text: {result['text'][:100]}...")
        print(f"   Sentiment: {result['sentiment']['sentiment']} ({result['sentiment']['score']:.2f})")
        print(f"   Urgency: {result['urgency']['urgency_level']} ({result['urgency']['score']:.2f})")
    
    logger.info("\n✓ Processing complete! Launch dashboard to view results:")
    logger.info("  streamlit run dashboard/main.py")


if __name__ == "__main__":
    file_path = r"c:\Users\prath\Downloads\twitter dataset\training.1600000.processed.noemoticon.csv"
    
    # Process 100 samples for testing
    num_samples = 100
    
    if len(sys.argv) > 1:
        num_samples = int(sys.argv[1])
    
    process_sample(file_path, num_samples)




