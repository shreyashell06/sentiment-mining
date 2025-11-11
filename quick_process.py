"""Quick script to process a small batch of data for dashboard."""
import pandas as pd
import sys
from pathlib import Path
import logging

sys.path.append(str(Path(__file__).parent))

from src.nlp.pipeline import NLPPipeline
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def quick_process(num_samples: int = 200):
    """Process a small batch quickly."""
    logger.info(f"Quick processing {num_samples} samples...")
    
    # Try Twitter dataset first
    twitter_file = r"c:\Users\prath\Downloads\twitter dataset\training.1600000.processed.noemoticon.csv"
    consultations_file = r"C:\Users\prath\Downloads\consultations.csv"
    
    pipeline = NLPPipeline()
    processed = 0
    
    # Process Twitter samples
    if Path(twitter_file).exists():
        try:
            columns = ['sentiment', 'tweet_id', 'date', 'query', 'username', 'text']
            df = pd.read_csv(
                twitter_file,
                names=columns,
                encoding='latin-1',
                nrows=num_samples,
                quoting=1
            )
            
            logger.info(f"Processing {len(df)} Twitter samples...")
            for text in tqdm(df['text'].astype(str).tolist()[:num_samples], desc="Twitter"):
                try:
                    metadata = {"source": "twitter", "category": "social_media"}
                    pipeline.process_feedback(text, metadata)
                    processed += 1
                except Exception as e:
                    logger.error(f"Error: {e}")
        except Exception as e:
            logger.error(f"Twitter processing error: {e}")
    
    # Process consultations if needed
    if processed < num_samples and Path(consultations_file).exists():
        try:
            df = pd.read_csv(consultations_file, nrows=num_samples - processed)
            logger.info(f"Processing {len(df)} consultation samples...")
            
            for idx, row in tqdm(df.iterrows(), total=len(df), desc="Consultations"):
                if processed >= num_samples:
                    break
                try:
                    # Combine title and description
                    text = f"{row.get('title_en', '')} {row.get('description_en', '')}".strip()
                    if text:
                        metadata = {"source": "consultations", "category": "consultation"}
                        pipeline.process_feedback(text, metadata)
                        processed += 1
                except Exception as e:
                    logger.error(f"Error: {e}")
        except Exception as e:
            logger.error(f"Consultation processing error: {e}")
    
    logger.info(f"✓ Processed {processed} samples! Dashboard should now show data.")


if __name__ == "__main__":
    num = 200
    if len(sys.argv) > 1:
        num = int(sys.argv[1])
    quick_process(num)


