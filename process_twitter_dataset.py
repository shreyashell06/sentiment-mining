"""Process Twitter sentiment dataset through the NLP pipeline."""
import pandas as pd
import sys
from pathlib import Path
import logging
from tqdm import tqdm
import time

sys.path.append(str(Path(__file__).parent))

from src.nlp.pipeline import NLPPipeline
from src.utils.config_loader import get_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_twitter_dataset(file_path: str, sample_size: int = None, chunk_size: int = 10000):
    """
    Load Twitter dataset in chunks to handle large files.
    
    Args:
        file_path: Path to the CSV file
        sample_size: Number of rows to process (None for all)
        chunk_size: Number of rows to process at a time
    """
    logger.info(f"Loading dataset from: {file_path}")
    
    # Column names based on Twitter sentiment dataset format
    columns = ['sentiment', 'tweet_id', 'date', 'query', 'username', 'text']
    
    try:
        # Read in chunks
        chunk_list = []
        total_processed = 0
        
        for chunk in pd.read_csv(
            file_path,
            names=columns,
            encoding='latin-1',
            chunksize=chunk_size,
            quoting=1  # QUOTE_ALL
        ):
            if sample_size and total_processed >= sample_size:
                break
            
            # Limit chunk if we're sampling
            if sample_size:
                remaining = sample_size - total_processed
                if len(chunk) > remaining:
                    chunk = chunk.head(remaining)
            
            chunk_list.append(chunk)
            total_processed += len(chunk)
            
            if sample_size and total_processed >= sample_size:
                break
        
        df = pd.concat(chunk_list, ignore_index=True)
        logger.info(f"Loaded {len(df)} rows from dataset")
        return df
        
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise


def map_sentiment_label(label: int) -> str:
    """Map Twitter sentiment label (0/4) to our format."""
    # Twitter dataset: 0 = negative, 4 = positive
    if label == 0:
        return "negative"
    elif label == 4:
        return "positive"
    else:
        return "neutral"


def process_twitter_dataset(
    file_path: str,
    sample_size: int = None,
    batch_size: int = 100,
    save_progress: bool = True
):
    """
    Process Twitter dataset through NLP pipeline.
    
    Args:
        file_path: Path to Twitter dataset CSV
        sample_size: Number of rows to process (None for all, use small number for testing)
        batch_size: Number of texts to process in each batch
        save_progress: Whether to save progress periodically
    """
    logger.info("="*60)
    logger.info("Twitter Dataset Processing")
    logger.info("="*60)
    
    # Load dataset
    df = load_twitter_dataset(file_path, sample_size=sample_size)
    
    # Initialize pipeline
    logger.info("Initializing NLP pipeline...")
    pipeline = NLPPipeline()
    
    # Process in batches
    total_rows = len(df)
    processed = 0
    errors = 0
    
    logger.info(f"Processing {total_rows} tweets in batches of {batch_size}...")
    
    # Create progress bar
    pbar = tqdm(total=total_rows, desc="Processing tweets")
    
    for i in range(0, total_rows, batch_size):
        batch_df = df.iloc[i:i+batch_size]
        
        # Prepare texts and metadata
        texts = batch_df['text'].astype(str).tolist()
        metadata_list = []
        
        for _, row in batch_df.iterrows():
            metadata = {
                "source": "twitter_dataset",
                "category": "social_media",
                "user_id": str(row.get('username', '')),
                "tweet_id": str(row.get('tweet_id', '')),
                "original_sentiment": map_sentiment_label(row.get('sentiment', 0)),
                "date": str(row.get('date', '')),
            }
            metadata_list.append(metadata)
        
        # Process batch
        try:
            results = pipeline.process_batch(texts, metadata_list)
            processed += len([r for r in results if 'error' not in r])
            errors += len([r for r in results if 'error' in r])
            
            # Update progress
            pbar.update(len(batch_df))
            
            # Log progress periodically
            if (i + batch_size) % 1000 == 0:
                logger.info(f"Processed {processed}/{total_rows} tweets (Errors: {errors})")
            
            # Small delay to avoid overwhelming the system
            time.sleep(0.1)
            
        except Exception as e:
            logger.error(f"Error processing batch {i}-{i+batch_size}: {e}")
            errors += len(batch_df)
            pbar.update(len(batch_df))
    
    pbar.close()
    
    # Summary
    logger.info("="*60)
    logger.info("Processing Complete!")
    logger.info("="*60)
    logger.info(f"Total tweets processed: {processed}")
    logger.info(f"Errors: {errors}")
    logger.info(f"Success rate: {processed/total_rows*100:.2f}%")
    
    return {
        "total": total_rows,
        "processed": processed,
        "errors": errors
    }


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Process Twitter sentiment dataset")
    parser.add_argument(
        "--file",
        type=str,
        default=r"c:\Users\prath\Downloads\twitter dataset\training.1600000.processed.noemoticon.csv",
        help="Path to Twitter dataset CSV file"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Number of rows to process (for testing, use small number like 100)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size for processing (default: 50)"
    )
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.file).exists():
        logger.error(f"File not found: {args.file}")
        return
    
    # Warn if processing full dataset
    if args.sample is None:
        logger.warning("="*60)
        logger.warning("WARNING: Processing full dataset (1.6M rows)")
        logger.warning("This will take a very long time and use significant resources!")
        logger.warning("Consider using --sample 1000 for testing first")
        logger.warning("="*60)
        
        response = input("Continue with full dataset? (yes/no): ")
        if response.lower() != 'yes':
            logger.info("Processing cancelled")
            return
    
    # Process dataset
    try:
        results = process_twitter_dataset(
            file_path=args.file,
            sample_size=args.sample,
            batch_size=args.batch_size
        )
        
        logger.info("\n" + "="*60)
        logger.info("Next steps:")
        logger.info("1. Launch dashboard: streamlit run dashboard/main.py")
        logger.info("2. View your processed data in the dashboard")
        logger.info("="*60)
        
    except KeyboardInterrupt:
        logger.info("\nProcessing interrupted by user")
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


if __name__ == "__main__":
    main()




