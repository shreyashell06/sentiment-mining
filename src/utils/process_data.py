"""Utility script to process feedback data from files."""
import pandas as pd
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.nlp.pipeline import NLPPipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_csv_file(file_path: str, text_column: str = "text"):
    """Process feedback data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        
        if text_column not in df.columns:
            logger.error(f"Column '{text_column}' not found in CSV file")
            return
        
        pipeline = NLPPipeline()
        
        texts = df[text_column].tolist()
        metadata_list = []
        
        # Extract metadata if available
        for _, row in df.iterrows():
            metadata = {
                "source": row.get("source", "csv_file"),
                "category": row.get("category"),
                "user_id": str(row.get("user_id", "")),
            }
            metadata_list.append(metadata)
        
        # Process batch
        results = pipeline.process_batch(texts, metadata_list)
        
        logger.info(f"Processed {len(results)} feedback entries")
        return results
        
    except Exception as e:
        logger.error(f"Error processing CSV file: {e}")
        raise


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python process_data.py <csv_file_path> [text_column_name]")
        sys.exit(1)
    
    file_path = sys.argv[1]
    text_column = sys.argv[2] if len(sys.argv) > 2 else "text"
    
    process_csv_file(file_path, text_column)




