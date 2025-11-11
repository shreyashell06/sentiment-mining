"""Train models on multiple datasets."""
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
import logging
from pathlib import Path
import sys
from tqdm import tqdm

from src.utils.config_loader import get_config

sys.path.append(str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentDataset(Dataset):
    """Dataset for sentiment analysis."""
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def load_dataset(file_path: str, dataset_type: str = "auto", sample_size: int = None):
    """Load dataset based on type."""
    logger.info(f"Loading dataset from: {file_path}")
    
    # Auto-detect dataset type from filename
    if dataset_type == "auto":
        file_lower = file_path.lower()
        if "twitter" in file_lower or "tweet" in file_lower:
            dataset_type = "twitter"
        elif "consultation" in file_lower:
            dataset_type = "consultations"
        else:
            dataset_type = "generic"
    
    if dataset_type == "twitter":
        columns = ['sentiment', 'tweet_id', 'date', 'query', 'username', 'text']
        if sample_size:
            df = pd.read_csv(
                file_path,
                names=columns,
                encoding='latin-1',
                nrows=sample_size,
                quoting=1
            )
        else:
            chunk_list = []
            for chunk in pd.read_csv(
                file_path,
                names=columns,
                encoding='latin-1',
                chunksize=10000,
                quoting=1
            ):
                chunk_list.append(chunk)
                if len(chunk_list) * 10000 >= 100000:
                    break
            df = pd.concat(chunk_list, ignore_index=True)
    elif dataset_type == "consultations":
        # Consultations dataset
        try:
            df = pd.read_csv(file_path, encoding='utf-8', nrows=sample_size if sample_size else None)
            logger.info(f"Consultations dataset columns: {df.columns.tolist()}")
            logger.info(f"Loaded {len(df)} consultation records")
        except Exception as e:
            logger.error(f"Error loading consultations dataset: {e}")
            return None, None
    else:
        # Generic CSV - try to detect format
        try:
            df = pd.read_csv(file_path, encoding='latin-1', nrows=sample_size if sample_size else None)
            logger.info(f"Dataset columns: {df.columns.tolist()}")
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return None, None
    
    logger.info(f"Loaded {len(df)} samples from {dataset_type} dataset")
    return df, dataset_type


def prepare_sentiment_data(df, dataset_type: str):
    """Prepare data for sentiment classification."""
    texts = []
    labels = []
    
    if dataset_type == "twitter":
        # Twitter: 0=negative, 4=positive
        for _, row in df.iterrows():
            texts.append(str(row['text']))
            if row['sentiment'] == 0:
                labels.append(0)  # negative
            elif row['sentiment'] == 4:
                labels.append(2)  # positive
            else:
                labels.append(1)  # neutral
    elif dataset_type == "consultations":
        # Consultations dataset - use description_en as text
        # Since there's no explicit sentiment, we'll use a simple heuristic or create balanced labels
        for _, row in df.iterrows():
            text = str(row.get('description_en', '')) or str(row.get('title_en', ''))
            if text and text != 'nan' and len(text.strip()) > 10:
                texts.append(text)
                # Simple heuristic: check for negative/positive keywords
                text_lower = text.lower()
                neg_words = ['problem', 'issue', 'concern', 'difficult', 'challenge', 'barrier', 'lack']
                pos_words = ['improve', 'better', 'good', 'excellent', 'support', 'help', 'benefit']
                
                neg_count = sum(1 for word in neg_words if word in text_lower)
                pos_count = sum(1 for word in pos_words if word in text_lower)
                
                if neg_count > pos_count:
                    labels.append(0)  # negative
                elif pos_count > neg_count:
                    labels.append(2)  # positive
                else:
                    labels.append(1)  # neutral
    else:
        # Generic dataset - try to find text and sentiment columns
        text_col = None
        sentiment_col = None
        
        # Try common column names
        for col in df.columns:
            col_lower = col.lower()
            if 'text' in col_lower or 'comment' in col_lower or 'review' in col_lower or 'description' in col_lower:
                text_col = col
            if 'sentiment' in col_lower or 'label' in col_lower or 'class' in col_lower:
                sentiment_col = col
        
        if text_col:
            for _, row in df.iterrows():
                text = str(row[text_col])
                if text and text != 'nan' and len(text.strip()) > 10:
                    texts.append(text)
                    if sentiment_col:
                        # Map sentiment to 0, 1, 2
                        sent = str(row[sentiment_col]).lower()
                        if 'neg' in sent or sent == '0' or sent == '-1':
                            labels.append(0)  # negative
                        elif 'pos' in sent or sent == '2' or sent == '4' or sent == '1':
                            labels.append(2)  # positive
                        else:
                            labels.append(1)  # neutral
                    else:
                        # No sentiment column - use heuristic
                        text_lower = text.lower()
                        neg_words = ['problem', 'issue', 'concern', 'difficult', 'challenge']
                        pos_words = ['improve', 'better', 'good', 'excellent', 'support']
                        neg_count = sum(1 for word in neg_words if word in text_lower)
                        pos_count = sum(1 for word in pos_words if word in text_lower)
                        if neg_count > pos_count:
                            labels.append(0)
                        elif pos_count > neg_count:
                            labels.append(2)
                        else:
                            labels.append(1)
        else:
            logger.warning(f"Could not find text column in dataset. Available: {df.columns.tolist()}")
            return None, None
    
    if len(texts) == 0:
        logger.warning("No valid texts found in dataset")
        return None, None
    
    return texts, labels


def prepare_urgency_data(df, dataset_type: str):
    """Prepare data for urgency detection."""
    texts = []
    labels = []
    
    urgency_keywords = {
        'critical': ['emergency', 'urgent', 'immediate', 'critical', 'asap', 'now', 'severe', 'crisis'],
        'high': ['important', 'soon', 'quickly', 'priority', 'serious', 'concern', 'as soon as possible'],
        'medium': ['moderate', 'somewhat', 'fairly', 'should', 'need'],
        'low': ['minor', 'slight', 'eventually', 'when possible', 'optional']
    }
    
    if dataset_type == "twitter":
        text_col = 'text'
        sentiment_col = 'sentiment'
    elif dataset_type == "consultations":
        text_col = 'description_en'
        sentiment_col = None
        # Check if status indicates urgency
        status_col = 'status'
    else:
        # Find text column
        text_col = None
        sentiment_col = None
        for col in df.columns:
            col_lower = col.lower()
            if 'text' in col_lower or 'comment' in col_lower or 'description' in col_lower:
                text_col = col
            if 'sentiment' in col_lower:
                sentiment_col = col
        
        if not text_col:
            logger.warning("Could not find text column")
            return None, None
        status_col = None
    
    for idx, row in df.iterrows():
        if dataset_type == "consultations":
            text = str(row.get('description_en', '')) or str(row.get('title_en', ''))
        else:
            text = str(row[text_col])
        
        if not text or text == 'nan' or len(text.strip()) < 10:
            continue
        
        texts.append(text)
        
        text_lower = text.lower()
        urgency_level = 0  # low
        
        # Check for urgency keywords
        for level_idx, (level, keywords) in enumerate(urgency_keywords.items()):
            if any(kw in text_lower for kw in keywords):
                urgency_level = level_idx
                break
        
        # Negative sentiment increases urgency
        if sentiment_col and row.get(sentiment_col) == 0:
            urgency_level = min(urgency_level + 1, 3)
        
        # For consultations, check status
        if dataset_type == "consultations" and status_col:
            status = str(row.get(status_col, '')).upper()
            if status == 'C':  # Closed/Completed might be less urgent
                urgency_level = max(0, urgency_level - 1)
        
        labels.append(urgency_level)
    
    if len(texts) == 0:
        logger.warning("No valid texts found for urgency detection")
        return None, None
    
    return texts, labels


def compute_metrics(eval_pred):
    """Compute metrics for evaluation."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def train_model(train_texts, train_labels, val_texts, val_labels, 
                model_name="bert-base-uncased", output_dir="./models/sentiment", 
                num_labels=3, task_name="sentiment"):
    """Train a model."""
    logger.info(f"Training {task_name} model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels
    )
    model.to(device)
    
    # Create datasets
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=0,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=1,
        load_best_model_at_end=False,
        metric_for_best_model="f1",
        greater_is_better=True,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Evaluate
    logger.info("Evaluating...")
    eval_results = trainer.evaluate()
    logger.info(f"Validation Results: {eval_results}")
    
    # Save model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")
    
    return model, tokenizer


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train models on multiple datasets")
    parser.add_argument(
        "--twitter-file",
        type=str,
        default=r"c:\Users\prath\Downloads\twitter dataset\training.1600000.processed.noemoticon.csv",
        help="Path to Twitter dataset"
    )
    parser.add_argument(
        "--additional-file",
        type=str,
        default=None,
        help="Path to additional dataset"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=20000,
        help="Number of samples per dataset (default: 20000)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sentiment",
        choices=["sentiment", "urgency", "both"],
        help="Which model to train"
    )
    
    args = parser.parse_args()
    
    # Load datasets
    all_dfs = []
    
    # Load Twitter dataset
    if Path(args.twitter_file).exists():
        df_twitter, _ = load_dataset(args.twitter_file, "twitter", args.sample_size)
        if df_twitter is not None:
            all_dfs.append((df_twitter, "twitter"))
            logger.info(f"Loaded Twitter dataset: {len(df_twitter)} samples")
    else:
        logger.warning(f"Twitter dataset not found: {args.twitter_file}")
    
    # Load additional dataset if provided
    if args.additional_file and Path(args.additional_file).exists():
        df_additional, dataset_type = load_dataset(args.additional_file, "auto", args.sample_size)
        if df_additional is not None:
            all_dfs.append((df_additional, dataset_type))
            logger.info(f"Loaded additional dataset ({dataset_type}): {len(df_additional)} samples")
    else:
        logger.info("No additional dataset provided or file not found")
    
    if not all_dfs:
        logger.error("No datasets loaded!")
        return
    
    # Log dataset summary
    logger.info("="*60)
    logger.info("Dataset Summary:")
    for df, dataset_type in all_dfs:
        logger.info(f"  {dataset_type}: {len(df)} samples")
    logger.info("="*60)
    
    config = get_config()
    sentiment_model_name = config['model'].get('sentiment_model_name', config['model']['name'])
    urgency_model_name = config['model'].get('urgency_model_name', config['model']['name'])

    # Train sentiment model
    if args.model in ["sentiment", "both"]:
        # Prepare data from each dataset separately, then combine
        all_train_texts = []
        all_train_labels = []
        all_val_texts = []
        all_val_labels = []
        
        # Process each dataset separately
        for df, dataset_type in all_dfs:
            # Split this dataset
            df_train, df_val = train_test_split(df, test_size=0.2, random_state=42)
            
            # Prepare data for this dataset type
            train_texts, train_labels = prepare_sentiment_data(df_train, dataset_type)
            val_texts, val_labels = prepare_sentiment_data(df_val, dataset_type)
            
            if train_texts and train_labels:
                all_train_texts.extend(train_texts)
                all_train_labels.extend(train_labels)
                logger.info(f"Added {len(train_texts)} {dataset_type} samples to training set")
            if val_texts and val_labels:
                all_val_texts.extend(val_texts)
                all_val_labels.extend(val_labels)
                logger.info(f"Added {len(val_texts)} {dataset_type} samples to validation set")
        
        if all_train_texts and all_train_labels:
            logger.info(f"Training sentiment model with {len(all_train_texts)} total samples")
            train_model(
                all_train_texts, all_train_labels,
                all_val_texts, all_val_labels,
                output_dir="./models/sentiment",
                num_labels=3,
                task_name="sentiment",
                model_name=sentiment_model_name
            )
        else:
            logger.error("Failed to prepare sentiment data")
    
    # Train urgency model
    if args.model in ["urgency", "both"]:
        all_train_texts = []
        all_train_labels = []
        all_val_texts = []
        all_val_labels = []
        
        # Process each dataset separately
        for df, dataset_type in all_dfs:
            # Split this dataset
            df_train, df_val = train_test_split(df, test_size=0.2, random_state=42)
            
            # Prepare data for this dataset type
            train_texts, train_labels = prepare_urgency_data(df_train, dataset_type)
            val_texts, val_labels = prepare_urgency_data(df_val, dataset_type)
            
            if train_texts and train_labels:
                all_train_texts.extend(train_texts)
                all_train_labels.extend(train_labels)
                logger.info(f"Added {len(train_texts)} {dataset_type} samples to urgency training set")
            if val_texts and val_labels:
                all_val_texts.extend(val_texts)
                all_val_labels.extend(val_labels)
                logger.info(f"Added {len(val_texts)} {dataset_type} samples to urgency validation set")
        
        if all_train_texts and all_train_labels:
            logger.info(f"Training urgency model with {len(all_train_texts)} total samples")
            train_model(
                all_train_texts, all_train_labels,
                all_val_texts, all_val_labels,
                output_dir="./models/urgency",
                num_labels=4,
                task_name="urgency",
                model_name=urgency_model_name
            )
        else:
            logger.error("Failed to prepare urgency data")
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()

