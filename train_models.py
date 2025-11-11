"""Train sentiment analysis, ABSA, and urgency detection models on Twitter dataset."""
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np
import logging
from pathlib import Path
import sys
from tqdm import tqdm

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


def load_twitter_dataset(file_path: str, sample_size: int = None):
    """Load Twitter dataset."""
    logger.info(f"Loading dataset from: {file_path}")
    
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
        # Load in chunks for large files
        chunk_list = []
        for chunk in pd.read_csv(
            file_path,
            names=columns,
            encoding='latin-1',
            chunksize=10000,
            quoting=1
        ):
            chunk_list.append(chunk)
            if len(chunk_list) * 10000 >= 100000:  # Limit to 100k for training
                break
        df = pd.concat(chunk_list, ignore_index=True)
    
    logger.info(f"Loaded {len(df)} samples")
    return df


def prepare_sentiment_data(df):
    """Prepare data for sentiment classification (0=negative, 4=positive -> 0=negative, 1=neutral, 2=positive)."""
    texts = df['text'].astype(str).tolist()
    
    # Map: 0 -> 0 (negative), 4 -> 2 (positive)
    # For neutral, we'll use a subset or create from context
    labels = []
    for sent in df['sentiment']:
        if sent == 0:
            labels.append(0)  # negative
        elif sent == 4:
            labels.append(2)  # positive
        else:
            labels.append(1)  # neutral (shouldn't happen in this dataset)
    
    return texts, labels


def prepare_urgency_data(df):
    """Prepare data for urgency detection."""
    texts = df['text'].astype(str).tolist()
    
    # Simple heuristic: negative sentiment + urgency keywords = higher urgency
    urgency_keywords = {
        'critical': ['emergency', 'urgent', 'immediate', 'critical', 'asap', 'now', 'severe'],
        'high': ['important', 'soon', 'quickly', 'priority', 'serious', 'concern'],
        'medium': ['moderate', 'somewhat', 'fairly'],
        'low': ['minor', 'slight', 'eventually']
    }
    
    labels = []
    for idx, text in enumerate(texts):
        text_lower = text.lower()
        sentiment = df.iloc[idx]['sentiment']
        
        # Check for urgency keywords
        urgency_level = 0  # low
        for level_idx, (level, keywords) in enumerate(urgency_keywords.items()):
            if any(kw in text_lower for kw in keywords):
                urgency_level = level_idx
                break
        
        # Negative sentiment increases urgency
        if sentiment == 0 and urgency_level < 2:
            urgency_level = min(urgency_level + 1, 3)
        
        labels.append(urgency_level)
    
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


def train_sentiment_model(train_texts, train_labels, val_texts, val_labels, model_name="bert-base-uncased", output_dir="./models/sentiment"):
    """Train sentiment analysis model."""
    logger.info("Training sentiment analysis model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3  # negative, neutral, positive
    )
    model.to(device)
    
    # Create datasets
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        load_best_model_at_end=True,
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


def train_urgency_model(train_texts, train_labels, val_texts, val_labels, model_name="bert-base-uncased", output_dir="./models/urgency"):
    """Train urgency detection model."""
    logger.info("Training urgency detection model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=4  # low, medium, high, critical
    )
    model.to(device)
    
    # Create datasets
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        load_best_model_at_end=True,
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
    
    parser = argparse.ArgumentParser(description="Train models on Twitter dataset")
    parser.add_argument(
        "--file",
        type=str,
        default=r"c:\Users\prath\Downloads\twitter dataset\training.1600000.processed.noemoticon.csv",
        help="Path to Twitter dataset"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50000,
        help="Number of samples to use for training (default: 50000)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sentiment",
        choices=["sentiment", "urgency", "both"],
        help="Which model to train"
    )
    
    args = parser.parse_args()
    
    # Load dataset
    df = load_twitter_dataset(args.file, sample_size=args.sample_size)
    
    # Split data
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    logger.info(f"Train samples: {len(train_df)}, Validation samples: {len(val_df)}")
    
    # Train sentiment model
    if args.model in ["sentiment", "both"]:
        train_texts, train_labels = prepare_sentiment_data(train_df)
        val_texts, val_labels = prepare_sentiment_data(val_df)
        
        train_sentiment_model(
            train_texts, train_labels,
            val_texts, val_labels,
            output_dir="./models/sentiment"
        )
    
    # Train urgency model
    if args.model in ["urgency", "both"]:
        train_texts, train_labels = prepare_urgency_data(train_df)
        val_texts, val_labels = prepare_urgency_data(val_df)
        
        train_urgency_model(
            train_texts, train_labels,
            val_texts, val_labels,
            output_dir="./models/urgency"
        )
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()




