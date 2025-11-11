# Model Training Guide

## Current Status

**The models are NOT trained yet!** They are currently using the base BERT model with randomly initialized classifier heads, which means they won't perform well for your specific task.

## Why Train?

The warnings you see:
```
Some weights of BertForSequenceClassification were not initialized from the model checkpoint
You should probably TRAIN this model on a down-stream task
```

This means the models need to be fine-tuned on your Twitter sentiment dataset to work properly.

## How to Train

### Quick Start (Recommended for Testing)

Train on 10,000 samples (fast, ~10-15 minutes):
```bash
python train_models.py --sample-size 10000 --model both
```

### Full Training

Train on 50,000 samples (better results, ~1-2 hours):
```bash
python train_models.py --sample-size 50000 --model both
```

### Train Individual Models

**Sentiment only:**
```bash
python train_models.py --sample-size 50000 --model sentiment
```

**Urgency only:**
```bash
python train_models.py --sample-size 50000 --model urgency
```

## Training Options

- `--file`: Path to your Twitter dataset (default: already configured)
- `--sample-size`: Number of samples to use (default: 50000)
- `--model`: Which model to train (`sentiment`, `urgency`, or `both`)

## What Happens During Training

1. **Data Loading**: Loads Twitter dataset
2. **Data Preparation**: 
   - Sentiment: Maps 0→negative, 4→positive
   - Urgency: Creates labels based on keywords and sentiment
3. **Train/Val Split**: 80% training, 20% validation
4. **Fine-tuning**: Trains BERT on your data for 3 epochs
5. **Evaluation**: Shows accuracy, F1, precision, recall
6. **Model Saving**: Saves trained models to `./models/sentiment/` and `./models/urgency/`

## After Training

Once training is complete, the dashboard will automatically use the trained models instead of the base BERT model. You'll see:
- Better accuracy in sentiment analysis
- More accurate urgency detection
- Improved aspect-based sentiment analysis

## Training Requirements

- GPU recommended (but will work on CPU, just slower)
- ~2-4 GB RAM for 50k samples
- ~30-60 minutes for 50k samples on CPU
- ~5-10 minutes for 50k samples on GPU

## Expected Results

After training on 50k samples, you should see:
- **Sentiment Accuracy**: ~85-90%
- **Urgency Accuracy**: ~70-80%
- Much better predictions in the dashboard!

## Troubleshooting

**Out of Memory?**
- Reduce `--sample-size` to 10000 or 20000
- Reduce batch size in `train_models.py` (change `per_device_train_batch_size=16` to `8`)

**Training too slow?**
- Use smaller sample size
- Use GPU if available
- Reduce number of epochs (change `num_train_epochs=3` to `2`)




