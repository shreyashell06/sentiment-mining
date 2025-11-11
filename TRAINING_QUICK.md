# Quick Training Session (2000 samples)

## Training Configuration

**Sample Size:** 2,000 rows per dataset (4,000 total)
- Twitter Dataset: 2,000 samples
- Consultations Dataset: 2,000 samples

**Models:**
- Sentiment Model: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- Urgency Model: `distilbert-base-uncased`

**Training Settings:**
- Epochs: 2
- Batch Size: 8
- Device: CPU
- Estimated Time: **1-2 hours** (much faster with reduced dataset!)

## Output Locations

- Sentiment: `./models/sentiment/`
- Urgency: `./models/urgency/`

## Monitor Progress

```bash
python check_training_status.py
```

## After Training

1. Models will be automatically loaded by the dashboard
2. Refresh http://localhost:8501
3. Test with the "Analyze Text" tab
4. Accuracy should be good with 2,000 samples per dataset

