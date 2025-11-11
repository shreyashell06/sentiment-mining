# Training Status

## Current Training Session

**Started:** Training both sentiment and urgency models
**Datasets:**
- Twitter Dataset: `c:\Users\prath\Downloads\twitter dataset\training.1600000.processed.noemoticon.csv`
- Consultations Dataset: `C:\Users\prath\Downloads\consultations.csv`
- Sample Size: 5,000 samples from each dataset (10,000 total)

**Models Being Trained:**
1. **Sentiment Model**: Using `cardiffnlp/twitter-roberta-base-sentiment-latest`
2. **Urgency Model**: Using `distilbert-base-uncased`

**Training Configuration:**
- Epochs: 2 (optimized for speed)
- Batch Size: 8
- Device: CPU
- Evaluation: Every 200 steps
- Save: Every 200 steps

## Expected Output Locations

- Sentiment Model: `./models/sentiment/`
- Urgency Model: `./models/urgency/`

## Monitor Training

To check training status:
```bash
python check_training_status.py
```

To see detailed logs, check the terminal/console where training was started.

## Estimated Time

- Training is running on CPU
- Estimated time: 2-4 hours for both models (depending on CPU speed)
- Progress is shown in the terminal with progress bars

## After Training Completes

1. Models will automatically be used by the dashboard
2. Refresh the dashboard at http://localhost:8501
3. The "Analyze Text" tab will use the trained models
4. Accuracy should improve significantly

## Note

Training is running in the background. You can continue using the dashboard while training completes. The models will be automatically loaded when they're ready.


