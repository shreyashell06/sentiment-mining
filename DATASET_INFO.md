# Twitter Sentiment Dataset Information

## Dataset Details

- **File**: `training.1600000.processed.noemoticon.csv`
- **Size**: ~1.6 million tweets
- **Format**: CSV with 6 columns
- **Encoding**: Latin-1

## Column Structure

1. **sentiment** (0 or 4)
   - `0` = Negative sentiment
   - `4` = Positive sentiment

2. **tweet_id** - Unique tweet identifier

3. **date** - Tweet timestamp

4. **query** - Search query (usually "NO_QUERY")

5. **username** - Twitter username

6. **text** - Tweet text content

## Processing Recommendations

### For Testing/Development
Start with a small sample to test the pipeline:
```bash
python process_twitter_dataset_simple.py 100
```

### For Development
Process 1,000-10,000 samples to see meaningful results:
```bash
python process_twitter_dataset.py --sample 1000 --batch-size 50
```

### For Production/Full Analysis
Process the entire dataset (expect 6-12+ hours depending on hardware):
```bash
python process_twitter_dataset.py --batch-size 50
```

## Performance Tips

1. **Batch Size**: Adjust `--batch-size` based on your system:
   - CPU only: 10-20
   - GPU available: 50-100
   - High-end GPU: 100-200

2. **Memory Management**: 
   - The script processes in chunks to handle large files
   - Monitor memory usage and reduce batch size if needed

3. **Database**: 
   - Ensure PostgreSQL has sufficient storage
   - Consider indexing on `feedback_id` and `created_at` for faster queries

4. **Progress Tracking**:
   - The script shows progress bars
   - Results are saved incrementally to database
   - You can stop and resume (though you'll need to track processed IDs)

## Expected Output

After processing, you'll have:
- **Sentiment Analysis**: Overall positive/negative/neutral classification
- **Aspect-Based Analysis**: Sentiment for 6 aspects (service, response time, etc.)
- **Urgency Detection**: Classification of urgency levels
- **Stored in Database**: All results in PostgreSQL for dashboard visualization

## Notes

- The original dataset labels (0/4) are preserved in metadata
- Our NLP pipeline will re-analyze sentiment using BERT (may differ from original labels)
- This provides a comparison between rule-based and ML-based sentiment analysis




