# Quick Start Guide

## Prerequisites

1. **Python 3.8+** installed
2. **PostgreSQL** database running
3. **MongoDB** (optional, for raw data storage)
4. **Kafka or RabbitMQ** (optional, for message queue ingestion)

## Step-by-Step Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or use the setup script:
```bash
python setup.py
```

### 2. Configure Environment

Copy the environment template and fill in your credentials:
```bash
# On Windows (PowerShell)
Copy-Item env_template.txt .env

# On Linux/Mac
cp env_template.txt .env
```

Edit `.env` and update:
- PostgreSQL connection details
- MongoDB connection details (if using)
- Message queue settings (if using)

### 3. Initialize Database

Create the database tables:
```bash
python src/database/init_db.py
```

Make sure PostgreSQL is running and accessible with the credentials in your `.env` file.

### 4. Test the Pipeline

Run the example script to test the NLP pipeline:
```bash
python example_usage.py
```

### 5. Process Your Dataset

**For Twitter Sentiment Dataset:**

Quick test with 100 samples:
```bash
python process_twitter_dataset_simple.py 100
```

Process larger sample (recommended for first run):
```bash
python process_twitter_dataset.py --sample 1000 --batch-size 50
```

Process full dataset (WARNING: 1.6M rows - takes hours!):
```bash
python process_twitter_dataset.py --batch-size 50
```

**For Other CSV Files:**
```bash
python src/utils/process_data.py data/raw/your_dataset.csv text_column_name
```

**For Message Queue:**
Start the ingestion service:
```bash
python src/ingestion/ingestion_service.py
```

Then send messages to your Kafka/RabbitMQ queue.

### 6. Launch Dashboard

Start the Streamlit dashboard:
```bash
streamlit run dashboard/main.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Using the Dashboard

1. **View Metrics**: See overall sentiment distribution and key statistics
2. **Filter Data**: Use sidebar filters to analyze specific time periods, sentiments, or urgency levels
3. **Explore Aspects**: View aspect-based sentiment analysis for different feedback categories
4. **Export Data**: Download analysis results as CSV

## Architecture Overview

```
┌─────────────┐
│   Dataset   │
└──────┬──────┘
       │
       ▼
┌─────────────────┐     ┌──────────────┐
│ Message Queue   │────▶│ NLP Pipeline │
│ (Kafka/RabbitMQ)│     │  (BERT/ABSA) │
└─────────────────┘     └──────┬───────┘
                                │
                ┌───────────────┼───────────────┐
                ▼               ▼               ▼
        ┌───────────┐  ┌───────────┐  ┌───────────┐
        │PostgreSQL │  │ MongoDB   │  │ Dashboard │
        │(Analysis) │  │  (Raw)    │  │(Streamlit)│
        └───────────┘  └───────────┘  └───────────┘
```

## Troubleshooting

### Database Connection Errors
- Verify PostgreSQL is running: `pg_isready` or check service status
- Check credentials in `.env` file
- Ensure database exists: `CREATE DATABASE feedback_db;`

### Model Download Issues
- First run will download BERT models (~400MB)
- Ensure stable internet connection
- Models are cached in `./models/cache/`

### Memory Issues
- Reduce batch size in `config/config.yaml`
- Use CPU instead of GPU: set `device: "cpu"` in config
- Process data in smaller batches

## Next Steps

- Customize aspects in `config/config.yaml` for your specific use case
- Adjust urgency thresholds based on your requirements
- Integrate with your existing data pipeline
- Deploy to cloud (AWS/Azure/GCP) for production use

