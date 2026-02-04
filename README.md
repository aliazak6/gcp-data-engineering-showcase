# GameCo Data Engineering Case Study

Production-ready data engineering solution for GameCo' Puzzle Game analytics platform.

## What This Does

1. **Data Ingestion** - Daily pipeline from GCS to BigQuery
2. **Level Analytics** - SQL-based try rate calculations
3. **ML Predictions** - Level move count model (68.1% R², 47% improvement over baseline)
4. **Event-Driven API** - Real-time predictions via Google Sheets integration

## Tech Stack

GCP (BigQuery, Cloud Functions, Cloud Run, Pub/Sub) • Python 3.11 • FastAPI • scikit-learn • Docker

## Documentation

See **`report/technical_report.pdf`** for complete technical details:
- System architecture and design decisions
- Data models and SQL logic
- ML model evaluation and hyperparameter tuning
- Deployment procedures and IAM configuration
- Security, testing, and cost optimization
