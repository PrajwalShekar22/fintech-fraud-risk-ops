# Deployment Guide

## Live Dashboard

**URL:** https://fintech-fraud-risk-ops.onrender.com

> Hosted on Render Free tier. The first request after a period of inactivity may take 30–60 seconds due to cold start. This is expected behavior for free-tier hosting.

## Target Platform

[Render](https://render.com) — Web Service (free tier).

The dashboard is a lightweight Dash/Plotly application that reads exclusively from committed CSV files. It requires no database connections, no BigQuery credentials, no raw data files, and no trained model artifacts at runtime.

---

## Runtime Assets

The app loads 12 CSV files from `reports/dashboard_assets/` at startup:

| File | Contents |
|------|---------|
| `executive_kpis.csv` | Top-line KPIs at operating threshold |
| `model_operating_point.csv` | Operating point comparison |
| `risk_score_distribution.csv` | Score histogram |
| `threshold_tradeoff_curve.csv` | 103-point threshold grid |
| `review_queue_summary.csv` | Queue volume metrics |
| `fraud_capture_summary.csv` | Fraud caught/missed |
| `transaction_type_risk_summary.csv` | Type-level risk breakdown |
| `feature_importance_top.csv` | Top-15 feature importances |
| `threshold_segment_summary.csv` | Score band segments |
| `investigation_queue_sample.csv` | 500-row analyst case sample |
| `model_caveats.csv` | Model caveat text |
| `dashboard_data_dictionary.csv` | Data dictionary |

All 12 files are committed to the repository. No pipeline rerun is needed to serve the dashboard.

---

## NOT Required at Runtime

- Raw PaySim CSV or ZIP data
- Interim or processed parquet files
- Trained model artifacts (`.joblib`, `.pkl`)
- MLflow run artifacts
- Google Cloud / BigQuery credentials
- `.env` file or any secrets

---

## Render Deployment Settings

| Setting | Value |
|---------|-------|
| Service type | Web Service |
| Runtime | Python 3 |
| Build command | `pip install -r requirements-deploy.txt` |
| Start command | `gunicorn app:server` |
| Auto-deploy | Yes (on push to main) |
| Plan | Free |

### Environment Variables

No environment variables are required. Render provides the `PORT` environment variable automatically; the app reads it via `os.environ.get("PORT", 8050)`.

Do not add any secrets, API keys, or credential paths as environment variables.

---

## Deployment Steps (Manual)

1. Ensure the GitHub repository is connected to Render.
2. Create a new Web Service pointing to the `main` branch.
3. Set Build command: `pip install -r requirements-deploy.txt`
4. Set Start command: `gunicorn app:server`
5. Leave all environment variable fields empty.
6. Deploy.

Render will clone the repo, install dependencies, and start gunicorn. The first request may be slow on the free tier (cold start after inactivity).

---

## Local Production Smoke Test

To verify gunicorn works locally before deploying:

```bash
conda activate fintech-fraud-risk-ops
pip install gunicorn
gunicorn app:server --bind 127.0.0.1:8051 --timeout 120
```

In a second terminal:

```bash
curl -I http://127.0.0.1:8051
```

Expected: `HTTP/1.1 200 OK`

---

## Known Limitations

- **Cold start:** Free tier Render services spin down after 15 minutes of inactivity. The first request after inactivity will take 15–30 seconds to respond.
- **Static data:** The dashboard displays data from the last pipeline run. It does not update automatically when new data is available.
- **Memory:** The free tier provides 512 MB RAM. Loading all 12 CSV files at startup is well within this limit.
- **Synthetic data:** All displayed metrics and figures are from the synthetic PaySim dataset. They do not represent real financial outcomes.

---

## Repository Visibility

Keep the repository **private** until deployment and final checks are complete. When ready to make public, verify one final time that no credentials, raw data, or model artifacts are tracked.
