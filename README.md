# Scam SMS Shield

A full-stack NLP web application that detects fraudulent SMS and WhatsApp messages, displays a scam probability score, highlights suspicious red-flag terms, and logs checks and user-reported corrections to Supabase with a live analytics dashboard.

## Project Structure

- `scam_sms_detector.py` — NLP preprocessing, TF-IDF + Logistic Regression pipeline, training (`train_model`), risk-signal guard (`has_risk_signal`), and explanation (`explain`).
- `db.py` — Supabase client (`create_client`) and helpers (`save_check`, `save_report`, `get_stats`). Keys are kept strictly on the backend.
- `app.py` — Flask backend serving `/` (Checker), `/dashboard` (Analytics), and REST endpoints (`/api/check`, `/api/report`, `/api/dashboard`, `/api/stats`).
- `templates/index.html` — Mobile-friendly SMS Checker UI (Tailwind CSS CDN + vanilla JS).
- `templates/dashboard.html` — Real-time Dashboard UI with Chart.js visualizations and recent checks table (auto-refreshes every 30s).
- `requirements.txt`, `Procfile`, `render.yaml` — Deployment configuration for Render / Gunicorn.

## Supabase Setup

1. Create a Supabase project and ensure the `checks` table, `reports` table, and `daily_stats` view exist.
2. Create a `.env` file in the project root (never commit `.env`):

```env
SUPABASE_URL=https://your-project-ref.supabase.co
SUPABASE_KEY=your-supabase-key
```

> Note: `SUPABASE_URL` and `SUPABASE_KEY` are loaded on the backend via `python-dotenv` and are never exposed to the frontend. If Supabase is temporarily unreachable, the error is logged and `/api/check` still returns the ML prediction.

## Run Locally

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the Flask app (automatically trains and saves `scam_detector.joblib` on first run if not present):

```bash
python app.py
```

3. Open `http://127.0.0.1:5000` for the Checker or `http://127.0.0.1:5000/dashboard` for the Dashboard.

To run with Gunicorn (Linux/macOS):

```bash
gunicorn app:app
```

## API Endpoints

- `POST /api/check` — Body: `{"message": "..."}` -> Returns `{"verdict": "SCAM"|"SUSPICIOUS"|"SAFE", "probability": 0.0-1.0, "red_flags": [...]}` and saves to Supabase.
- `POST /api/report` — Body: `{"message": "...", "predicted": "SCAM"|"SUSPICIOUS"|"SAFE", "correct_label": "SCAM"|"SAFE"}` -> Saves user feedback to Supabase.
- `GET /api/dashboard` — Returns `{"total_checks", "scams", "suspicious", "safe", "reports_count", "daily", "top_red_flags", "recent"}`.

## Deploy to Render

### Option 1: Blueprint (`render.yaml`)
1. Push this repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), click **New +** -> **Blueprint**.
3. Connect your GitHub repository; Render detects `render.yaml`.
4. Add environment variables `SUPABASE_URL` and `SUPABASE_KEY` in Render's Environment settings.

### Option 2: Manual Web Service
1. Push this repository to GitHub.
2. In Render, click **New +** -> **Web Service** and select your repository.
3. Set:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
4. Add `SUPABASE_URL` and `SUPABASE_KEY` under **Environment**. Render automatically provides `PORT`, which `app.py` binds to.
