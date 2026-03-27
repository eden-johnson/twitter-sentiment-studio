# Twitter Sentiment Studio

Interactive tweet sentiment analysis with:
- Streamlit dashboard
- SVM and Naive Bayes models
- trend, hashtag, heatmap, and word cloud analytics
- batch CSV prediction

## Local Run

From `C:\twitter_sentiment`:

```bash
pip install -r requirements.txt
python launch_dashboard.py
```

Open:
- `http://localhost:8501`

Fallback Flask app:

```bash
python app.py
```

Open:
- `http://localhost:5000`

## Project Files

- `dashboard.py` - main Streamlit UI
- `launch_dashboard.py` - launcher for local and hosted deployments
- `render.yaml` - Render deployment config
- `.streamlit/config.toml` - Streamlit config and theme
- `models/` - trained model artifacts
- `data/` - processed dataset
- `visualizations/` - generated static visuals

## Deploy

### Option 1: Streamlit Community Cloud

Best if you want the fastest deployment for the dashboard.

1. Push this project to GitHub.
2. Go to Streamlit Community Cloud.
3. Create a new app from your repo.
4. Set the main file to `dashboard.py`.
5. Deploy.

Notes:
- `requirements.txt` will be installed automatically.
- Keep `models/`, `data/`, and `visualizations/` in the repo if you want the app to work immediately after deploy.

### Option 2: Render

Best if you want a more general hosted web service.

This repo already includes `render.yaml`.

1. Push this project to GitHub.
2. In Render, create a new Web Service from the repo.
3. Render should auto-detect:
   - Build command: `pip install -r requirements.txt`
   - Start command: `python launch_dashboard.py`
4. Deploy.

Notes:
- `launch_dashboard.py` reads the platform `PORT` automatically.
- `runtime.txt` pins Python `3.11.9` for more predictable cloud builds.

## Rebuild Models

If you ever need to regenerate the dataset and models:

```bash
python pipeline.py --count 50000
```

For real Twitter data, add your API credentials first.

## Environment Variables

Only needed for real Twitter collection:

```env
TWITTER_BEARER_TOKEN=...
TWITTER_API_KEY=...
TWITTER_API_SECRET=...
TWITTER_ACCESS_TOKEN=...
TWITTER_ACCESS_SECRET=...
```
