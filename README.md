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

## Prepare For GitHub

From `C:\twitter_sentiment`:

```bash
git init
git branch -M main
git add .
git commit -m "Initial commit"
```

Then create an empty GitHub repository and connect it:

```bash
git remote add origin https://github.com/YOUR_USERNAME/twitter-sentiment-studio.git
git push -u origin main
```

Important:
- Do not create a second README on GitHub when creating the repo.
- Keep `models/`, `data/`, and `visualizations/` in the repository if you want the deployed app to work immediately.
- Local-only folders such as `.deps/` and `.venv/` are already ignored by `.gitignore`.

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

This repo already includes `render.yaml`, `.streamlit/config.toml`, and `runtime.txt`.

1. Push this project to GitHub.
2. Sign in to Render.
3. Click `New +`.
4. Choose `Web Service`.
5. Connect your GitHub account if needed.
6. Select the `twitter-sentiment-studio` repository.
7. Render should detect the service from `render.yaml`.
8. Confirm these values:
   - Build command: `pip install -r requirements.txt`
   - Start command: `python launch_dashboard.py`
9. Click `Create Web Service`.
10. Wait for the build and deploy to finish.
11. Open the Render URL generated for your app.

Notes:
- `launch_dashboard.py` reads the platform `PORT` automatically.
- `runtime.txt` pins Python `3.11.9` for more predictable cloud builds.
- If the deploy fails, check the Render logs first for missing model files or install errors.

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
