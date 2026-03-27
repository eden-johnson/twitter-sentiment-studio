# Twitter Sentiment Studio

Twitter Sentiment Studio is a sentiment analysis project that classifies tweets into `positive`, `neutral`, and `negative` classes using traditional machine learning. It includes a polished Streamlit dashboard for interactive exploration, a Flask fallback app, batch prediction support, and a full training pipeline from raw tweet collection to saved models and visual analytics.

## What This Project Does

- Collects tweet data from either:
  - synthetic data generation for offline demos
  - the Twitter API for real data collection
- Cleans and normalizes tweet text for NLP
- Builds TF-IDF features from processed tweets
- Trains and evaluates:
  - Multinomial Naive Bayes
  - Linear SVM via `SGDClassifier`
- Saves trained models and label encoders for reuse
- Generates visualizations for trends, hashtags, model comparison, and word clouds
- Serves an interactive dashboard for:
  - single tweet prediction
  - side-by-side model comparison
  - batch CSV upload and export
  - analytics on historical tweet sentiment

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- NLTK
- Streamlit
- Flask
- Plotly
- Matplotlib, Seaborn, WordCloud

## Project Structure

- `dashboard.py` - main Streamlit dashboard
- `launch_dashboard.py` - launcher for the Streamlit app
- `app.py` - Flask fallback app
- `pipeline.py` - full end-to-end pipeline runner
- `collect.py` - data collection and synthetic data generation
- `preprocess.py` - text cleaning, tokenization, normalization, and auto-labeling
- `train.py` - model training, cross-validation, evaluation, and artifact export
- `predict.py` - CLI prediction utilities
- `visualize.py` - chart generation for analytics
- `wordcloud_viz.py` - word cloud generation
- `models/` - trained model files and metrics
- `data/` - raw and processed datasets
- `visualizations/` - generated chart images

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit dashboard:

```bash
python launch_dashboard.py
```

Open:
- `http://localhost:8501`

Run the Flask fallback app:

```bash
python app.py
```

Open:
- `http://localhost:5000`

## ML Pipeline

The machine learning workflow is organized as a clear sequence:

### 1. Data Collection

Implemented in `collect.py` and orchestrated by `pipeline.py`.

Two input modes are supported:
- synthetic tweets for offline development and demos
- real tweets from the Twitter API when credentials are available

The pipeline stores the collected output in:
- `data/raw_tweets.csv`

### 2. Text Preprocessing

Implemented in `preprocess.py`.

This stage converts raw tweet text into a model-ready representation.

Main preprocessing steps:
- remove URLs
- remove mentions
- strip hashtag symbols while keeping hashtag words
- remove punctuation and noise
- lowercase all text
- tokenize using regex
- remove stopwords
- apply Snowball stemming

Outputs created during preprocessing:
- `clean_text` - cleaned raw text
- `tokens` - tokenized and normalized terms
- `processed_text` - final text used for vectorization

If labels are missing, the script also applies a simple keyword-based auto-labeling strategy:
- positive keyword matches -> `positive`
- negative keyword matches -> `negative`
- otherwise -> `neutral`

The result is saved to:
- `data/processed_tweets.csv`

### 3. Feature Engineering

Implemented in `train.py` with `TfidfVectorizer`.

The project uses TF-IDF features with:
- up to `30,000` features
- unigram and bigram support via `ngram_range=(1, 2)`
- `min_df=3` to ignore very rare terms
- `max_df=0.85` to ignore overly common terms
- `sublinear_tf=True` for log-scaled term frequency

This converts normalized text into sparse numerical vectors suitable for classical ML models.

### 4. Label Encoding

Also handled in `train.py`.

The string labels:
- `positive`
- `neutral`
- `negative`

are transformed into numeric form using `LabelEncoder`, so the classifiers can train on them consistently.

### 5. Train/Test Split

The processed dataset is split into training and testing sets using:
- stratified sampling
- a default `test_size=0.2`
- fixed `random_state=42`

Stratification ensures class balance is preserved between train and test sets.

### 6. Model Training

Two classical ML models are trained:

#### Naive Bayes

- model: `MultinomialNB`
- good baseline for sparse text features
- fast to train and easy to inspect

#### Linear SVM

- model: `SGDClassifier(loss="hinge")`
- acts like a linear support vector machine
- better suited for high-dimensional text classification
- uses `class_weight="balanced"` to reduce class imbalance issues

Each model is wrapped in a scikit-learn `Pipeline`:
- `TF-IDF vectorizer`
- classifier

### 7. Cross-Validation

Before final evaluation, the project runs stratified K-fold cross-validation on the training set.

Default:
- `5` folds

This helps estimate how stable the model is across different train/validation splits.

### 8. Evaluation

After training, both models are evaluated on the held-out test set.

Metrics collected:
- accuracy
- macro F1 score
- per-class F1 scores
- confusion matrix
- cross-validation accuracy

These results are stored in:
- `models/metrics.json`

### 9. Model Inspection

For Naive Bayes, the project also extracts top TF-IDF features per class. This is useful for lightweight explainability and helps show which words are strongly associated with each sentiment.

### 10. Artifact Export

Trained assets are saved in `models/`:

- `models/nb_model.pkl`
- `models/svm_model.pkl`
- `models/label_encoder.pkl`
- `models/metrics.json`

These are later loaded by the dashboard and prediction scripts.

### 11. Visualization Layer

Implemented in `visualize.py` and `wordcloud_viz.py`.

The project generates:
- sentiment distribution visuals
- sentiment trend over time
- hashtag sentiment charts
- confusion matrices
- model comparison charts
- word clouds

These outputs are stored in:
- `visualizations/`

## End-to-End Pipeline Command

To run the full workflow:

```bash
python pipeline.py --count 50000
```

This runs:
1. collection
2. preprocessing
3. training and evaluation
4. visualization generation

For real Twitter data:

```bash
python pipeline.py --real --count 50000
```

## Prediction Modes

### Dashboard

The Streamlit dashboard supports:
- single tweet prediction
- compare-both model mode
- confidence display
- highlighted signal words
- batch CSV prediction
- analytics tabs for trends and charts

### CLI

You can also run predictions from the terminal:

```bash
python predict.py --interactive
python predict.py --text "This update is amazing!"
```

## Environment Variables

Only needed for real Twitter collection:

```env
TWITTER_BEARER_TOKEN=...
TWITTER_API_KEY=...
TWITTER_API_SECRET=...
TWITTER_ACCESS_TOKEN=...
TWITTER_ACCESS_SECRET=...
```

## Notes

- The project uses classical NLP + ML rather than transformer models, which keeps it fast and lightweight.
- Synthetic data mode makes the project easy to run without API access.
- Saved model artifacts allow the dashboard to work without retraining on each startup.
