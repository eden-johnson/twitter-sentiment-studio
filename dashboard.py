"""
Streamlit dashboard for tweet sentiment prediction and analysis.

Usage:
    python launch_dashboard.py
"""

from __future__ import annotations

import io
import re
import string
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_tweets.csv"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
MODEL_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"

COLORS = {
    "positive": "#18a957",
    "neutral": "#98a2b3",
    "negative": "#d92d20",
}
BADGE_BG = {
    "positive": "#eafaf1",
    "neutral": "#f2f4f7",
    "negative": "#fef3f2",
}
MODEL_LABELS = {"svm": "SVM", "nb": "Naive Bayes"}
EXAMPLE_TWEETS = [
    "I absolutely love this new AI update. It feels faster and more reliable already.",
    "This release is frustrating and keeps crashing whenever I open the app.",
    "New remote work policy announced today. Waiting to see how the team responds.",
]


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 10% 20%, rgba(17, 138, 178, 0.18), transparent 24%),
                radial-gradient(circle at 88% 14%, rgba(24, 169, 87, 0.14), transparent 22%),
                radial-gradient(circle at 55% 100%, rgba(245, 158, 11, 0.12), transparent 28%),
                linear-gradient(180deg, #f5f9fc 0%, #edf3f8 45%, #f7fafc 100%);
        }
        .block-container {
            max-width: 1240px;
            padding-top: 1.2rem;
            padding-bottom: 2.8rem;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: linear-gradient(180deg, rgba(11, 18, 32, 0.96) 0%, rgba(15, 23, 42, 0.94) 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        [data-testid="stSidebar"] * {
            color: #e5eef8;
        }
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] p {
            color: #d7e3f3 !important;
        }
        .hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #07111f 0%, #0b3b52 48%, #0e7490 100%);
            color: white;
            border-radius: 30px;
            padding: 32px 34px;
            box-shadow: 0 28px 80px rgba(15, 23, 42, 0.20);
            margin-bottom: 1rem;
            animation: riseIn 700ms ease-out;
        }
        .hero::before, .hero::after {
            content: "";
            position: absolute;
            border-radius: 999px;
            filter: blur(10px);
            opacity: 0.45;
        }
        .hero::before {
            width: 220px;
            height: 220px;
            top: -60px;
            right: -40px;
            background: radial-gradient(circle, rgba(255,255,255,0.28) 0%, rgba(255,255,255,0.02) 70%);
        }
        .hero::after {
            width: 180px;
            height: 180px;
            bottom: -70px;
            left: 10%;
            background: radial-gradient(circle, rgba(250,204,21,0.26) 0%, rgba(250,204,21,0.02) 72%);
        }
        .hero h1 {
            margin: 0 0 8px 0;
            font-size: 2.65rem;
            font-weight: 900;
            letter-spacing: -0.03em;
            position: relative;
            z-index: 2;
        }
        .hero p {
            margin: 0;
            color: rgba(255, 255, 255, 0.84);
            font-size: 1.02rem;
            max-width: 720px;
            position: relative;
            z-index: 2;
        }
        .hero-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 18px;
            position: relative;
            z-index: 2;
        }
        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 9px 14px;
            border-radius: 999px;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(255,255,255,0.18);
            font-size: 0.86rem;
            color: #f8fbff;
            backdrop-filter: blur(8px);
        }
        .metric-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.96) 0%, rgba(255,255,255,0.84) 100%);
            border: 1px solid rgba(255, 255, 255, 0.7);
            border-radius: 24px;
            padding: 18px 18px 16px 18px;
            box-shadow: 0 18px 44px rgba(15, 23, 42, 0.07);
            transition: transform 180ms ease, box-shadow 180ms ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 24px 56px rgba(15, 23, 42, 0.11);
        }
        .metric-label {
            color: #475467;
            font-size: 0.86rem;
            margin-bottom: 8px;
        }
        .metric-value {
            color: #101828;
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.1;
        }
        .panel {
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.78) 0%, rgba(255,255,255,0.70) 100%);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.65);
            border-radius: 26px;
            padding: 18px 18px 12px 18px;
            box-shadow: 0 18px 48px rgba(15, 23, 42, 0.07);
            animation: riseIn 420ms ease-out;
        }
        .sentiment-pill {
            display: inline-block;
            padding: 9px 15px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
            margin-bottom: 0.75rem;
        }
        .result-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.88) 100%);
            border: 1px solid rgba(255, 255, 255, 0.75);
            border-radius: 22px;
            padding: 18px;
            min-height: 100%;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.7), 0 14px 34px rgba(15, 23, 42, 0.07);
            animation: slideUp 320ms ease-out;
        }
        .result-title {
            color: #0f172a;
            font-size: 0.92rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }
        .signal-text {
            color: #334155;
            line-height: 1.7;
            font-size: 0.98rem;
            margin-top: 8px;
        }
        .signal-chip {
            display: inline-block;
            padding: 4px 10px;
            margin: 4px 6px 0 0;
            border-radius: 999px;
            background: #e0f2fe;
            color: #075985;
            font-size: 0.83rem;
            font-weight: 700;
        }
        .signal-highlight {
            background: linear-gradient(180deg, rgba(255, 229, 100, 0.2) 0%, rgba(255, 229, 100, 0.7) 100%);
            padding: 1px 4px;
            border-radius: 6px;
            font-weight: 700;
            color: #92400e;
        }
        .predict-stage {
            display: grid;
            grid-template-columns: 1.6fr 0.95fr;
            gap: 18px;
            margin-top: 8px;
        }
        .predict-shell {
            background: linear-gradient(180deg, rgba(255,255,255,0.82) 0%, rgba(255,255,255,0.74) 100%);
            border: 1px solid rgba(255,255,255,0.7);
            border-radius: 22px;
            padding: 16px 16px 8px 16px;
            box-shadow: 0 14px 38px rgba(15, 23, 42, 0.06);
        }
        .microcopy {
            font-size: 0.84rem;
            color: #64748b;
            margin-top: 6px;
        }
        .shortcut-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 10px 0 4px 0;
        }
        .guide-card {
            background: linear-gradient(135deg, rgba(12, 74, 110, 0.95) 0%, rgba(8, 47, 73, 0.95) 100%);
            border-radius: 22px;
            padding: 18px;
            color: white;
            box-shadow: 0 18px 40px rgba(8, 47, 73, 0.22);
        }
        .guide-step {
            display: flex;
            gap: 12px;
            margin-top: 12px;
            align-items: flex-start;
        }
        .guide-step-num {
            width: 28px;
            height: 28px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(255,255,255,0.14);
            font-weight: 800;
            flex-shrink: 0;
        }
        .guide-step-text {
            color: rgba(255,255,255,0.86);
            font-size: 0.92rem;
            line-height: 1.5;
        }
        .subtle-banner {
            margin: 12px 0 4px 0;
            padding: 12px 14px;
            border-radius: 16px;
            background: linear-gradient(90deg, rgba(240,249,255,0.9) 0%, rgba(236,253,245,0.9) 100%);
            border: 1px solid rgba(125,211,252,0.5);
            color: #0f172a;
            font-size: 0.92rem;
        }
        .section-note {
            color: #475467;
            font-size: 0.92rem;
            margin-top: -4px;
            margin-bottom: 12px;
        }
        .live-dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #18a957;
            margin-right: 8px;
            box-shadow: 0 0 0 rgba(24, 169, 87, 0.5);
            animation: pulse 1.8s infinite;
            vertical-align: middle;
        }
        .live-label {
            color: #166534;
            font-size: 0.9rem;
            font-weight: 700;
        }
        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(24, 169, 87, 0.45); }
            70% { box-shadow: 0 0 0 10px rgba(24, 169, 87, 0); }
            100% { box-shadow: 0 0 0 0 rgba(24, 169, 87, 0); }
        }
        @keyframes riseIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes slideUp {
            from { opacity: 0; transform: translateY(18px); }
            to { opacity: 1; transform: translateY(0); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_models():
    models = {}
    label_encoder = None
    le_path = MODEL_DIR / "label_encoder.pkl"
    if le_path.exists():
        label_encoder = joblib.load(le_path)
    for key, filename in [("svm", "svm_model.pkl"), ("nb", "nb_model.pkl")]:
        model_path = MODEL_DIR / filename
        if model_path.exists():
            models[key] = joblib.load(model_path)
    return models, label_encoder


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    import json

    with METRICS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _SK_STOP

    STOP_WORDS = set(_SK_STOP)
except Exception:
    STOP_WORDS = set()

STOP_WORDS |= {
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
    "it", "its", "they", "them", "their", "a", "an", "the", "and", "but", "or", "so",
    "rt", "via", "http", "https", "co", "amp",
}
STOP_WORDS -= {"no", "not", "nor", "never"}

try:
    from nltk.stem.snowball import SnowballStemmer

    stem_word = SnowballStemmer("english").stem
except Exception:
    stem_word = lambda token: token

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
TOKEN_RE = re.compile(r"\b[a-zA-Z]{2,}\b")


def preprocess_text(text: str) -> str:
    text = URL_RE.sub(" ", str(text))
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r" \1 ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    tokens = [stem_word(token) for token in TOKEN_RE.findall(text) if token not in STOP_WORDS]
    return " ".join(tokens)


def extract_explanations(cleaned_text: str, sentiment: str, metrics: dict, top_n: int = 3) -> list[str]:
    features = metrics.get("top_features", {}).get(sentiment, [])
    available = set(cleaned_text.split())
    bigrams = {
        f"{tokens[idx]} {tokens[idx + 1]}"
        for tokens in [cleaned_text.split()]
        for idx in range(len(tokens) - 1)
    }
    matched = []
    for item in features:
        feature = item.get("feature", "")
        if feature in available or feature in bigrams:
            matched.append(feature)
        if len(matched) == top_n:
            break
    return matched


def predict_text(text: str, model_key: str, models: dict, label_encoder, metrics: dict) -> dict:
    pipeline = models[model_key]
    cleaned = preprocess_text(text)
    pred_idx = pipeline.predict([cleaned])[0]
    sentiment = label_encoder.inverse_transform([pred_idx])[0] if label_encoder is not None else str(pred_idx)

    result = {
        "sentiment": sentiment,
        "cleaned_text": cleaned,
        "explanations": extract_explanations(cleaned, sentiment, metrics),
    }
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        classes = label_encoder.classes_ if label_encoder is not None else [str(idx) for idx in range(len(probs))]
        result["probabilities"] = {cls: float(prob) for cls, prob in zip(classes, probs)}
        result["confidence"] = max(result["probabilities"].values())
    elif hasattr(clf, "decision_function"):
        scores = pipeline.decision_function([cleaned])[0]
        if hasattr(scores, "__len__"):
            result["confidence"] = float(max(scores))
        else:
            result["confidence"] = float(scores)
    return result


def predict_batch(df: pd.DataFrame, text_column: str, model_key: str, models: dict, label_encoder, metrics: dict) -> pd.DataFrame:
    output = df.copy()
    sentiments = []
    confidences = []
    explanations = []
    for text in output[text_column].astype(str).tolist():
        result = predict_text(text, model_key, models, label_encoder, metrics)
        sentiments.append(result["sentiment"])
        confidences.append(round(float(result.get("confidence", 0.0)), 4))
        explanations.append(", ".join(result.get("explanations", [])))
    output["predicted_sentiment"] = sentiments
    output["confidence"] = confidences
    output["signal_words"] = explanations
    return output


def highlight_signal_words(text: str, explanations: list[str]) -> str:
    stems = {
        stem_word(part.lower())
        for phrase in explanations
        for part in phrase.split()
        if part.strip()
    }

    def repl(match):
        word = match.group(0)
        cleaned = stem_word(word.lower())
        if cleaned in stems:
            return f"<span class='signal-highlight'>{word}</span>"
        return word

    escaped = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\b[A-Za-z']+\b", repl, escaped)


def sentiment_pill(label: str) -> str:
    fg = COLORS.get(label, COLORS["neutral"])
    bg = BADGE_BG.get(label, BADGE_BG["neutral"])
    return (
        f"<span class='sentiment-pill' style='background:{bg};color:{fg};'>"
        f"{label.title()}</span>"
    )


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(total_rows: int, model_count: int) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>Twitter Sentiment Studio</h1>
            <p>
                Explore tweet sentiment through a cleaner, guided interface built for quick predictions,
                batch workflows, and visual storytelling across time, hashtags, and model performance.
            </p>
            <div class="hero-meta">
                <span class="hero-pill">Live prediction workspace</span>
                <span class="hero-pill">{total_rows:,} tweets in the dataset</span>
                <span class="hero-pill">{model_count} trained models ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_examples() -> None:
    st.markdown("**Quick examples**")
    cols = st.columns(len(EXAMPLE_TWEETS))
    for idx, (col, example) in enumerate(zip(cols, EXAMPLE_TWEETS), start=1):
        with col:
            if st.button(f"Example {idx}", key=f"example_{idx}", use_container_width=True):
                st.session_state["tweet_input"] = example


def render_usage_guide() -> None:
    st.markdown(
        """
        <div class="guide-card">
            <div style="font-size:1.05rem;font-weight:800;">Easy flow</div>
            <div class="guide-step">
                <div class="guide-step-num">1</div>
                <div class="guide-step-text">Paste a tweet or tap one of the examples to get started quickly.</div>
            </div>
            <div class="guide-step">
                <div class="guide-step-num">2</div>
                <div class="guide-step-text">Choose one model for focus or compare both for a quick confidence check.</div>
            </div>
            <div class="guide-step">
                <div class="guide-step-num">3</div>
                <div class="guide-step-text">Use Analytics to explore trends, hashtags, timing patterns, and overall mood.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_panel_start(title: str, note: str | None = None) -> None:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader(title)
    if note:
        st.markdown(f"<div class='section-note'>{note}</div>", unsafe_allow_html=True)


def section_panel_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def render_probability_chart(probabilities: dict):
    prob_df = pd.DataFrame(
        [{"sentiment": key, "probability": value} for key, value in probabilities.items()]
    )
    fig = px.bar(
        prob_df,
        x="sentiment",
        y="probability",
        color="sentiment",
        color_discrete_map=COLORS,
        text=prob_df["probability"].map(lambda value: f"{value:.1%}"),
    )
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        yaxis_tickformat=".0%",
        xaxis_title="Sentiment",
        yaxis_title="Probability",
        transition={"duration": 300, "easing": "cubic-in-out"},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_prediction_card(model_key: str, result: dict, original_text: str) -> None:
    st.markdown(f"<div class='result-card'><div class='result-title'>{MODEL_LABELS.get(model_key, model_key.upper())}</div>", unsafe_allow_html=True)
    st.markdown(sentiment_pill(result["sentiment"]), unsafe_allow_html=True)
    confidence = result.get("confidence")
    if confidence is not None:
        st.metric("Confidence", f"{confidence:.1%}" if confidence <= 1 else f"{confidence:.3f}")
    explanations = result.get("explanations", [])
    if explanations:
        st.markdown("**Signal words**")
        st.markdown("".join(f"<span class='signal-chip'>{term}</span>" for term in explanations), unsafe_allow_html=True)
    else:
        st.markdown("**Signal words**")
        st.write("No strong top-feature overlap was found for this input.")
    highlighted = highlight_signal_words(original_text, explanations)
    st.markdown("**Why this prediction?**")
    st.markdown(f"<div class='signal-text'>{highlighted}</div>", unsafe_allow_html=True)
    probabilities = result.get("probabilities")
    if probabilities:
        st.plotly_chart(render_probability_chart(probabilities), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def build_distribution_chart(df: pd.DataFrame):
    counts = (
        df["label"]
        .value_counts()
        .rename_axis("sentiment")
        .reset_index(name="tweets")
        .sort_values("sentiment")
    )
    counts["share"] = counts["tweets"] / counts["tweets"].sum()
    fig = px.bar(
        counts,
        x="sentiment",
        y="tweets",
        color="sentiment",
        color_discrete_map=COLORS,
        text=counts["share"].map(lambda value: f"{value:.1%}"),
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
        showlegend=False,
        xaxis_title="Sentiment",
        yaxis_title="Tweets",
        transition={"duration": 350, "easing": "cubic-in-out"},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_time_chart(df: pd.DataFrame):
    if "date" not in df.columns or df["date"].isna().all():
        return None
    daily = (
        df.groupby([pd.Grouper(key="date", freq="W"), "label"])
        .size()
        .reset_index(name="tweets")
    )
    totals = daily.groupby("date")["tweets"].transform("sum")
    daily["share"] = daily["tweets"] / totals
    fig = px.line(
        daily,
        x="date",
        y="share",
        color="label",
        color_discrete_map=COLORS,
        markers=True,
    )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Week",
        yaxis_title="Share of Tweets",
        yaxis_tickformat=".0%",
        legend_title_text="Sentiment",
        transition={"duration": 350, "easing": "cubic-in-out"},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_hashtag_chart(df: pd.DataFrame, top_n: int):
    if "hashtags" not in df.columns:
        return None
    hashtags = df[["hashtags", "label"]].dropna(subset=["hashtags"]).copy()
    hashtags = hashtags[hashtags["hashtags"].astype(str).str.strip().astype(bool)]
    if hashtags.empty:
        return None
    hashtags = hashtags.assign(tag=hashtags["hashtags"].str.split("|")).explode("tag")
    hashtags["tag"] = hashtags["tag"].astype(str).str.strip().str.lower()
    hashtags = hashtags[hashtags["tag"].astype(bool)]
    grouped = (
        hashtags.groupby(["tag", "label"])
        .size()
        .reset_index(name="tweets")
    )
    top_tags = grouped.groupby("tag")["tweets"].sum().nlargest(top_n).index
    grouped = grouped[grouped["tag"].isin(top_tags)]
    grouped["tag"] = pd.Categorical(grouped["tag"], categories=list(top_tags[::-1]), ordered=True)
    fig = px.bar(
        grouped.sort_values("tag"),
        x="tweets",
        y="tag",
        color="label",
        orientation="h",
        barmode="stack",
        color_discrete_map=COLORS,
    )
    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Tweets",
        yaxis_title="Hashtag",
        legend_title_text="Sentiment",
        transition={"duration": 350, "easing": "cubic-in-out"},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_heatmap(df: pd.DataFrame):
    if "created_at" not in df.columns or df["created_at"].isna().all():
        return None
    heat = df.dropna(subset=["created_at"]).copy()
    heat["weekday"] = heat["created_at"].dt.day_name()
    heat["hour"] = heat["created_at"].dt.hour
    pivot = heat.pivot_table(index="weekday", columns="hour", values="id", aggfunc="count", fill_value=0)
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = pivot.reindex([day for day in weekday_order if day in pivot.index])
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(col) for col in pivot.columns],
            y=list(pivot.index),
            colorscale=[
                [0.0, "#e0f2fe"],
                [0.5, "#38bdf8"],
                [1.0, "#0f172a"],
            ],
            hovertemplate="Day=%{y}<br>Hour=%{x}<br>Tweets=%{z}<extra></extra>",
        )
    )
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Hour of Day",
        yaxis_title="Day of Week",
        transition={"duration": 350, "easing": "cubic-in-out"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_model_comparison(metrics: dict):
    rows = []
    for key in ("naive_bayes", "svm"):
        if key not in metrics:
            continue
        item = metrics[key]
        rows.extend(
            [
                {"model": item["name"], "metric": "Accuracy", "value": item.get("accuracy", 0)},
                {"model": item["name"], "metric": "F1 Macro", "value": item.get("f1_macro", 0)},
                {"model": item["name"], "metric": "CV Accuracy", "value": item.get("cv_accuracy", 0)},
            ]
        )
    comparison = pd.DataFrame(rows)
    fig = px.bar(
        comparison,
        x="metric",
        y="value",
        color="model",
        barmode="group",
        text=comparison["value"].map(lambda value: f"{value:.1%}"),
        color_discrete_sequence=["#1d4ed8", "#0f766e"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis_title="Score",
        yaxis_tickformat=".0%",
        xaxis_title="Metric",
        legend_title_text="Model",
        transition={"duration": 350, "easing": "cubic-in-out"},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def show_wordclouds() -> None:
    image_map = [
        ("Positive language", VIS_DIR / "wordcloud_positive.png"),
        ("Negative language", VIS_DIR / "wordcloud_negative.png"),
        ("All tweets", VIS_DIR / "wordcloud_combined.png"),
    ]
    cols = st.columns(3)
    for col, (title, path) in zip(cols, image_map):
        with col:
            st.caption(title)
            if path.exists():
                st.image(Image.open(path), use_container_width=True)
            else:
                st.info("Word cloud not generated yet.")


def filtered_dataset(df: pd.DataFrame):
    work = df.copy()
    min_date = work["date"].min().date() if "date" in work.columns and work["date"].notna().any() else None
    max_date = work["date"].max().date() if "date" in work.columns and work["date"].notna().any() else None

    with st.sidebar:
        st.markdown("## Control Center")
        st.caption("Refine the entire workspace with filters that update the dashboard instantly.")
        sentiments = st.multiselect(
            "Sentiment filter",
            options=["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
        )
        if min_date and max_date:
            date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        else:
            date_range = None
        keyword = st.text_input("Keyword search", placeholder="Filter tweets by text or processed text")
        hashtag_options = []
        if "hashtags" in work.columns:
            hashtag_options = sorted(
                {
                    tag.strip().lower()
                    for value in work["hashtags"].dropna().astype(str)
                    for tag in value.split("|")
                    if tag.strip()
                }
            )
        selected_tag = st.selectbox("Hashtag focus", options=["All hashtags"] + hashtag_options)
        top_n = st.slider("Top hashtags to show", min_value=5, max_value=20, value=12)
        st.markdown("---")
        st.caption("Tip: clear the keyword search first if the dashboard starts feeling too narrow.")

    if sentiments:
        work = work[work["label"].isin(sentiments)]
    if date_range and len(date_range) == 2 and "date" in work.columns:
        start, end = date_range
        work = work[(work["date"].dt.date >= start) & (work["date"].dt.date <= end)]
    if keyword:
        keyword_pattern = re.escape(keyword.strip())
        text_mask = False
        if "text" in work.columns:
            text_mask = work["text"].fillna("").str.contains(keyword_pattern, case=False, regex=True)
        processed_mask = False
        if "processed_text" in work.columns:
            processed_mask = work["processed_text"].fillna("").str.contains(keyword_pattern, case=False, regex=True)
        work = work[text_mask | processed_mask]
    if selected_tag != "All hashtags" and "hashtags" in work.columns:
        work = work[
            work["hashtags"].fillna("").str.lower().str.contains(rf"(^|\|){re.escape(selected_tag)}(\||$)")
        ]
    return work, top_n, selected_tag, keyword


def show_prediction_section(models: dict, label_encoder, metrics: dict) -> None:
    section_panel_start(
        "Prediction Workspace",
        "A guided, low-friction prediction area with examples, side-by-side comparison, and highlighted signal words.",
    )
    left, right = st.columns([1.75, 0.95])
    with left:
        render_examples()
        st.markdown("<div class='microcopy'>Choose an example or paste your own text below.</div>", unsafe_allow_html=True)
        tweet = st.text_area(
            "Enter tweet text",
            placeholder="Example: I absolutely love this launch. The product feels faster and more reliable already.",
            height=120,
            key="tweet_input",
        )
    with right:
        render_usage_guide()
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        model_key = st.selectbox(
            "Model",
            options=["svm", "nb", "both"],
            format_func=lambda value: "Compare both" if value == "both" else MODEL_LABELS.get(value, value.upper()),
        )
        analyze = st.button("Analyze Tweet", use_container_width=True, type="primary")

    if analyze:
        if not tweet.strip():
            st.warning("Enter a tweet before analyzing.")
        else:
            with st.spinner("Scoring sentiment and extracting signals..."):
                result_map = (
                    {key: predict_text(tweet, key, models, label_encoder, metrics) for key in ("svm", "nb")}
                    if model_key == "both"
                    else {model_key: predict_text(tweet, model_key, models, label_encoder, metrics)}
                )

            st.markdown(
                "<div class='subtle-banner'>Prediction complete. Review the highlighted language and confidence bars below to understand the model decision.</div>",
                unsafe_allow_html=True,
            )
            if len(result_map) == 2:
                left, right = st.columns(2)
                with left:
                    render_prediction_card("svm", result_map["svm"], tweet)
                with right:
                    render_prediction_card("nb", result_map["nb"], tweet)
                svm_label = result_map["svm"]["sentiment"]
                nb_label = result_map["nb"]["sentiment"]
                if svm_label == nb_label:
                    st.success(f"Both models agree on **{svm_label.title()}**.")
                else:
                    st.warning(f"SVM predicts **{svm_label.title()}** while Naive Bayes predicts **{nb_label.title()}**.")
            else:
                only_key = next(iter(result_map))
                render_prediction_card(only_key, result_map[only_key], tweet)
    section_panel_end()


def show_batch_section(models: dict, label_encoder, metrics: dict) -> None:
    section_panel_start(
        "Batch Analysis",
        "Upload a CSV, score many tweets at once, preview the output, and export a ready-to-share results file.",
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        st.dataframe(batch_df.head(10), use_container_width=True)
        text_col = st.selectbox("Text column", options=batch_df.columns.tolist())
        batch_model = st.selectbox("Batch model", options=["svm", "nb"], index=0, format_func=lambda value: "SVM" if value == "svm" else "Naive Bayes")
        if st.button("Analyze Batch", use_container_width=True):
            with st.spinner("Running batch predictions..."):
                results = predict_batch(batch_df, text_col, batch_model, models, label_encoder, metrics)
            st.success(f"Processed {len(results):,} rows.")
            st.dataframe(results.head(20), use_container_width=True)
            csv_bytes = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Results CSV",
                data=csv_bytes,
                file_name=f"tweet_predictions_{batch_model}.csv",
                mime="text/csv",
                use_container_width=True,
            )
    section_panel_end()


def main() -> None:
    st.set_page_config(page_title="Twitter Sentiment Analyzer", page_icon="TW", layout="wide")
    inject_css()

    models, label_encoder = load_models()
    metrics = load_metrics()
    df = load_dataset()

    render_hero(len(df), len(models))

    filtered_df, top_n, selected_tag, keyword = filtered_dataset(df)

    total_tweets = len(filtered_df)
    positive_share = (filtered_df["label"].eq("positive").mean() if total_tweets else 0.0)
    negative_share = (filtered_df["label"].eq("negative").mean() if total_tweets else 0.0)
    top_hashtag = "N/A"
    if "hashtags" in filtered_df.columns:
        tags = [
            tag.strip().lower()
            for value in filtered_df["hashtags"].dropna().astype(str)
            for tag in value.split("|")
            if tag.strip()
        ]
        if tags:
            top_hashtag = pd.Series(tags).value_counts().index[0]

    stat_cols = st.columns(4)
    with stat_cols[0]:
        metric_card("Tweets in view", f"{total_tweets:,}")
        st.markdown("<span class='live-dot'></span><span class='live-label'>Live filtered view</span>", unsafe_allow_html=True)
    with stat_cols[1]:
        metric_card("Positive share", f"{positive_share:.1%}")
    with stat_cols[2]:
        metric_card("Negative share", f"{negative_share:.1%}")
    with stat_cols[3]:
        metric_card("Top hashtag", f"#{top_hashtag}" if top_hashtag != "N/A" else top_hashtag)

    if not models:
        st.error("No trained models were found in the models directory. Run training first.")
        return

    tab_predict, tab_analytics, tab_models = st.tabs(["Predict", "Analytics", "Model Performance"])

    with tab_predict:
        show_prediction_section(models, label_encoder, metrics)
        show_batch_section(models, label_encoder, metrics)

    with tab_analytics:
        feature_left, feature_right = st.columns([1.3, 1.0])
        with feature_left:
            section_panel_start("Sentiment Over Time", "Use the featured trend chart to spot momentum shifts across the filtered timeline.")
            time_fig = build_time_chart(filtered_df)
            if time_fig is not None and total_tweets:
                st.plotly_chart(time_fig, use_container_width=True)
            else:
                st.info("Time-based data is not available for the active filters. Try broadening the date range or removing the current keyword filter.")
            section_panel_end()

        with feature_right:
            section_panel_start("Sentiment Distribution", "A compact overview of the current mood mix in your active view.")
            if total_tweets:
                st.plotly_chart(build_distribution_chart(filtered_df), use_container_width=True)
            else:
                st.info("No data matches the current filters. Try expanding the date range, clearing the keyword search, or resetting the hashtag focus.")
            section_panel_end()

        lower_left, lower_right = st.columns(2)
        with lower_left:
            section_panel_start(
                "Hashtag Storyline",
                f"Track how key hashtags skew by sentiment. Current focus: {selected_tag if selected_tag != 'All hashtags' else 'all hashtags'}"
                + (f" and keyword '{keyword}'." if keyword else "."),
            )
            hashtag_fig = build_hashtag_chart(filtered_df, top_n=top_n)
            if hashtag_fig is not None and total_tweets:
                st.plotly_chart(hashtag_fig, use_container_width=True)
            else:
                st.info("Hashtag data is not available for the active filters. Try selecting all hashtags or removing the keyword filter.")
            st.caption(f"Top hashtag count limit: {top_n}")
            section_panel_end()

        bottom_left, bottom_right = st.columns(2)
        with bottom_left:
            section_panel_start("Language Snapshot", "A visual shortcut for the most common words shaping the conversation.")
            show_wordclouds()
            section_panel_end()

        with bottom_right:
            section_panel_start("Engagement Rhythm", "See when tweets cluster most heavily by weekday and hour.")
            heatmap_fig = build_heatmap(filtered_df)
            if heatmap_fig is not None and total_tweets:
                st.plotly_chart(heatmap_fig, use_container_width=True)
            else:
                st.info("Created-at timestamps are not available for the active filters. Try a wider date range to restore the timeline view.")
            section_panel_end()

    with tab_models:
        model_left, model_right = st.columns(2)
        with model_left:
            section_panel_start("Model Comparison", "Compare the saved Naive Bayes and SVM evaluation scores.")
            st.plotly_chart(build_model_comparison(metrics), use_container_width=True)
            section_panel_end()
        with model_right:
            section_panel_start("Filter Summary", "Use this pane to understand the current dashboard context before reviewing model scores.")
            st.write(f"Tweets in scope: {total_tweets:,}")
            st.write(f"Sentiment filter: {', '.join(sorted(filtered_df['label'].unique())) if total_tweets else 'none'}")
            st.write(f"Hashtag focus: {selected_tag}")
            st.write(f"Keyword search: {keyword if keyword else 'none'}")
            st.write("This tab keeps the evaluation view separate from exploratory analytics to reduce cognitive overload.")
            section_panel_end()


if __name__ == "__main__":
    main()
