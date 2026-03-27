"""
wordcloud_viz.py — Generate per-sentiment word clouds from tweet corpus.

Produces (saved to visualizations/):
  wordcloud_positive.png
  wordcloud_negative.png
  wordcloud_neutral.png
  wordcloud_combined.png  — side-by-side triptych

Usage:
    python wordcloud_viz.py --data data/processed_tweets.csv
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from wordcloud import WordCloud, STOPWORDS as WC_STOP
    _WC_AVAILABLE = True
except ImportError:
    _WC_AVAILABLE = False
    print("⚠  wordcloud not installed — run: pip install wordcloud")
    print("   Generating frequency bar charts as fallback.")

OUT_DIR = Path("visualizations")

# Twitter-specific noise words to exclude from clouds
EXTRA_STOP = {
    "rt", "via", "http", "https", "co", "amp", "gt", "lt",
    "th", "just", "like", "get", "got", "one", "go", "know",
    "time", "day", "year", "week", "today", "new", "now", "make",
    "think", "said", "say", "see", "come", "want", "look", "use",
    "twitter", "tweet", "retweet", "follow", "dm", "im", "dont",
    "cant", "youre", "thats", "weve", "its", "hes", "shes",
}

PALETTE = {
    "positive": "#00ba7c",
    "negative": "#f4212e",
    "neutral":  "#71767b",
}

COLORMAPS = {
    "positive": ["#c8f5e1", "#7de4b5", "#00ba7c", "#007f55", "#004d33"],
    "negative": ["#fdd5d6", "#f99fa1", "#f4212e", "#b51920", "#780f14"],
    "neutral":  ["#e4e4e4", "#b8b8b8", "#71767b", "#4a4d52", "#26282c"],
}


def _color_func(color_list):
    """Return a wordcloud color function cycling through the palette."""
    import random
    def _fn(word, font_size, position, orientation, random_state=None, **kwargs):
        return random.choice(color_list)
    return _fn


def get_text_by_label(df: pd.DataFrame) -> dict:
    """Aggregate processed text per sentiment label."""
    texts = {}
    for label in ["positive", "negative", "neutral"]:
        mask = df["label"] == label
        if mask.sum() == 0:
            continue
        # Use processed_text if available (already cleaned); fall back to clean_text
        col = "processed_text" if "processed_text" in df.columns else "clean_text"
        texts[label] = " ".join(df.loc[mask, col].dropna().astype(str))
    return texts


def build_stopwords() -> set:
    base = set()
    if _WC_AVAILABLE:
        base = set(WC_STOP)
    base |= EXTRA_STOP
    return base


# ── WordCloud path ────────────────────────────────────────────────────────────

def make_wordcloud(text: str, label: str, out_path: str) -> None:
    stop = build_stopwords()
    wc = WordCloud(
        width=800,
        height=500,
        background_color="white",
        stopwords=stop,
        max_words=120,
        prefer_horizontal=0.85,
        min_font_size=10,
        max_font_size=90,
        color_func=_color_func(COLORMAPS[label]),
        collocations=False,  # avoid duplicate bigrams
        random_state=42,
    ).generate(text)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(
        f"{label.capitalize()} Tweets — Word Cloud",
        fontsize=14, fontweight="bold", pad=12,
        color=PALETTE[label],
    )
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {Path(out_path).name}")


def make_triptych(texts: dict) -> None:
    labels = [l for l in ["positive", "neutral", "negative"] if l in texts]
    n = len(labels)
    if n == 0:
        return

    stop = build_stopwords()
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, label in zip(axes, labels):
        wc = WordCloud(
            width=600, height=400,
            background_color="white",
            stopwords=stop,
            max_words=80,
            prefer_horizontal=0.85,
            color_func=_color_func(COLORMAPS[label]),
            collocations=False,
            random_state=42,
        ).generate(texts[label])
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(label.capitalize(), fontsize=13, fontweight="bold",
                     color=PALETTE[label], pad=8)

    fig.suptitle("Sentiment Word Clouds", fontsize=15, fontweight="bold", y=1.01)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    out = str(OUT_DIR / "wordcloud_combined.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved wordcloud_combined.png")


# ── Fallback: frequency bar charts ────────────────────────────────────────────

def make_freq_chart(text: str, label: str, out_path: str, top_n: int = 20) -> None:
    from collections import Counter
    stop = build_stopwords()
    words = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", text.lower()) if w not in stop]
    counts = Counter(words).most_common(top_n)
    if not counts:
        return

    words_out, freqs = zip(*counts)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(list(reversed(words_out)), list(reversed(freqs)),
            color=PALETTE[label], alpha=0.85, edgecolor="white")
    ax.set_title(f"{label.capitalize()} — Top {top_n} Words",
                 fontweight="bold", fontsize=13)
    ax.set_xlabel("Frequency")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#f0f0f0")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {Path(out_path).name} (bar chart fallback)")


# ── Main ──────────────────────────────────────────────────────────────────────

def generate_wordclouds(data_path: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {data_path}...")
    df = pd.read_csv(data_path)
    texts = get_text_by_label(df)

    if not texts:
        print("No labelled text found.")
        return

    print(f"Found labels: {list(texts.keys())}")
    print("Generating word clouds...")

    for label, text in texts.items():
        out_path = str(OUT_DIR / f"wordcloud_{label}.png")
        if _WC_AVAILABLE:
            make_wordcloud(text, label, out_path)
        else:
            make_freq_chart(text, label, out_path)

    if _WC_AVAILABLE and len(texts) > 1:
        make_triptych(texts)

    print(f"\nAll word clouds saved to {OUT_DIR}/")


def main():
    parser = argparse.ArgumentParser(description="Generate sentiment word clouds")
    parser.add_argument("--data", default="data/processed_tweets.csv")
    args = parser.parse_args()
    generate_wordclouds(args.data)


if __name__ == "__main__":
    main()
