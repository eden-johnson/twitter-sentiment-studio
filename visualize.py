"""
visualize.py — Sentiment trend, hashtag analysis, and model evaluation charts.

Produces (saved to visualizations/):
  1. sentiment_trend.png      — Weekly sentiment proportions over time
  2. hashtag_sentiment.png    — Top hashtags coloured by dominant sentiment
  3. confusion_matrices.png   — NB vs SVM confusion matrices side-by-side
  4. tfidf_features.png       — Top TF-IDF features per class (NB)
  5. classifier_comparison.png — Accuracy / F1 bar chart

Usage:
    python visualize.py --data data/processed_tweets.csv --metrics models/metrics.json
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── Shared style ──────────────────────────────────────────────────────────────

PALETTE = {
    "positive": "#00ba7c",
    "neutral":  "#71767b",
    "negative": "#f4212e",
}

ACCENT = "#1d9bf0"   # Twitter blue

def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "axes.edgecolor":    "#e1e8ed",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.color":        "#f0f0f0",
        "grid.linewidth":    0.8,
        "font.family":       "DejaVu Sans",
        "text.color":        "#14171a",
        "axes.labelcolor":   "#657786",
        "xtick.color":       "#657786",
        "ytick.color":       "#657786",
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "axes.labelsize":    10,
        "axes.titlesize":    12,
        "axes.titleweight":  "bold",
        "axes.titlepad":     12,
        "legend.frameon":    False,
        "legend.fontsize":   9,
    })


OUT_DIR = Path("visualizations")


# ── 1. Sentiment trend over time ──────────────────────────────────────────────

def plot_sentiment_trend(df: pd.DataFrame) -> None:
    if "week" not in df.columns or df["week"].isna().all():
        print("  No 'week' column — skipping trend chart.")
        return

    weekly = (
        df.groupby(["week", "label"])
          .size()
          .unstack(fill_value=0)
    )
    weekly_pct = weekly.div(weekly.sum(axis=1), axis=0) * 100
    weekly_pct = weekly_pct.tail(16)   # last 16 weeks

    fig, ax = plt.subplots(figsize=(12, 5))

    for label in ["positive", "neutral", "negative"]:
        if label not in weekly_pct.columns:
            continue
        ax.plot(
            weekly_pct.index,
            weekly_pct[label],
            color=PALETTE[label],
            linewidth=2.5,
            label=label.capitalize(),
            marker="o",
            markersize=4,
        )
        ax.fill_between(
            weekly_pct.index,
            weekly_pct[label],
            alpha=0.08,
            color=PALETTE[label],
        )

    ax.set_title("Sentiment Trend Over Time")
    ax.set_xlabel("Week")
    ax.set_ylabel("Share of tweets (%)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylim(0, 80)
    ax.legend(loc="upper right")

    # Rotate x-axis labels for readability
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "sentiment_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved sentiment_trend.png")


# ── 2. Hashtag sentiment ───────────────────────────────────────────────────────

def plot_hashtag_sentiment(df: pd.DataFrame, top_n: int = 15) -> None:
    if "hashtags" not in df.columns:
        print("  No 'hashtags' column — skipping hashtag chart.")
        return

    # Explode hashtag column (pipe-separated) into individual rows
    ht_df = df[["hashtags", "label"]].copy()
    ht_df = ht_df.dropna(subset=["hashtags"])
    ht_df = ht_df[ht_df["hashtags"].str.strip().astype(bool)]
    ht_df = ht_df.assign(
        hashtag=ht_df["hashtags"].str.split("|")
    ).explode("hashtag")
    ht_df["hashtag"] = ht_df["hashtag"].str.strip().str.lower()
    ht_df = ht_df[ht_df["hashtag"].astype(bool)]

    if ht_df.empty:
        print("  No hashtag data found — skipping hashtag chart.")
        return

    # Total counts + dominant sentiment per hashtag
    counts = ht_df["hashtag"].value_counts().head(top_n)
    top_tags = counts.index.tolist()

    ht_filtered = ht_df[ht_df["hashtag"].isin(top_tags)]
    dom_sentiment = (
        ht_filtered.groupby("hashtag")["label"]
                   .agg(lambda x: x.value_counts().idxmax())
    )

    # Build sorted dataframe
    chart_df = pd.DataFrame({
        "hashtag": top_tags,
        "count": [counts[t] for t in top_tags],
        "sentiment": [dom_sentiment.get(t, "neutral") for t in top_tags],
    }).sort_values("count", ascending=True)

    colors = [PALETTE[s] for s in chart_df["sentiment"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(
        chart_df["hashtag"].apply(lambda x: f"#{x}"),
        chart_df["count"],
        color=colors,
        height=0.65,
        edgecolor="white",
        linewidth=0.5,
    )

    # Value labels on bars
    for bar in bars:
        ax.text(
            bar.get_width() + chart_df["count"].max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{int(bar.get_width()):,}",
            va="center",
            fontsize=8,
            color="#657786",
        )

    ax.set_title("Top Hashtags by Tweet Volume\n(colour = dominant sentiment)")
    ax.set_xlabel("Tweet count")
    ax.set_xlim(0, chart_df["count"].max() * 1.15)

    # Legend
    for label, color in PALETTE.items():
        ax.bar(0, 0, color=color, label=label.capitalize())
    ax.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "hashtag_sentiment.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved hashtag_sentiment.png")


# ── 3. Confusion matrices ─────────────────────────────────────────────────────

def plot_confusion_matrices(metrics: dict) -> None:
    classes = None
    pairs = []
    for key in ("naive_bayes", "svm"):
        if key in metrics:
            cm = np.array(metrics[key]["confusion_matrix"])
            if classes is None:
                # infer class names from per_class_f1 keys
                classes = list(metrics[key].get("per_class_f1", {}).keys())
                if not classes:
                    classes = [str(i) for i in range(cm.shape[0])]
            pairs.append((
                metrics[key]["name"] if "name" in metrics[key]
                else key.replace("_", " ").title(),
                cm,
            ))

    if not pairs:
        print("  No confusion matrix data — skipping.")
        return

    fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 5))
    if len(pairs) == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, pairs):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm,
            annot=cm,            # show raw counts
            fmt="d",
            cmap="Blues",
            xticklabels=[c.capitalize() for c in (classes or [])],
            yticklabels=[c.capitalize() for c in (classes or [])],
            ax=ax,
            linewidths=0.5,
            linecolor="white",
            cbar=False,
            annot_kws={"size": 10},
        )
        acc = metrics[list(metrics.keys())[pairs.index((name, cm))]].get("accuracy", 0)
        ax.set_title(f"{name}\nAccuracy: {acc*100:.1f}%")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved confusion_matrices.png")


# ── 4. Top TF-IDF features ────────────────────────────────────────────────────

def plot_tfidf_features(metrics: dict, top_n: int = 10) -> None:
    features = metrics.get("top_features")
    if not features:
        print("  No top_features in metrics — skipping feature chart.")
        return

    classes = list(features.keys())
    n_classes = len(classes)
    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 5))
    if n_classes == 1:
        axes = [axes]

    for ax, cls in zip(axes, classes):
        items = features[cls][:top_n]
        words = [i["feature"] for i in reversed(items)]
        scores = [i["score"] for i in reversed(items)]
        bars = ax.barh(
            words, scores,
            color=PALETTE.get(cls, ACCENT),
            height=0.65,
            alpha=0.85,
        )
        ax.set_title(cls.capitalize())
        ax.set_xlabel("Log probability")
        ax.invert_xaxis()

    fig.suptitle("Top TF-IDF Features by Class (Naive Bayes)", fontsize=13,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "tfidf_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved tfidf_features.png")


# ── 5. Classifier comparison ──────────────────────────────────────────────────

def plot_classifier_comparison(metrics: dict) -> None:
    model_names = []
    accuracies = []
    f1_macros = []

    for key, val in metrics.items():
        if key in ("top_features",):
            continue
        if isinstance(val, dict) and "accuracy" in val:
            model_names.append(val.get("name", key))
            accuracies.append(val["accuracy"] * 100)
            f1_macros.append(val["f1_macro"] * 100)

    if not model_names:
        print("  No classifier metrics — skipping comparison chart.")
        return

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy",
                   color=ACCENT, alpha=0.9, edgecolor="white")
    bars2 = ax.bar(x + width / 2, f1_macros, width, label="F1 Macro",
                   color="#9b59b6", alpha=0.9, edgecolor="white")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.5,
            f"{h:.1f}%",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_title("Classifier Performance Comparison")
    ax.set_ylabel("Score (%)")
    ax.legend()

    plt.tight_layout()
    fig.savefig(OUT_DIR / "classifier_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved classifier_comparison.png")


# ── 6. Sentiment distribution pie ────────────────────────────────────────────

def plot_label_distribution(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts()
    labels = [l.capitalize() for l in counts.index]
    colors = [PALETTE.get(l.lower(), "#ccc") for l in counts.index]

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontsize(10)
        at.set_fontweight("bold")

    ax.set_title(f"Sentiment Distribution\n(n = {len(df):,} tweets)")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "label_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved label_distribution.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def visualize(data_path: str, metrics_path: str) -> None:
    _style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {data_path}...")
    df = pd.read_csv(data_path)
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        df["week"] = df["created_at"].dt.to_period("W").astype(str)

    metrics = {}
    if Path(metrics_path).exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
        print(f"Loaded metrics from {metrics_path}")
    else:
        print(f"  Metrics file not found at {metrics_path} — skipping model charts.")

    print("\nGenerating charts...")
    plot_label_distribution(df)
    plot_sentiment_trend(df)
    plot_hashtag_sentiment(df)
    if metrics:
        plot_confusion_matrices(metrics)
        plot_tfidf_features(metrics)
        plot_classifier_comparison(metrics)

    print(f"\nAll charts saved to {OUT_DIR}/")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate sentiment visualizations")
    parser.add_argument("--data", default="data/processed_tweets.csv")
    parser.add_argument("--metrics", default="models/metrics.json")
    args = parser.parse_args()
    visualize(args.data, args.metrics)


if __name__ == "__main__":
    main()
