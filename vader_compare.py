"""
vader_compare.py — Compare ML classifiers against VADER rule-based sentiment.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a lexicon-based
approach tuned for social media. This module:
  - Runs VADER on the processed tweet dataset
  - Compares accuracy / F1 against Naive Bayes and SVM
  - Produces a comparison chart and prints a detailed report

Usage:
    python vader_compare.py --data data/processed_tweets.csv
"""

import argparse
import json
import re
import string
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, f1_score

# ── Bundled mini-VADER (no NLTK download needed) ──────────────────────────────
# A lightweight VADER-compatible scorer using a subset of the lexicon.
# For production use, install vaderSentiment: pip install vaderSentiment

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER_AVAILABLE = True
except ImportError:
    _VADER_AVAILABLE = False

# Fallback: simple valence dictionary (100 high-signal words)
_VALENCE = {
    # Strong positive
    "love": 3.0, "amazing": 3.2, "excellent": 3.0, "awesome": 3.1,
    "fantastic": 3.2, "wonderful": 3.0, "brilliant": 3.0, "superb": 3.2,
    "outstanding": 3.1, "perfect": 3.0, "incredible": 3.2, "great": 2.8,
    "happy": 2.7, "thrilled": 3.0, "excited": 2.8, "phenomenal": 3.3,
    "delightful": 2.9, "glad": 2.5, "best": 2.8, "good": 2.0,
    "enjoy": 2.4, "recommend": 2.5, "impressive": 2.7, "beautiful": 2.8,
    # Mild positive
    "nice": 1.8, "fine": 1.4, "okay": 0.9, "decent": 1.5,
    "interesting": 1.2, "useful": 1.5, "helpful": 1.8,
    # Strong negative
    "hate": -3.2, "terrible": -3.1, "awful": -3.0, "horrible": -3.1,
    "disgusting": -3.2, "worst": -3.1, "garbage": -3.0, "scam": -3.0,
    "trash": -2.9, "pathetic": -2.9, "disaster": -2.8, "useless": -2.7,
    "angry": -2.5, "furious": -3.0, "outraged": -2.9, "ridiculous": -2.5,
    # Mild negative
    "disappointed": -2.4, "bad": -2.2, "broken": -2.3, "fail": -2.5,
    "crash": -2.3, "annoying": -2.2, "frustrating": -2.5, "error": -2.0,
    "wrong": -1.8, "problem": -1.7,
    # Negators (handled separately)
    "not": 0, "no": 0, "never": 0, "nor": 0,
}

_NEGATORS = {"not", "no", "never", "nor", "neither", "n't", "cannot", "can't"}
_URL = re.compile(r"https?://\S+")
_WS  = re.compile(r"\s+")


def _mini_vader_score(text: str) -> dict:
    """
    Minimal valence scorer — returns compound, pos, neu, neg.
    Handles negation in a 3-word window.
    """
    text = _URL.sub(" ", text.lower())
    text = text.translate(str.maketrans("", "", string.punctuation.replace("'", "")))
    tokens = _WS.sub(" ", text).strip().split()

    scores = []
    for i, tok in enumerate(tokens):
        if tok in _VALENCE and _VALENCE[tok] != 0:
            val = _VALENCE[tok]
            # Check preceding 3 tokens for negators
            window = tokens[max(0, i - 3):i]
            if any(w in _NEGATORS for w in window):
                val *= -0.74  # VADER-style negation damping
            scores.append(val)

    if not scores:
        return {"compound": 0.0, "pos": 0.0, "neu": 1.0, "neg": 0.0}

    raw = sum(scores)
    # Normalize to [-1, 1] with VADER's formula
    compound = raw / (abs(raw) + 15)
    pos = sum(s for s in scores if s > 0) / (abs(raw) + 15) if raw != 0 else 0
    neg = abs(sum(s for s in scores if s < 0)) / (abs(raw) + 15) if raw != 0 else 0
    neu = 1.0 - pos - neg

    return {
        "compound": round(compound, 4),
        "pos": round(max(0, pos), 4),
        "neu": round(max(0, neu), 4),
        "neg": round(max(0, neg), 4),
    }


def vader_label(text: str) -> str:
    """Map VADER compound score → sentiment label (standard thresholds)."""
    if _VADER_AVAILABLE:
        sia = SentimentIntensityAnalyzer()
        scores = sia.polarity_scores(text)
    else:
        scores = _mini_vader_score(text)

    c = scores["compound"]
    if c >= 0.05:
        return "positive"
    if c <= -0.05:
        return "negative"
    return "neutral"


# ── Load ML model predictions ─────────────────────────────────────────────────

def load_ml_predictions(data_path: str) -> pd.DataFrame:
    import joblib

    model_dir = Path("models")
    df = pd.read_csv(data_path).dropna(subset=["processed_text", "label"])
    X = df["processed_text"].astype(str)
    y_true = df["label"]

    le_path = model_dir / "label_encoder.pkl"
    le = joblib.load(le_path) if le_path.exists() else None

    for key, fname in [("svm", "svm_model.pkl"), ("nb", "nb_model.pkl")]:
        p = model_dir / fname
        if p.exists():
            pipeline = joblib.load(p)
            preds = pipeline.predict(X)
            df[f"pred_{key}"] = le.inverse_transform(preds) if le else preds

    return df, y_true


# ── Comparison ────────────────────────────────────────────────────────────────

def compare(data_path: str) -> dict:
    print(f"Loading {data_path}...")
    df, y_true = load_ml_predictions(data_path)

    # Run VADER on original text
    print("Running VADER on original tweets...")
    source_col = "text" if "text" in df.columns else "clean_text"
    df["pred_vader"] = df[source_col].astype(str).apply(vader_label)

    classes = sorted(y_true.unique())
    results = {}

    for name, col in [
        ("VADER", "pred_vader"),
        ("Naive Bayes", "pred_nb"),
        ("SVM", "pred_svm"),
    ]:
        if col not in df.columns:
            print(f"  Skipping {name} — model not found.")
            continue
        y_pred = df[col]
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        report = classification_report(
            y_true, y_pred, target_names=classes, output_dict=True, zero_division=0
        )
        results[name] = {
            "accuracy": acc,
            "f1_macro": f1,
            "per_class_f1": {c: report[c]["f1-score"] for c in classes if c in report},
        }
        print(f"\n  {name}: acc={acc:.3f}  F1={f1:.3f}")
        print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))

    return results, df


# ── Visualization ─────────────────────────────────────────────────────────────

def plot_comparison(results: dict, out_dir: str = "visualizations") -> None:
    Path(out_dir).mkdir(exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#e1e8ed", "grid.color": "#f0f0f0",
        "axes.grid": True, "font.family": "DejaVu Sans",
    })

    names = list(results.keys())
    accs  = [results[n]["accuracy"] * 100 for n in names]
    f1s   = [results[n]["f1_macro"] * 100 for n in names]
    colors = ["#9b59b6", "#1d9bf0", "#00ba7c"][:len(names)]

    x = np.arange(len(names))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Grouped bar: accuracy + F1
    ax = axes[0]
    b1 = ax.bar(x - w/2, accs, w, color=[c + "cc" for c in colors],
                label="Accuracy", edgecolor="white")
    b2 = ax.bar(x + w/2, f1s,  w, color=colors,
                label="F1 Macro", edgecolor="white")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .5,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_title("Accuracy & F1 Macro Comparison", fontweight="bold")
    ax.legend(frameon=False)

    # Per-class F1 grouped bars
    ax2 = axes[1]
    classes = list(next(iter(results.values()))["per_class_f1"].keys())
    xc = np.arange(len(classes))
    bw = 0.25

    for i, (name, color) in enumerate(zip(names, colors)):
        vals = [results[name]["per_class_f1"].get(c, 0) * 100 for c in classes]
        offset = (i - (len(names)-1)/2) * bw
        bars = ax2.bar(xc + offset, vals, bw, label=name, color=color,
                       alpha=0.85, edgecolor="white")

    ax2.set_xticks(xc)
    ax2.set_xticklabels([c.capitalize() for c in classes])
    ax2.set_ylim(0, 110)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax2.set_title("Per-class F1 Score", fontweight="bold")
    ax2.legend(frameon=False)

    fig.suptitle("VADER vs Naive Bayes vs SVM — Sentiment Classification",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = f"{out_dir}/vader_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="VADER vs ML classifier comparison")
    parser.add_argument("--data", default="data/processed_tweets.csv")
    args = parser.parse_args()

    results, _ = compare(args.data)

    print("\n" + "="*54)
    print("  SUMMARY: VADER vs ML Classifiers")
    print("="*54)
    for name, r in results.items():
        print(f"  {name:<14}  acc={r['accuracy']*100:.1f}%  F1={r['f1_macro']*100:.1f}%")

    if len(results) >= 2:
        vader_acc = results.get("VADER", {}).get("accuracy", 0)
        best_ml = max(
            {k: v for k, v in results.items() if k != "VADER"}.items(),
            key=lambda x: x[1]["accuracy"],
            default=(None, {"accuracy": 0}),
        )
        if best_ml[0]:
            delta = (best_ml[1]["accuracy"] - vader_acc) * 100
            print(f"\n  ML advantage over VADER: +{delta:.1f}pp ({best_ml[0]})")

    plot_comparison(results)


if __name__ == "__main__":
    main()
