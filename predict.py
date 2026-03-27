"""
predict.py — Run inference on new tweets using saved models.

Usage:
    python predict.py --text "I absolutely love this product!"
    python predict.py --file new_tweets.csv --model svm
    python predict.py --interactive
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd


# ── Load models ───────────────────────────────────────────────────────────────

MODEL_DIR = Path("models")

def load_model(name: str = "svm"):
    key = {"svm": "svm_model", "nb": "nb_model", "naive_bayes": "nb_model"}.get(
        name.lower(), "svm_model"
    )
    model_path = MODEL_DIR / f"{key}.pkl"
    le_path = MODEL_DIR / "label_encoder.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python train.py` first."
        )

    pipeline = joblib.load(model_path)
    le = joblib.load(le_path) if le_path.exists() else None
    return pipeline, le


# ── Preprocessing (inline, no circular import) ────────────────────────────────

import re, string, nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for r in ["stopwords", "wordnet", "punkt", "averaged_perceptron_tagger",
          "punkt_tab", "averaged_perceptron_tagger_eng"]:
    try:
        nltk.download(r, quiet=True)
    except Exception:
        pass

_STOP = set(stopwords.words("english")) - {"no", "not", "nor"}
_LEM = WordNetLemmatizer()
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_WS = re.compile(r"\s+")

def _wn_pos(tag):
    return {
        "J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV
    }.get(tag[0], wordnet.NOUN)

def _preprocess(text: str) -> str:
    text = _URL.sub(" ", str(text))
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(r" \1 ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    tokens = word_tokenize(text)
    pos = nltk.pos_tag(tokens)
    lemmas = [
        _LEM.lemmatize(t, _wn_pos(p))
        for t, p in pos
        if t not in _STOP and len(t) > 1
    ]
    return " ".join(lemmas)


# ── Prediction helpers ────────────────────────────────────────────────────────

EMOJI = {"positive": "✅", "neutral": "⬤ ", "negative": "❌"}

def predict_texts(texts: list[str], model_name: str = "svm") -> pd.DataFrame:
    pipeline, le = load_model(model_name)
    cleaned = [_preprocess(t) for t in texts]
    preds = pipeline.predict(cleaned)

    if le is not None:
        labels = le.inverse_transform(preds)
    else:
        labels = preds

    # Probability estimates (SVM via SGD supports decision_function)
    confidence = None
    if hasattr(pipeline.named_steps["clf"], "decision_function"):
        scores = pipeline.decision_function(cleaned)
        if scores.ndim == 2:
            confidence = scores.max(axis=1)

    result = pd.DataFrame({"text": texts, "sentiment": labels})
    if confidence is not None:
        result["confidence"] = confidence.round(3)
    return result


def predict_file(file_path: str, model_name: str = "svm", text_col: str = "text"):
    df = pd.read_csv(file_path)
    if text_col not in df.columns:
        raise ValueError(
            f"Column '{text_col}' not found. Available: {df.columns.tolist()}"
        )
    results = predict_texts(df[text_col].astype(str).tolist(), model_name)
    out_path = file_path.replace(".csv", f"_predictions_{model_name}.csv")
    results.to_csv(out_path, index=False)
    print(f"Saved predictions → {out_path}")
    return results


# ── Interactive mode ──────────────────────────────────────────────────────────

def interactive_mode(model_name: str = "svm"):
    pipeline, le = load_model(model_name)
    print(f"\n🐦 Twitter Sentiment Analyser ({model_name.upper()})")
    print("   Type a tweet and press Enter. Type 'quit' to exit.\n")
    while True:
        try:
            text = input("Tweet > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        result = predict_texts([text], model_name).iloc[0]
        emoji = EMOJI.get(result["sentiment"], "")
        conf = f"  (score: {result['confidence']:.2f})" if "confidence" in result else ""
        print(f"  → {emoji} {result['sentiment'].upper()}{conf}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Predict sentiment on new tweets")
    parser.add_argument("--text", help="Single tweet text to classify")
    parser.add_argument("--file", help="CSV file with tweets to classify")
    parser.add_argument("--text-col", default="text", help="Column name for tweet text")
    parser.add_argument("--model", default="svm", choices=["svm", "nb"],
                        help="Which model to use (default: svm)")
    parser.add_argument("--interactive", action="store_true",
                        help="Launch interactive prompt")
    args = parser.parse_args()

    if args.interactive:
        interactive_mode(args.model)
    elif args.text:
        result = predict_texts([args.text], args.model).iloc[0]
        emoji = EMOJI.get(result["sentiment"], "")
        print(f"\n{emoji} Sentiment : {result['sentiment'].upper()}")
        if "confidence" in result:
            print(f"   Confidence: {result['confidence']:.3f}")
    elif args.file:
        results = predict_file(args.file, args.model, args.text_col)
        print(results.to_string(index=False))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
