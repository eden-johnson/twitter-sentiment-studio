"""
train.py — TF-IDF feature extraction + Naive Bayes & SVM training/evaluation.

Usage:
    python train.py --data data/processed_tweets.csv
    python train.py --data data/processed_tweets.csv --test-size 0.2 --max-features 20000
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


# ── TF-IDF configuration ──────────────────────────────────────────────────────

TFIDF_PARAMS = dict(
    max_features=30_000,
    ngram_range=(1, 2),       # unigrams + bigrams
    sublinear_tf=True,        # apply log(1 + tf) scaling
    min_df=3,                 # ignore terms appearing in < 3 docs
    max_df=0.85,              # ignore terms in > 85% of docs (too common)
    strip_accents="unicode",
    analyzer="word",
)


# ── Classifiers ───────────────────────────────────────────────────────────────

def build_nb_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", MultinomialNB(alpha=0.1)),   # Laplace smoothing
    ])


def build_svm_pipeline() -> Pipeline:
    """
    Linear SVM via SGD — equivalent to LinearSVC but supports partial_fit
    and probability estimates via Platt scaling if needed.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", SGDClassifier(
            loss="hinge",          # standard SVM hinge loss
            alpha=1e-4,
            max_iter=100,
            tol=1e-3,
            random_state=42,
            class_weight="balanced",  # handles class imbalance
            n_jobs=-1,
        )),
    ])


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(name: str, pipeline: Pipeline, X_test, y_test, classes: list) -> dict:
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1 (macro): {f1_macro:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=classes))

    print("Confusion matrix:")
    header = f"{'':>10}" + "".join(f"{c:>12}" for c in classes)
    print(header)
    for i, row in enumerate(cm):
        print(f"{classes[i]:>10}" + "".join(f"{v:>12}" for v in row))

    return {
        "name": name,
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "per_class_f1": {c: float(report[c]["f1-score"]) for c in classes},
        "confusion_matrix": cm.tolist(),
    }


# ── Cross-validation ──────────────────────────────────────────────────────────

def cross_validate(name: str, pipeline: Pipeline, X, y, cv: int = 5) -> float:
    print(f"\nRunning {cv}-fold CV for {name}...")
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
    print(f"  CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    return float(scores.mean())


# ── TF-IDF feature inspection ─────────────────────────────────────────────────

def top_features(pipeline: Pipeline, classes: list, n: int = 10) -> dict:
    """Extract top TF-IDF features per class (Naive Bayes only)."""
    clf = pipeline.named_steps["clf"]
    vec = pipeline.named_steps["tfidf"]
    feature_names = np.array(vec.get_feature_names_out())

    result = {}
    if hasattr(clf, "feature_log_prob_"):
        for i, cls in enumerate(classes):
            top_idx = clf.feature_log_prob_[i].argsort()[-n:][::-1]
            result[cls] = [
                {"feature": feature_names[j], "score": float(clf.feature_log_prob_[i][j])}
                for j in top_idx
            ]
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def train(
    data_path: str,
    test_size: float = 0.2,
    cv_folds: int = 5,
    model_dir: str = "models",
) -> dict:
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading {data_path}...")
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["processed_text", "label"])
    print(f"  {len(df):,} samples, labels: {df['label'].unique().tolist()}")

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    classes = list(le.classes_)
    X = df["processed_text"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    results = {}

    # ── Naive Bayes ──
    nb = build_nb_pipeline()
    cv_nb = cross_validate("Naive Bayes", nb, X_train, y_train, cv=cv_folds)
    nb.fit(X_train, y_train)
    nb_result = evaluate("Naive Bayes (Multinomial)", nb, X_test, y_test, classes)
    nb_result["cv_accuracy"] = cv_nb
    results["naive_bayes"] = nb_result

    # ── SVM ──
    svm = build_svm_pipeline()
    cv_svm = cross_validate("SVM (Linear)", svm, X_train, y_train, cv=cv_folds)
    svm.fit(X_train, y_train)
    svm_result = evaluate("SVM (Linear Kernel)", svm, X_test, y_test, classes)
    svm_result["cv_accuracy"] = cv_svm
    results["svm"] = svm_result

    # ── Feature inspection ──
    features = top_features(nb, classes)
    if features:
        print("\nTop NB features per class:")
        for cls, feats in features.items():
            top = [f["feature"] for f in feats[:5]]
            print(f"  {cls:10s}: {', '.join(top)}")
        results["top_features"] = features

    # ── Save models ──
    joblib.dump(nb, f"{model_dir}/nb_model.pkl")
    joblib.dump(svm, f"{model_dir}/svm_model.pkl")
    joblib.dump(le, f"{model_dir}/label_encoder.pkl")
    print(f"\nModels saved to {model_dir}/")

    # Save metrics JSON for later use by visualize.py
    with open(f"{model_dir}/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved → {model_dir}/metrics.json")

    # Summary
    print("\n" + "="*50)
    print("  SUMMARY")
    print("="*50)
    print(f"  Naive Bayes accuracy : {nb_result['accuracy']*100:.1f}%")
    print(f"  SVM accuracy         : {svm_result['accuracy']*100:.1f}%")
    winner = "SVM" if svm_result["accuracy"] >= nb_result["accuracy"] else "Naive Bayes"
    print(f"  Best classifier      : {winner}")

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train sentiment classifiers")
    parser.add_argument("--data", default="data/processed_tweets.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-features", type=int, default=30_000)
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()

    # Override TF-IDF param if provided
    TFIDF_PARAMS["max_features"] = args.max_features

    train(args.data, args.test_size, args.cv_folds, args.model_dir)


if __name__ == "__main__":
    main()
