"""
pipeline.py — End-to-end runner.

Runs the full pipeline:
  collect → preprocess → train → visualize

Uses synthetic data by default so no Twitter API key is needed.

Usage:
    python pipeline.py                         # synthetic data, 10k tweets
    python pipeline.py --count 50000           # synthetic, 50k tweets
    python pipeline.py --real --count 20000    # real Twitter API (needs .env)
"""

import argparse
import time
from pathlib import Path


def banner(text: str) -> None:
    line = "─" * 54
    print(f"\n{line}")
    print(f"  {text}")
    print(f"{line}")


def run_pipeline(count: int = 10_000, use_real: bool = False) -> None:
    t0 = time.time()

    Path("data").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    Path("visualizations").mkdir(exist_ok=True)

    # ── Step 1: Collect ──────────────────────────────────────────────────────
    banner("Step 1/4 · Data Collection")
    from collect import collect_tweets, generate_synthetic_data

    raw_path = "data/raw_tweets.csv"
    if use_real:
        collect_tweets(
            query="#AI OR #Tech OR #Twitter",
            max_results=count,
            lang="en",
            output_path=raw_path,
        )
    else:
        generate_synthetic_data(raw_path, n=count)

    # ── Step 2: Preprocess ───────────────────────────────────────────────────
    banner("Step 2/4 · NLP Preprocessing")
    from preprocess import preprocess

    processed_path = "data/processed_tweets.csv"
    preprocess(raw_path, processed_path)

    # ── Step 3: Train ────────────────────────────────────────────────────────
    banner("Step 3/4 · Model Training & Evaluation")
    from train import train

    metrics = train(
        data_path=processed_path,
        test_size=0.2,
        cv_folds=5,
        model_dir="models",
    )

    # ── Step 4: Visualize ────────────────────────────────────────────────────
    banner("Step 4/4 · Generating Visualizations")
    from visualize import visualize

    visualize(processed_path, "models/metrics.json")

    # ── Summary ──────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    banner(f"Pipeline complete in {elapsed:.1f}s")

    nb_acc = metrics.get("naive_bayes", {}).get("accuracy", 0)
    svm_acc = metrics.get("svm", {}).get("accuracy", 0)

    print(f"  Naive Bayes accuracy : {nb_acc*100:.2f}%")
    print(f"  SVM accuracy         : {svm_acc*100:.2f}%")
    print()
    print("  Outputs:")
    print("    data/processed_tweets.csv")
    print("    models/nb_model.pkl")
    print("    models/svm_model.pkl")
    for chart in Path("visualizations").glob("*.png"):
        print(f"    visualizations/{chart.name}")
    print()
    print("  Try the interactive predictor:")
    print("    python predict.py --interactive --model svm")


def main():
    parser = argparse.ArgumentParser(description="Run the full sentiment pipeline")
    parser.add_argument("--count", type=int, default=10_000,
                        help="Number of tweets (default: 10,000)")
    parser.add_argument("--real", action="store_true",
                        help="Use real Twitter API instead of synthetic data")
    args = parser.parse_args()
    run_pipeline(args.count, args.real)


if __name__ == "__main__":
    main()
