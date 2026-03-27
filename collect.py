"""
collect.py — Twitter API v2 data collection via Tweepy.

Usage:
    python collect.py --query "#AI" --count 50000 --output data/raw_tweets.csv
    python collect.py --query "#WorldCup OR #Tech" --count 10000 --lang en
"""

import argparse
import csv
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import tweepy
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()


# ── Auth ──────────────────────────────────────────────────────────────────────

def get_client() -> tweepy.Client:
    bearer = os.getenv("TWITTER_BEARER_TOKEN")
    if not bearer:
        raise EnvironmentError(
            "TWITTER_BEARER_TOKEN not set. Add it to your .env file.\n"
            "Get credentials at: https://developer.twitter.com/en/portal/dashboard"
        )
    return tweepy.Client(bearer_token=bearer, wait_on_rate_limit=True)


# ── Collection ────────────────────────────────────────────────────────────────

TWEET_FIELDS = [
    "id", "text", "created_at", "lang",
    "public_metrics", "geo", "entities",
]

def collect_tweets(
    query: str,
    max_results: int,
    lang: str,
    output_path: str,
    days_back: int = 7,
) -> int:
    """
    Stream tweets matching `query` via the recent-search endpoint and write
    them to a CSV. Returns the total number of tweets collected.
    """
    client = get_client()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Twitter requires -is:retweet to exclude retweets; add lang filter
    full_query = f"({query}) lang:{lang} -is:retweet"

    start_time = datetime.now(timezone.utc) - timedelta(days=days_back)

    fieldnames = [
        "id", "text", "created_at", "retweet_count",
        "reply_count", "like_count", "hashtags",
    ]

    count = 0
    batch_size = min(100, max_results)  # API max per request is 100

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        pbar = tqdm(total=max_results, desc="Collecting tweets", unit="tweet")
        paginator = tweepy.Paginator(
            client.search_recent_tweets,
            query=full_query,
            tweet_fields=TWEET_FIELDS,
            start_time=start_time,
            max_results=batch_size,
        )

        for response in paginator:
            if not response.data:
                break
            for tweet in response.data:
                metrics = tweet.public_metrics or {}
                hashtags = []
                if tweet.entities and "hashtags" in tweet.entities:
                    hashtags = [h["tag"] for h in tweet.entities["hashtags"]]

                writer.writerow({
                    "id": tweet.id,
                    "text": tweet.text.replace("\n", " "),
                    "created_at": tweet.created_at,
                    "retweet_count": metrics.get("retweet_count", 0),
                    "reply_count": metrics.get("reply_count", 0),
                    "like_count": metrics.get("like_count", 0),
                    "hashtags": "|".join(hashtags),
                })
                count += 1
                pbar.update(1)

                if count >= max_results:
                    break

            if count >= max_results:
                break

            time.sleep(0.5)  # polite pacing between pages

        pbar.close()

    print(f"\nCollected {count:,} tweets → {output_path}")
    return count


# ── Synthetic fallback (no API key needed) ────────────────────────────────────

def generate_synthetic_data(output_path: str, n: int = 50_000) -> int:
    """
    Generate realistic synthetic tweet data for demo / testing.
    Produces a CSV with the same schema as collect_tweets().
    """
    import random
    import numpy as np

    rng = random.Random(42)
    np.random.seed(42)

    POSITIVE = [
        "Absolutely loving {topic}! This is incredible 🎉",
        "Just discovered {topic} and I'm amazed at how well it works!",
        "Great progress on {topic} today, feeling motivated 💪",
        "{topic} is changing the game. Highly recommend!",
        "Super excited about {topic}. The future looks bright ✨",
        "Can't believe how good {topic} has gotten. Impressive stuff.",
        "Huge fan of what {topic} is doing. Keep it up!",
        "Today was a great day learning about {topic} 😊",
    ]
    NEGATIVE = [
        "Really disappointed with {topic} today. Not what I expected.",
        "{topic} is seriously broken right now. This is frustrating.",
        "Why is {topic} so terrible? Completely unusable.",
        "Awful experience with {topic}. Will not recommend.",
        "Wasted hours on {topic}. Total disaster.",
        "Nobody asked for this {topic} update. Please revert it.",
        "{topic} keeps crashing. Fix your product!",
    ]
    NEUTRAL = [
        "Just read an article about {topic}. Interesting perspective.",
        "{topic} announced something today. Details are still unclear.",
        "Wondering what people think about {topic} these days.",
        "Anyone else following the {topic} story?",
        "There are a lot of opinions about {topic} online.",
        "New update for {topic} dropped. Haven't tried it yet.",
        "{topic} seems to be trending again.",
    ]

    TOPICS = [
        "AI", "ChatGPT", "crypto", "the new iPhone", "climate policy",
        "Twitter", "the election results", "Tesla", "Bitcoin",
        "this app", "the latest update", "remote work", "OpenAI",
    ]
    HASHTAGS_BY_TOPIC = {
        "AI": ["AI", "MachineLearning", "Tech"],
        "ChatGPT": ["ChatGPT", "AI", "OpenAI"],
        "crypto": ["Crypto", "Bitcoin", "Web3"],
        "the new iPhone": ["Apple", "iPhone", "Tech"],
        "climate policy": ["Climate", "GreenEnergy", "Policy"],
        "Twitter": ["Twitter", "SocialMedia"],
        "the election results": ["Election", "Politics"],
        "Tesla": ["Tesla", "EV", "ElonMusk"],
        "Bitcoin": ["Bitcoin", "Crypto"],
        "this app": ["App", "Tech"],
        "the latest update": ["Update", "Tech"],
        "remote work": ["RemoteWork", "WFH"],
        "OpenAI": ["OpenAI", "AI", "GPT"],
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    base_date = datetime(2024, 1, 1, tzinfo=timezone.utc)

    fieldnames = [
        "id", "text", "created_at", "retweet_count",
        "reply_count", "like_count", "hashtags",
    ]

    label_weights = [0.42, 0.35, 0.23]  # pos, neu, neg — mirrors real dist.

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i in tqdm(range(n), desc="Generating synthetic tweets", unit="tweet"):
            label = rng.choices(["positive", "neutral", "negative"], weights=label_weights)[0]
            topic = rng.choice(TOPICS)
            templates = {"positive": POSITIVE, "neutral": NEUTRAL, "negative": NEGATIVE}[label]
            text = rng.choice(templates).format(topic=topic)

            # Add some noise: extra words, mentions, URLs
            if rng.random() < 0.2:
                text += " " + rng.choice(["lol", "tbh", "ngl", "imo", "fyi"])
            if rng.random() < 0.15:
                text += " https://t.co/example"

            created_at = base_date + timedelta(
                seconds=int(np.random.exponential(scale=86400 * 90))
            )
            hashtags = HASHTAGS_BY_TOPIC.get(topic, [])
            if rng.random() < 0.3 and hashtags:
                picked = rng.sample(hashtags, k=min(2, len(hashtags)))
            else:
                picked = []

            writer.writerow({
                "id": 1_700_000_000_000_000_000 + i,
                "text": text,
                "created_at": created_at.isoformat(),
                "retweet_count": int(np.random.exponential(5)),
                "reply_count": int(np.random.exponential(2)),
                "like_count": int(np.random.exponential(10)),
                "hashtags": "|".join(picked),
            })

    print(f"\nGenerated {n:,} synthetic tweets → {output_path}")
    return n


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Collect tweets via Twitter API v2")
    parser.add_argument("--query", default="#AI OR #Tech", help="Search query")
    parser.add_argument("--count", type=int, default=50_000, help="Max tweets to collect")
    parser.add_argument("--lang", default="en", help="Language filter (default: en)")
    parser.add_argument("--output", default="data/raw_tweets.csv", help="Output CSV path")
    parser.add_argument("--days-back", type=int, default=7, help="Look-back window in days")
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Generate synthetic data (no API key required)"
    )
    args = parser.parse_args()

    if args.synthetic or not os.getenv("TWITTER_BEARER_TOKEN"):
        if not args.synthetic:
            print("⚠️  TWITTER_BEARER_TOKEN not found — using synthetic data generator.")
        generate_synthetic_data(args.output, n=args.count)
    else:
        collect_tweets(
            query=args.query,
            max_results=args.count,
            lang=args.lang,
            output_path=args.output,
            days_back=args.days_back,
        )


if __name__ == "__main__":
    main()
