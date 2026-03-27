"""
preprocess.py — NLP preprocessing pipeline (no external NLTK data downloads needed).

Steps:
  1. Clean  — URLs, mentions, hashtag symbols, special chars, lowercase
  2. Tokenize + Stopword removal — regex tokenizer + curated stopword list
  3. Normalize — SnowballStemmer (bundled in NLTK, no data download)
  4. Label  — keyword-based sentiment labelling (when no ground truth)

Usage:
    python preprocess.py --input data/raw_tweets.csv --output data/processed_tweets.csv
"""

import argparse
import re
import string
from pathlib import Path

import pandas as pd
from tqdm import tqdm

tqdm.pandas()

# ── Stopwords ─────────────────────────────────────────────────────────────────

STOP_WORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","only","own","same","so","than","too","very","s","t",
    "can","will","just","don","should","now","d","ll","m","o","re","ve","y",
    "ain","ma","wasn","weren","would","could","might","must","shall","may",
    "ought","rt","via","http","https","co","amp","gt","lt","quot","th",
}
STOP_WORDS -= {"no","not","nor","never","neither","nothing","nobody"}

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _sk
    STOP_WORDS |= set(_sk) - {"no","not","nor"}
except ImportError:
    pass

# ── Stemmer ───────────────────────────────────────────────────────────────────
try:
    from nltk.stem.snowball import SnowballStemmer
    _stemmer = SnowballStemmer("english")
    def _normalize(w):
        return _stemmer.stem(w)
except Exception:
    def _normalize(w):
        return w

# ── Patterns ──────────────────────────────────────────────────────────────────
URL_RE     = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
HTML_RE    = re.compile(r"<[^>]+>")
EMOJI_RE   = re.compile(r"[\U00010000-\U0010ffff]", flags=re.UNICODE)
WS_RE      = re.compile(r"\s+")
TOKEN_RE   = re.compile(r"\b[a-zA-Z]{2,}\b")

POSITIVE_KEYWORDS = {
    "love","great","amazing","awesome","fantastic","excellent","wonderful",
    "brilliant","happy","excited","good","best","incredible","superb",
    "outstanding","perfect","beautiful","recommend","loving","enjoy",
    "impressive","wow","yay","glad","thrilled","phenomenal","thankful",
}
NEGATIVE_KEYWORDS = {
    "hate","terrible","awful","horrible","disgusting","worst","disappointed",
    "bad","useless","broken","fail","error","crash","annoying","frustrating",
    "pathetic","garbage","scam","trash","disaster","wrong","angry","furious",
    "outraged","unacceptable","ridiculous",
}

# ── Functions ─────────────────────────────────────────────────────────────────

def clean_text(text):
    text = str(text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r" \1 ", text)
    text = EMOJI_RE.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    return WS_RE.sub(" ", text).strip()

def tokenize_and_normalize(text):
    return [_normalize(t) for t in TOKEN_RE.findall(text) if t not in STOP_WORDS]

def auto_label(tokens):
    ts = set(tokens)
    pos = len(ts & POSITIVE_KEYWORDS)
    neg = len(ts & NEGATIVE_KEYWORDS)
    return "positive" if pos > neg else ("negative" if neg > pos else "neutral")

# ── Main ──────────────────────────────────────────────────────────────────────

def preprocess(input_path, output_path):
    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"  {len(df):,} rows loaded")

    df = df.drop_duplicates(subset="text").dropna(subset=["text"])
    print(f"  {len(df):,} after dedup")

    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        df["week"] = df["created_at"].dt.to_period("W").astype(str)
        df["date"] = df["created_at"].dt.date

    print("Cleaning...")
    df["clean_text"] = df["text"].progress_apply(clean_text)
    print("Tokenizing...")
    df["tokens"] = df["clean_text"].progress_apply(tokenize_and_normalize)
    df["processed_text"] = df["tokens"].apply(" ".join)
    df = df[df["processed_text"].str.strip().astype(bool)]
    print(f"  {len(df):,} after cleaning")

    if "label" not in df.columns or df["label"].isna().all():
        print("Auto-labelling...")
        df["label"] = df["tokens"].progress_apply(auto_label)

    for lbl, cnt in df["label"].value_counts().items():
        print(f"  {lbl:10s}: {cnt:>6,}  ({cnt/len(df)*100:.1f}%)")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved → {output_path}")
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw_tweets.csv")
    p.add_argument("--output", default="data/processed_tweets.csv")
    a = p.parse_args()
    preprocess(a.input, a.output)

if __name__ == "__main__":
    main()
