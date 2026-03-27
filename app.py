"""
app.py — Flask web app for real-time sentiment prediction.

Serves a single-page UI where users can type tweets and get instant
sentiment predictions from the trained SVM and Naive Bayes models.

Usage:
    python app.py
    # then open http://localhost:5000
"""

import json
import re
import string
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# ── Load models once at startup ───────────────────────────────────────────────

MODEL_DIR = Path("models")

def _load():
    models = {}
    le = None
    le_path = MODEL_DIR / "label_encoder.pkl"
    if le_path.exists():
        le = joblib.load(le_path)
    for key, fname in [("svm", "svm_model.pkl"), ("nb", "nb_model.pkl")]:
        p = MODEL_DIR / fname
        if p.exists():
            models[key] = joblib.load(p)
    return models, le

MODELS, LE = _load()

# ── Preprocessing (inline) ────────────────────────────────────────────────────

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _sk
    _STOP = set(_sk)
except ImportError:
    _STOP = set()

_STOP |= {
    "i","me","my","we","our","you","your","he","him","his","she","her",
    "it","its","they","them","their","a","an","the","and","but","or","so",
    "rt","via","http","https","co","amp",
}
_STOP -= {"no","not","nor","never"}

try:
    from nltk.stem.snowball import SnowballStemmer
    _stem = SnowballStemmer("english").stem
except Exception:
    _stem = lambda w: w

_URL  = re.compile(r"https?://\S+|www\.\S+")
_METH = re.compile(r"@\w+")
_HT   = re.compile(r"#(\w+)")
_TOK  = re.compile(r"\b[a-zA-Z]{2,}\b")
_WS   = re.compile(r"\s+")

def _preprocess(text: str) -> str:
    text = _URL.sub(" ", str(text))
    text = _METH.sub(" ", text)
    text = _HT.sub(r" \1 ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    tokens = [_stem(t) for t in _TOK.findall(text) if t not in _STOP]
    return " ".join(tokens)


# ── HTML template ─────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Twitter Sentiment Analyser</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg: #f7f9fa; --surface: #fff; --border: #e1e8ed;
    --text: #14171a; --muted: #657786; --accent: #1d9bf0;
    --pos: #00ba7c; --neg: #f4212e; --neu: #71767b;
    --radius: 12px; --shadow: 0 2px 12px rgba(0,0,0,.08);
  }
  body { font-family: -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
         background: var(--bg); color: var(--text); min-height: 100vh;
         display: flex; flex-direction: column; align-items: center;
         padding: 2rem 1rem; }
  header { text-align: center; margin-bottom: 2rem; }
  header h1 { font-size: 1.75rem; font-weight: 700; letter-spacing: -.02em; }
  header h1 span { color: var(--accent); }
  header p { color: var(--muted); font-size: .9rem; margin-top: .3rem; }
  .card { background: var(--surface); border: 1px solid var(--border);
          border-radius: var(--radius); box-shadow: var(--shadow);
          padding: 1.5rem; width: 100%; max-width: 680px; }
  .card + .card { margin-top: 1rem; }
  textarea {
    width: 100%; min-height: 100px; border: 1px solid var(--border);
    border-radius: 8px; padding: .75rem; font-size: .95rem;
    font-family: inherit; resize: vertical; outline: none;
    transition: border-color .15s;
  }
  textarea:focus { border-color: var(--accent); }
  .controls { display: flex; gap: .75rem; margin-top: .75rem; align-items: center; }
  .model-select { padding: .45rem .75rem; border: 1px solid var(--border);
                  border-radius: 8px; font-size: .85rem; background: var(--surface);
                  cursor: pointer; color: var(--text); }
  .btn { padding: .5rem 1.25rem; background: var(--accent); color: #fff;
         border: none; border-radius: 8px; font-size: .9rem; font-weight: 600;
         cursor: pointer; transition: opacity .15s; }
  .btn:hover { opacity: .85; }
  .btn:disabled { opacity: .5; cursor: not-allowed; }
  /* Result */
  #result { display: none; }
  .sentiment-badge {
    display: inline-block; padding: .35rem 1rem; border-radius: 999px;
    font-weight: 700; font-size: 1rem; letter-spacing: .03em; margin-bottom: .75rem;
  }
  .pos { background: #e6f9f1; color: var(--pos); }
  .neg { background: #fde8e9; color: var(--neg); }
  .neu { background: #f5f5f5; color: var(--neu); }
  .bar-row { display: flex; align-items: center; gap: .6rem; margin: .3rem 0; font-size: .85rem; }
  .bar-label { width: 70px; color: var(--muted); }
  .bar-track { flex: 1; height: 8px; background: #eee; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; transition: width .5s cubic-bezier(.4,0,.2,1); }
  .bar-pct { width: 38px; text-align: right; color: var(--text); font-weight: 500; }
  .meta { margin-top: .75rem; font-size: .8rem; color: var(--muted); }
  /* History */
  #history-list { list-style: none; }
  #history-list li {
    padding: .6rem 0; border-bottom: 1px solid var(--border);
    font-size: .88rem; display: flex; justify-content: space-between;
    align-items: center; gap: .5rem;
  }
  #history-list li:last-child { border-bottom: none; }
  .hist-text { flex: 1; color: var(--text); white-space: nowrap;
               overflow: hidden; text-overflow: ellipsis; }
  .hist-badge { flex-shrink: 0; padding: 2px 10px; border-radius: 99px;
                font-size: .75rem; font-weight: 600; }
  /* Loading */
  .spinner { display: inline-block; width: 14px; height: 14px;
             border: 2px solid rgba(255,255,255,.4);
             border-top-color: #fff; border-radius: 50%;
             animation: spin .7s linear infinite; margin-right: 6px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  #empty-hist { color: var(--muted); font-size: .88rem; text-align: center; padding: .5rem 0; }
</style>
</head>
<body>

<header>
  <h1>🐦 Twitter <span>Sentiment</span> Analyser</h1>
  <p>Naive Bayes &amp; SVM · TF-IDF features · Multi-class classification</p>
</header>

<div class="card">
  <textarea id="tweet-input" placeholder="Type or paste a tweet here…&#10;&#10;e.g. "I absolutely love this new update — game changer!""></textarea>
  <div class="controls">
    <select class="model-select" id="model-sel">
      <option value="svm">SVM (Linear) — 85% acc</option>
      <option value="nb">Naive Bayes — 79% acc</option>
      <option value="both">Compare both</option>
    </select>
    <button class="btn" id="analyse-btn" onclick="analyse()">Analyse</button>
  </div>
</div>

<div class="card" id="result">
  <div id="result-body"></div>
</div>

<div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.75rem">
    <span style="font-weight:600;font-size:.9rem">Recent predictions</span>
    <button onclick="clearHistory()" style="font-size:.75rem;color:var(--muted);background:none;border:none;cursor:pointer">Clear</button>
  </div>
  <ul id="history-list"><li id="empty-hist">No predictions yet</li></ul>
</div>

<script>
const COLORS = { positive: '#00ba7c', negative: '#f4212e', neutral: '#71767b' };
const BADGE_CLASS = { positive: 'pos', negative: 'neg', neutral: 'neu' };
const history = [];

async function analyse() {
  const text = document.getElementById('tweet-input').value.trim();
  if (!text) return;
  const model = document.getElementById('model-sel').value;
  const btn = document.getElementById('analyse-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Analysing…';

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, model }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderResult(text, data, model);
    addHistory(text, data, model);
  } catch (e) {
    document.getElementById('result-body').innerHTML =
      `<p style="color:var(--neg)">Error: ${e.message}</p>`;
    document.getElementById('result').style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Analyse';
  }
}

function renderResult(text, data, model) {
  const el = document.getElementById('result-body');
  const results = model === 'both' ? data.results : { [model]: data };

  let html = '';
  for (const [m, r] of Object.entries(results)) {
    const label = r.sentiment;
    const cls = BADGE_CLASS[label] || 'neu';
    const probs = r.probabilities || {};
    html += `
      <div style="margin-bottom:${model==='both'?'1.25rem':'0'}">
        ${model==='both' ? `<div style="font-size:.8rem;color:var(--muted);margin-bottom:.4rem;font-weight:600">${m.toUpperCase()}</div>` : ''}
        <span class="sentiment-badge ${cls}">${label.toUpperCase()}</span>
        ${Object.keys(probs).length ? `
          ${['positive','neutral','negative'].filter(k=>k in probs).map(k=>`
          <div class="bar-row">
            <span class="bar-label">${k.charAt(0).toUpperCase()+k.slice(1)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(probs[k]*100).toFixed(1)}%;background:${COLORS[k]}"></div></div>
            <span class="bar-pct">${(probs[k]*100).toFixed(1)}%</span>
          </div>`).join('')}` : ''}
        ${r.confidence !== undefined ? `<div class="meta">Decision score: ${r.confidence.toFixed(3)}</div>` : ''}
      </div>`;
  }
  el.innerHTML = html;
  document.getElementById('result').style.display = 'block';
}

function addHistory(text, data, model) {
  const label = model === 'both' ? data.results.svm.sentiment : data.sentiment;
  history.unshift({ text, label });
  if (history.length > 8) history.pop();

  const ul = document.getElementById('history-list');
  const empty = document.getElementById('empty-hist');
  if (empty) empty.remove();

  ul.innerHTML = history.map(h => `
    <li>
      <span class="hist-text">${escHtml(h.text)}</span>
      <span class="hist-badge" style="background:${COLORS[h.label]}22;color:${COLORS[h.label]}">${h.label}</span>
    </li>`).join('');
}

function clearHistory() {
  history.length = 0;
  document.getElementById('history-list').innerHTML = '<li id="empty-hist">No predictions yet</li>';
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

document.getElementById('tweet-input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.metaKey) analyse();
});
</script>
</body>
</html>"""


# ── API routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


def _predict_one(model_key: str, text: str) -> dict:
    if model_key not in MODELS:
        return {"error": f"Model '{model_key}' not loaded. Run train.py first."}

    pipeline = MODELS[model_key]
    cleaned = _preprocess(text)

    pred_idx = pipeline.predict([cleaned])[0]
    label = LE.inverse_transform([pred_idx])[0] if LE else str(pred_idx)

    result = {"sentiment": label}

    # Probability estimates
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        classes = LE.classes_ if LE else [str(i) for i in range(len(probs))]
        result["probabilities"] = {c: round(float(p), 4) for c, p in zip(classes, probs)}
    elif hasattr(clf, "decision_function"):
        scores = pipeline.decision_function([cleaned])[0]
        result["confidence"] = float(np.max(scores) if hasattr(scores, "__len__") else scores)

    return result


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)
    text = str(body.get("text", "")).strip()
    model = body.get("model", "svm")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    if model == "both":
        results = {}
        for key in ("svm", "nb"):
            results[key] = _predict_one(key, text)
        return jsonify({"results": results})

    result = _predict_one(model, text)
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "models_loaded": list(MODELS.keys()),
        "label_encoder": LE is not None,
    })


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not MODELS:
        print("[WARN] No models found. Run `python pipeline.py` first.")
    else:
        print(f"[OK] Loaded models: {list(MODELS.keys())}")
    print("[INFO] Starting server at http://localhost:5000")
    app.run(debug=True, port=5000)
