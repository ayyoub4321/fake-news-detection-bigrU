import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from flask import Flask, request, render_template_string
import numpy as np
import joblib
import re
import spacy
from tensorflow.keras.models import load_model

# ===== FLASK APP =====
app = Flask(__name__)

# ===== CONSTANTES =====
MAX_WORDS = 300
PAD_IDX = 0
UNK_IDX = 1
THRESHOLD = 0.6  # seuil pour REAL / FAKE

# ===== LOAD MODEL & VOCAB =====
model = load_model("best_model", compile=False)
vocab = joblib.load("vocab.pkl")

# ===== LOAD SPACY =====
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

# ===== FONCTIONS UTILITAIRES =====
def clean_tokenize(text):
    """Lowercase, remove non-alpha, lemmatize, remove stopwords"""
    doc = nlp(text.lower())
    tokens = [t.lemma_ for t in doc if t.is_alpha and not t.is_stop]
    return tokens

def encode(tokens):
    """Convert tokens to integer indices"""
    return [vocab.get(w, UNK_IDX) for w in tokens]

def pad(seq):
    """Pad or truncate sequence to MAX_WORDS"""
    return seq[:MAX_WORDS] + [PAD_IDX]*max(0, MAX_WORDS - len(seq))

def predict_text(text):
    """Full pipeline: preprocess, encode, pad, predict"""
    tokens = clean_tokenize(text)
    known_words = sum(1 for t in tokens if t in vocab)
    total_words = len(tokens)
    seq = pad(encode(tokens))
    X = np.array([seq])
    
    proba = float(model.predict(X, verbose=0)[0][0])
    
    THRESHOLD = 0.5  # seuil classique
    if proba >= THRESHOLD:
        result = "REAL"
    else:
        result = "FAKE"
    confidence = round(proba*100,2)
    
    return result, confidence, known_words, total_words

# ===== HTML TEMPLATE =====
html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>VeriNews AI Advanced</title>
<style>
body { margin:0; font-family:'Inter', sans-serif; background:#f4f6f8; color:#0f172a;}
header {text-align:center; padding:60px 20px;}
header h1 {font-size:52px; font-weight:800;}
header span {color:#2563eb;}
header p {font-size:18px; color:#475569;}
.container {max-width:900px; margin:auto; background:white; padding:40px; border-radius:20px; box-shadow:0 25px 50px rgba(0,0,0,0.08);}
textarea {width:100%; height:180px; border-radius:12px; border:1px solid #cbd5f5; padding:16px; font-size:15px; resize:none;}
button {margin-top:20px; width:100%; background:#2563eb; color:white; padding:14px; border:none; border-radius:12px; font-size:16px; cursor:pointer;}
button:hover {background:#1e40af;}
.result {margin-top:30px; padding:25px; border-radius:16px; font-size:18px; font-weight:700; text-align:center; transition: all 0.3s ease;}
.result.real {background:#ecfdf5; color:#065f46; border-left:6px solid #22c55e;}
.result.fake {background:#fef2f2; color:#7f1d1d; border-left:6px solid #ef4444;}
.progress-container {background:#e5e7eb; border-radius:12px; height:25px; margin-top:20px; width:100%;}
.progress-bar {height:100%; border-radius:12px; text-align:center; line-height:25px; color:white; font-weight:bold; transition: width 0.5s;}
.stats {margin-top:15px; font-size:14px; color:#475569;}
footer {text-align:center; margin:60px 0 20px 0; color:#94a3b8; font-size:14px;}
</style>
</head>
<body>

<header>
<h1>Veri<span>News</span> AI</h1>
<p>Advanced Fake News Detection with BiGRU</p>
</header>

<div class="container">
<form method="post">
<textarea name="text" placeholder="Paste your article here..." required>{{ request_text }}</textarea>
<button type="submit">Analyze</button>
</form>

{% if result %}
<div class="result {{ result|lower }}">
{% if result=='REAL' %}
✔ Article Credible
{% else %}
✖ Fake News Detected
{% endif %}
<br>Probability: {{ confidence }} %
</div>

<div class="progress-container">
<div class="progress-bar" style="width:{{ confidence }}%; background:{% if result=='REAL' %}#22c55e{% else %}#ef4444{% endif %};">{{ confidence }}%</div>
</div>

<div class="stats">
Total words: {{ total_words }} | Known words: {{ known_words }} | Unknown: {{ total_words - known_words }}
</div>
{% endif %}
</div>

<footer>
Academic Project • NLP • BiGRU
</footer>

</body>
</html>
"""

# ===== ROUTE FLASK =====
@app.route("/", methods=["GET","POST"])
def index():
    result = None
    confidence = None
    request_text = ""
    known_words = 0
    total_words = 0

    if request.method == "POST":
        request_text = request.form["text"]
        if len(request_text) > 20:
            result, confidence, known_words, total_words = predict_text(request_text)

    return render_template_string(html_template,
                                  result=result,
                                  confidence=confidence,
                                  request_text=request_text,
                                  known_words=known_words,
                                  total_words=total_words)

# ===== RUN SERVER =====
if __name__ == "__main__":
    app.run(debug=True)
