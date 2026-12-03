import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Review Sentiment Analyzer</title>
  <style>
    :root {
      --bg-dark: #070d19;
      --card-bg: #0d172a;
      --input-bg: #081020;
      --border: #1e3a5f;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-glow: rgba(37, 99, 235, 0.28);
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --pos-bg: rgba(16, 185, 129, 0.14);
      --pos-border: rgba(16, 185, 129, 0.45);
      --pos-text: #34d399;
      --neg-bg: rgba(239, 68, 68, 0.14);
      --neg-border: rgba(239, 68, 68, 0.45);
      --neg-text: #f87171;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      min-height: 100vh;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top, #0f2347 0%, var(--bg-dark) 62%);
      color: var(--text-main);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }

    .container {
      width: 100%;
      max-width: 660px;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(59, 130, 246, 0.12);
    }

    .badge {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #60a5fa;
      background: rgba(37, 99, 235, 0.15);
      border: 1px solid rgba(59, 130, 246, 0.35);
      padding: 5px 12px;
      border-radius: 999px;
      margin-bottom: 14px;
    }

    h1 {
      font-size: 28px;
      font-weight: 700;
      color: #ffffff;
      margin-bottom: 8px;
    }

    .subtitle {
      color: var(--text-muted);
      font-size: 15px;
      line-height: 1.5;
      margin-bottom: 24px;
    }

    label {
      display: block;
      font-size: 14px;
      font-weight: 600;
      color: #cbd5e1;
      margin-bottom: 10px;
    }

    textarea {
      width: 100%;
      min-height: 140px;
      background: var(--input-bg);
      color: var(--text-main);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
      font-size: 15px;
      line-height: 1.55;
      resize: vertical;
      outline: none;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    textarea:focus {
      border-color: #3b82f6;
      box-shadow: 0 0 0 3px var(--accent-glow);
    }

    .actions {
      display: flex;
      justify-content: flex-end;
      margin-top: 18px;
    }

    button {
      background: linear-gradient(135deg, #2563eb, #1d4ed8);
      color: #ffffff;
      border: none;
      border-radius: 10px;
      padding: 12px 24px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 8px 20px var(--accent-glow);
      transition: transform 0.15s ease, background 0.2s ease;
    }

    button:hover {
      background: linear-gradient(135deg, #3b82f6, var(--accent-hover));
      transform: translateY(-1px);
    }

    button:active {
      transform: translateY(0);
    }

    .result-box {
      margin-top: 26px;
      padding: 20px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(8, 16, 32, 0.85);
    }

    .result-box.positive {
      background: var(--pos-bg);
      border-color: var(--pos-border);
    }

    .result-box.negative {
      background: var(--neg-bg);
      border-color: var(--neg-border);
    }

    .result-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
    }

    .sentiment-label {
      font-size: 20px;
      font-weight: 700;
    }

    .positive .sentiment-label {
      color: var(--pos-text);
    }

    .negative .sentiment-label {
      color: var(--neg-text);
    }

    .confidence-pill {
      font-size: 13px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 999px;
      background: rgba(15, 23, 42, 0.75);
      border: 1px solid rgba(148, 163, 184, 0.25);
      color: #e2e8f0;
    }

    .probs {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px;
      margin-top: 10px;
    }

    .prob-card {
      background: rgba(13, 23, 42, 0.85);
      border: 1px solid rgba(59, 130, 246, 0.2);
      border-radius: 10px;
      padding: 12px 14px;
    }

    .prob-name {
      font-size: 12px;
      color: var(--text-muted);
      margin-bottom: 4px;
    }

    .prob-val {
      font-size: 18px;
      font-weight: 700;
      color: #93c5fd;
    }

    .error-msg {
      margin-top: 20px;
      padding: 14px 16px;
      border-radius: 10px;
      background: var(--neg-bg);
      border: 1px solid var(--neg-border);
      color: var(--neg-text);
      font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="container">
    <span class="badge">NLP Sentiment Engine</span>
    <h1>Review Sentiment Analyzer</h1>
    <p class="subtitle">Enter a customer or product review below to predict its sentiment and probability score.</p>

    <form method="POST" action="/">
      <label for="review">Your Review</label>
      <textarea
        id="review"
        name="review"
        placeholder="Type or paste a review here..."
        required
      >{{ review_text or "" }}</textarea>

      <div class="actions">
        <button type="submit">Analyze Sentiment</button>
      </div>
    </form>

    {% if error %}
      <div class="error-msg">{{ error }}</div>
    {% endif %}

    {% if result %}
      <div class="result-box {{ result.css_class }}">
        <div class="result-header">
          <div class="sentiment-label">Sentiment: {{ result.sentiment }}</div>
          <div class="confidence-pill">Score: {{ result.top_prob }}%</div>
        </div>

        <div class="probs">
          {% for item in result.probabilities %}
            <div class="prob-card">
              <div class="prob-name">{{ item.label }} Probability</div>
              <div class="prob-val">{{ item.prob }}%</div>
            </div>
          {% endfor %}
        </div>
      </div>
    {% endif %}
  </div>
</body>
</html>
"""


def format_sentiment_label(raw_pred):
    if isinstance(raw_pred, (int, np.integer)):
        return "Positive" if int(raw_pred) == 1 else "Negative"
    text = str(raw_pred).strip().lower()
    if text in {"1", "pos", "positive"}:
        return "Positive"
    if text in {"0", "neg", "negative"}:
        return "Negative"
    return str(raw_pred).capitalize()


@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    result = None
    error = None

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if not review_text:
            error = "Please enter a review before submitting."
        else:
            features = vectorizer.transform([review_text])
            raw_pred = model.predict(features)[0]
            sentiment = format_sentiment_label(raw_pred)

            probabilities = []
            top_prob = None

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
                classes = getattr(model, "classes_", list(range(len(probs))))
                for cls, p in zip(classes, probs):
                    cls_label = format_sentiment_label(cls)
                    pct = round(float(p) * 100, 2)
                    probabilities.append({"label": cls_label, "prob": f"{pct:.2f}"})
                top_prob = f"{round(float(np.max(probs)) * 100, 2):.2f}"
            elif hasattr(model, "decision_function"):
                score = float(np.ravel(model.decision_function(features))[0])
                prob_pos = 1.0 / (1.0 + np.exp(-score))
                prob_neg = 1.0 - prob_pos
                probabilities = [
                    {"label": "Negative", "prob": f"{prob_neg * 100:.2f}"},
                    {"label": "Positive", "prob": f"{prob_pos * 100:.2f}"},
                ]
                top_prob = f"{max(prob_pos, prob_neg) * 100:.2f}"
            else:
                top_prob = "100.00"

            css_class = (
                "positive"
                if sentiment.lower() == "positive"
                else "negative"
                if sentiment.lower() == "negative"
                else ""
            )

            result = {
                "sentiment": sentiment,
                "top_prob": top_prob,
                "probabilities": probabilities,
                "css_class": css_class,
            }

    return render_template_string(
        HTML_PAGE,
        review_text=review_text,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
