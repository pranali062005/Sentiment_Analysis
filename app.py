import os
import pickle
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "sentiment.pkl")

with open(VECTORIZER_PATH, "rb") as vec_file:
    vectorizer = pickle.load(vec_file)

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Review Sentiment Analyzer</title>
    <style>
        :root {
            --bg-black: #070b12;
            --card-black: #0d1522;
            --input-black: #080e18;
            --border-blue: #1e3a5f;
            --accent-blue: #2563eb;
            --accent-blue-hover: #1d4ed8;
            --bright-blue: #60a5fa;
            --text-light: #e2e8f0;
            --text-muted: #94a3b8;
            --pos-bg: rgba(37, 99, 235, 0.16);
            --pos-border: #3b82f6;
            --pos-text: #93c5fd;
            --neg-bg: rgba(15, 23, 42, 0.9);
            --neg-border: #64748b;
            --neg-text: #cbd5e1;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }

        body {
            min-height: 100vh;
            background: radial-gradient(circle at top, #0f203a 0%, var(--bg-black) 65%);
            color: var(--text-light);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 24px;
        }

        .container {
            width: 100%;
            max-width: 680px;
            background: var(--card-black);
            border: 1px solid var(--border-blue);
            border-radius: 16px;
            padding: 32px;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(37, 99, 235, 0.15);
        }

        .header {
            border-bottom: 1px solid rgba(59, 130, 246, 0.22);
            padding-bottom: 18px;
            margin-bottom: 24px;
        }

        .badge {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--bright-blue);
            background: rgba(37, 99, 235, 0.14);
            border: 1px solid rgba(96, 165, 250, 0.35);
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 10px;
        }

        h1 {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 6px;
        }

        .subtitle {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        label {
            display: block;
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--bright-blue);
            margin-bottom: 10px;
        }

        textarea {
            width: 100%;
            min-height: 140px;
            background: var(--input-black);
            color: var(--text-light);
            border: 1px solid var(--border-blue);
            border-radius: 12px;
            padding: 14px 16px;
            font-size: 1rem;
            line-height: 1.5;
            resize: vertical;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }

        textarea:focus {
            outline: none;
            border-color: var(--bright-blue);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.25);
        }

        .actions {
            display: flex;
            gap: 12px;
            margin-top: 18px;
            justify-content: flex-end;
        }

        button {
            background: linear-gradient(135deg, var(--accent-blue), #1e40af);
            color: #ffffff;
            border: 1px solid rgba(147, 197, 253, 0.3);
            border-radius: 10px;
            padding: 12px 24px;
            font-size: 0.98rem;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.12s ease, background 0.2s ease, box-shadow 0.2s ease;
        }

        button:hover {
            background: linear-gradient(135deg, var(--accent-blue-hover), #172554);
            box-shadow: 0 8px 20px rgba(37, 99, 235, 0.35);
        }

        button:active {
            transform: scale(0.99);
        }

        .result-card {
            margin-top: 26px;
            padding: 20px;
            border-radius: 12px;
            background: #09111d;
            border: 1px solid var(--border-blue);
        }

        .result-card.positive {
            background: var(--pos-bg);
            border-color: var(--pos-border);
        }

        .result-card.negative {
            background: var(--neg-bg);
            border-color: var(--neg-border);
        }

        .result-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
            margin-bottom: 14px;
        }

        .sentiment-label {
            font-size: 1.35rem;
            font-weight: 700;
            text-transform: capitalize;
        }

        .positive .sentiment-label {
            color: var(--pos-text);
        }

        .negative .sentiment-label {
            color: var(--neg-text);
        }

        .score-pill {
            background: rgba(7, 11, 18, 0.75);
            border: 1px solid rgba(96, 165, 250, 0.4);
            color: var(--bright-blue);
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.92rem;
            font-weight: 700;
        }

        .meter-track {
            width: 100%;
            height: 10px;
            background: rgba(15, 23, 42, 0.9);
            border-radius: 999px;
            overflow: hidden;
            border: 1px solid rgba(59, 130, 246, 0.25);
        }

        .meter-fill {
            height: 100%;
            background: linear-gradient(90deg, #1d4ed8, #60a5fa);
            border-radius: 999px;
        }

        .review-preview {
            margin-top: 14px;
            font-size: 0.88rem;
            color: var(--text-muted);
            word-break: break-word;
        }

        .error-box {
            margin-top: 20px;
            padding: 14px 16px;
            border-radius: 10px;
            background: rgba(30, 58, 138, 0.25);
            border: 1px solid #3b82f6;
            color: #bfdbfe;
            font-size: 0.92rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <span class="badge">Flask • TF-IDF + MultinomialNB</span>
            <h1>Review Sentiment Analyzer</h1>
            <p class="subtitle">Enter a review below to inspect its predicted sentiment and confidence score.</p>
        </div>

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
        <div class="error-box">{{ error }}</div>
        {% endif %}

        {% if result %}
        <div class="result-card {{ result.css_class }}">
            <div class="result-top">
                <div class="sentiment-label">Sentiment: {{ result.sentiment }}</div>
                <div class="score-pill">Score: {{ result.score_percent }}% ({{ result.score_raw }})</div>
            </div>
            <div class="meter-track">
                <div class="meter-fill" style="width: {{ result.score_percent }}%;"></div>
            </div>
            <p class="review-preview"><strong>Analyzed Review:</strong> “{{ result.review }}”</p>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""


def predict_review(text: str):
    features = vectorizer.transform([text])
    prediction = str(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = [str(c) for c in model.classes_]
        if prediction in classes:
            score = float(probs[classes.index(prediction)])
        else:
            score = float(max(probs))
    elif hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(features)[0])
        # Map margin to a 0.5 - 1.0 confidence indicator if probabilities aren't exposed
        score = min(1.0, max(0.5, 1.0 / (1.0 + pow(2.718281828, -abs(raw_score)))))
    else:
        score = 1.0

    css_class = "positive" if prediction.lower() == "positive" else "negative"
    return {
        "review": text,
        "sentiment": prediction,
        "css_class": css_class,
        "score_raw": round(score, 4),
        "score_percent": round(score * 100, 2),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    review_text = ""

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if not review_text:
            error = "Please enter a non-empty review before submitting."
        else:
            try:
                result = predict_review(review_text)
            except Exception as exc:
                error = f"Prediction error: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        review_text=review_text,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
