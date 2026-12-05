"""
Fake News Detection System - Flask web application (Chapter 3, Section 3.4.1).

Layers:
    Web interface   -> templates/ and static/
    Backend (Flask) -> this file: receives the text, validates it, returns the result
    ML component    -> ml/ (preprocessing, TF-IDF vectoriser, Logistic Regression)

Run:
    python app.py            then open http://127.0.0.1:5000
"""
import json
import os

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from ml.predictor import MAX_CHARS, MIN_WORDS, InputError, NewsClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(BASE_DIR, "reports", "figures")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024   # reject request bodies over 1 MB
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-in-production")

# The trained model is loaded ONCE when the application starts, so it does not
# need to be retrained or reloaded for every submission.
classifier = NewsClassifier()

with open(os.path.join(BASE_DIR, "data", "examples.json")) as f:
    EXAMPLES = json.load(f)


@app.context_processor
def inject_limits():
    return {"MIN_WORDS": MIN_WORDS, "MAX_CHARS": MAX_CHARS}


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", examples=EXAMPLES)


@app.route("/predict", methods=["POST"])
def predict():
    news_text = request.form.get("news_text", "")
    try:
        result = classifier.predict(news_text)
    except InputError as e:
        return render_template("index.html", examples=EXAMPLES, error=str(e),
                               news_text=news_text), 400
    return render_template("index.html", examples=EXAMPLES, result=result,
                           news_text=news_text)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint: POST {"text": "..."} -> {"label": "FAKE", "confidence": 97.1, ...}"""
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(classifier.predict(data.get("text")))
    except InputError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/performance")
def performance():
    return render_template("performance.html", meta=classifier.metadata)


@app.route("/about")
def about():
    return render_template("about.html", meta=classifier.metadata)


@app.route("/figures/<path:filename>")
def figures(filename):
    if not filename.endswith(".png"):
        abort(404)
    return send_from_directory(FIGURE_DIR, filename)


@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", code=404, message="Page not found."), 404


@app.errorhandler(413)
def too_large(_):
    return render_template("error.html", code=413,
                           message="The submitted text is too large."), 413


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", host="127.0.0.1", port=5000)
