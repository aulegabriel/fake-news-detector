"""
Loads the trained TF-IDF vectoriser and Logistic Regression model once, and
classifies new news text (Chapter 3, Section 3.2.3).
"""
import json
import os

import joblib

from ml.preprocess import preprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "model")

MIN_WORDS = 20          # shorter text gives the model too little to work with
MAX_CHARS = 50_000      # protects the server from very large submissions


class InputError(ValueError):
    """Raised when the submitted text is not usable."""


class NewsClassifier:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.vectorizer = joblib.load(os.path.join(model_dir, "vectorizer.joblib"))
        self.model = joblib.load(os.path.join(model_dir, "model.joblib"))
        with open(os.path.join(model_dir, "metadata.json")) as f:
            self.metadata = json.load(f)

    @staticmethod
    def validate(text):
        if text is None or not str(text).strip():
            raise InputError("Please enter or paste some news text before submitting.")
        text = str(text).strip()
        if len(text) > MAX_CHARS:
            raise InputError(f"The text is too long. Please submit at most {MAX_CHARS:,} characters.")
        if len(text.split()) < MIN_WORDS:
            raise InputError(f"The text is too short. Please provide at least {MIN_WORDS} words "
                             "so the system has enough content to analyse.")
        return text

    def predict(self, text: str) -> dict:
        text = self.validate(text)
        processed = preprocess(text)
        if not processed:
            raise InputError("The text does not contain enough meaningful English words to analyse.")
        features = self.vectorizer.transform([processed])
        prob_fake = float(self.model.predict_proba(features)[0][1])
        is_fake = prob_fake >= 0.5
        return {
            "label": "FAKE" if is_fake else "REAL",
            "confidence": round((prob_fake if is_fake else 1 - prob_fake) * 100, 1),
            "probability_fake": round(prob_fake * 100, 1),
            "probability_real": round((1 - prob_fake) * 100, 1),
            "word_count": len(text.split()),
        }
