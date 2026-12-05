"""
System tests (Chapter Four - testing procedures).

Run from the project root:
    python -m pytest -v
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import EXAMPLES, app  # noqa: E402
from ml.preprocess import preprocess  # noqa: E402
from ml.predictor import InputError, NewsClassifier  # noqa: E402


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture(scope="module")
def clf():
    return NewsClassifier()


def sample(label):
    ex = EXAMPLES[label]
    return ex["title"] + ". " + ex["text"]


# ---------- Unit tests: preprocessing ----------
def test_lowercase_and_punctuation_removed():
    assert preprocess("The GOVERNMENT, said!!!") == "government said"


def test_urls_and_numbers_removed():
    out = preprocess("Visit https://fake.com now 2024 for details")
    assert "http" not in out and "2024" not in out


def test_stopwords_removed_and_lemmatised():
    out = preprocess("The hospitals were opened by the officials")
    assert out.split() == ["hospital", "opened", "official"]


def test_preprocessing_is_consistent():
    text = "Breaking news about the election results"
    assert preprocess(text) == preprocess(text)


# ---------- Unit tests: input validation ----------
@pytest.mark.parametrize("bad", ["", "   ", None, "too short text here"])
def test_invalid_input_rejected(clf, bad):
    with pytest.raises(InputError):
        clf.predict(bad)


def test_overlong_input_rejected(clf):
    with pytest.raises(InputError):
        clf.predict("word " * 20_000)


# ---------- Unit tests: classification ----------
def test_real_sample_classified_real(clf):
    assert clf.predict(sample("REAL"))["label"] == "REAL"


def test_fake_sample_classified_fake(clf):
    assert clf.predict(sample("FAKE"))["label"] == "FAKE"


def test_probabilities_sum_to_100(clf):
    r = clf.predict(sample("REAL"))
    assert abs(r["probability_real"] + r["probability_fake"] - 100) < 0.2


def test_same_input_same_result(clf):
    assert clf.predict(sample("FAKE")) == clf.predict(sample("FAKE"))


# ---------- Integration tests: web application ----------
def test_home_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200 and b"News content" in r.data


def test_empty_submission_shows_error(client):
    r = client.post("/predict", data={"news_text": ""})
    assert r.status_code == 400 and b"Please enter" in r.data


def test_valid_submission_shows_result(client):
    r = client.post("/predict", data={"news_text": sample("FAKE")})
    assert r.status_code == 200 and b"FAKE NEWS" in r.data


def test_api_endpoint(client):
    r = client.post("/api/predict", json={"text": sample("REAL")})
    data = json.loads(r.data)
    assert r.status_code == 200 and data["label"] == "REAL"


def test_api_rejects_empty(client):
    r = client.post("/api/predict", json={"text": ""})
    assert r.status_code == 400 and "error" in json.loads(r.data)


def test_performance_and_about_pages(client):
    assert client.get("/performance").status_code == 200
    assert client.get("/about").status_code == 200
    assert client.get("/figures/confusion_matrix.png").status_code == 200


def test_unknown_page_returns_404(client):
    assert client.get("/does-not-exist").status_code == 404
