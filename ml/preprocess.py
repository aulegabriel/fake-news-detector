"""
Text preprocessing for the Fake News Detection System (Chapter 3, Section 3.5.1).

The SAME function is used during training, testing and when classifying text
submitted through the web interface, so the model always receives input in a
consistent format.

Steps:
    1. Basic cleaning   - remove URLs, e-mail addresses, HTML tags, digits,
                          punctuation and extra spaces
    2. Lowercasing      - "Government" and "government" become the same term
    3. Tokenisation     - split the text into word tokens (NLTK RegexpTokenizer)
    4. Stop-word removal- drop common English words (NLTK stop-word list)
    5. Lemmatisation    - reduce words to their dictionary form (NLTK WordNet)
"""
import os
import re
from functools import lru_cache

import nltk

# Use the NLTK data bundled with the project so the system works offline
# and on servers where nltk.download() is not possible.
_NLTK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nltk_data")
if _NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DIR)

from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402
from nltk.tokenize import RegexpTokenizer  # noqa: E402

_STOP_WORDS = set(stopwords.words("english"))
_TOKENIZER = RegexpTokenizer(r"[a-z]+")
_LEMMATIZER = WordNetLemmatizer()

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_SPACES_RE = re.compile(r"\s+")


@lru_cache(maxsize=200_000)
def _lemma(word: str) -> str:
    return _LEMMATIZER.lemmatize(word)


def clean_text(text: str) -> str:
    """Step 1 and 2: basic cleaning and lowercasing."""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    return _SPACES_RE.sub(" ", text).strip()


def preprocess(text: str) -> str:
    """Full preprocessing pipeline. Returns a space-separated string of tokens
    that is ready for the TF-IDF vectoriser."""
    tokens = _TOKENIZER.tokenize(clean_text(text))
    tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 2]
    tokens = [_lemma(t) for t in tokens]
    return " ".join(tokens)


if __name__ == "__main__":
    sample = ("BREAKING: The Government has CONFIRMED that 5 new hospitals "
              "were opened today! Read more at https://example.com")
    print("Original    :", sample)
    print("Cleaned     :", clean_text(sample))
    print("Preprocessed:", preprocess(sample))
