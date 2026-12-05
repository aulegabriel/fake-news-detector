# Fake News Detection System (NLP + Machine Learning + Flask)

Implementation of *"Design and Implementation of a Machine Learning-Based Fake News Detection
System Using Natural Language Processing"*.

Pipeline (as specified in Chapter 3): **NLTK preprocessing → TF-IDF → Logistic Regression**,
served through a **Flask** web interface (HTML, CSS, JavaScript).

## Results (test set, 1,212 unseen articles, positive class = FAKE)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 94.72% |
| Precision | 94.79% |
| Recall    | 94.79% |
| F1-score  | 94.79% |

Confusion matrix: TN = 566, FP = 32, FN = 32, TP = 582.
Full details: `reports/metrics.json` and `reports/classification_report.txt`.

## Project structure

```
fake_news_detector/
├── app.py                    Flask backend (routes, validation, result)
├── ml/
│   ├── preprocess.py         cleaning, lowercasing, tokenisation, stop words, lemmatisation
│   ├── train.py              split, TF-IDF, Logistic Regression, 5-fold CV, evaluation, charts
│   └── predictor.py          loads the saved model and classifies new text
├── model/                    trained vectorizer.joblib, model.joblib, metadata.json
├── data/
│   ├── fake_or_real_news.csv labelled dataset (6,335 articles, REAL / FAKE)
│   └── examples.json         two test-set samples used by the demo buttons
├── reports/                  metrics, classification report, misclassified samples
│   └── figures/              charts for Chapter Four
├── templates/                HTML pages (home, performance, about, error)
├── static/                   CSS and JavaScript
├── tests/test_system.py      20 unit and integration tests
├── screenshots/              screenshots of every page (for Chapter Four)
└── nltk_data/                bundled NLTK stop words + WordNet (works offline)
```

## How to run

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the web app (the model is already trained)
python app.py
# open http://127.0.0.1:5000
```

### Retrain the model (optional, ~1-2 minutes)

```bash
python -m ml.train
```

This regenerates everything in `model/` and `reports/`. Retrain if you see a scikit-learn
version warning when the app starts, or after changing the dataset or preprocessing.

### Run the tests

```bash
python -m pytest -v
```

### JSON API

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
     -d "{\"text\": \"paste at least twenty words of news text here ...\"}"
```

### Deploying (e.g. Render)

Build command `pip install -r requirements.txt`, start command `gunicorn app:app`.
Set a `SECRET_KEY` environment variable.

## Methodology summary (for Chapter Four)

1. **Dataset** – `fake_or_real_news.csv` (McIntire, widely used on Kaggle): 6,335 articles.
   36 empty texts and 240 duplicate texts removed → 6,059 (2,989 REAL, 3,070 FAKE). Title and
   body are combined.
2. **Preprocessing** – remove URLs, e-mails, HTML, digits and punctuation; lowercase; tokenise
   (NLTK `RegexpTokenizer`); remove NLTK English stop words and tokens ≤ 2 letters; lemmatise
   (NLTK `WordNetLemmatizer`).
3. **Split** – 80% training (4,847) / 20% testing (1,212), stratified, `random_state=42`.
4. **TF-IDF** – unigrams + bigrams, `min_df=2`, `max_df=0.7`, sublinear TF, max 100,000 terms.
   Fitted on training data only.
5. **Logistic Regression** – `liblinear` solver. C chosen from {0.1, 1, 10, 30, 100} by 5-fold
   stratified cross-validation on the training set (best C = 100, mean CV F1 = 0.9395).
6. **Evaluation** – accuracy, precision, recall, F1-score and confusion matrix on the test set.

### Points worth discussing

- Errors are balanced: 32 false positives and 32 false negatives.
- Training accuracy is 100% vs 94.7% test, which is normal for a high-dimensional TF-IDF
  model but shows some overfitting.
- `reports/figures/top_features.png` shows the words the model relies on. Some (e.g.
  "october", "november", "hillary") reflect the 2016 US election period the dataset comes
  from, which supports the *dataset dependency* limitation in Section 1.7: the model may be
  less accurate on Nigerian or recent news.
- `reports/misclassified_samples.csv` lists the test articles the model got wrong.
