"""
Model training, testing and evaluation (Chapter 3, Sections 3.5.2 - 3.5.6).

Run from the project root:
    python -m ml.train

Outputs
    model/vectorizer.joblib        trained TF-IDF vectoriser
    model/model.joblib             trained Logistic Regression classifier
    model/metadata.json            settings used + test metrics (read by the web app)
    reports/metrics.json           all evaluation results
    reports/classification_report.txt
    reports/misclassified_samples.csv
    reports/figures/*.png          charts for Chapter Four
"""
import json
import os
import time
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from ml.preprocess import clean_text, preprocess  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "fake_or_real_news.csv")
MODEL_DIR = os.path.join(ROOT, "model")
REPORT_DIR = os.path.join(ROOT, "reports")
FIG_DIR = os.path.join(REPORT_DIR, "figures")

RANDOM_STATE = 42
TEST_SIZE = 0.20
LABELS = {"REAL": 0, "FAKE": 1}          # FAKE is the positive class
CLASS_NAMES = ["REAL", "FAKE"]


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    info = {"raw_records": int(len(df))}

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    empty = df["text"].str.strip() == ""
    info["empty_text_removed"] = int(empty.sum())
    df = df[~empty]

    dup = df.duplicated(subset=["text"])
    info["duplicates_removed"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    df["content"] = df["title"] + ". " + df["text"]
    df["target"] = df["label"].map(LABELS)
    info["final_records"] = int(len(df))
    info["class_counts"] = df["label"].value_counts().to_dict()
    return df, info


def plot_class_distribution(df):
    counts = df["label"].value_counts().reindex(CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values, color=["#2e7d32", "#c62828"], width=0.55)
    ax.bar_label(bars, padding=3)
    ax.set_title("Class distribution after cleaning")
    ax.set_ylabel("Number of articles")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "class_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=[f"Predicted {c}" for c in CLASS_NAMES])
    ax.set_yticks([0, 1], labels=[f"Actual {c}" for c in CLASS_NAMES])
    names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_title("Confusion matrix (positive class = FAKE)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(m):
    names = ["Accuracy", "Precision", "Recall", "F1-score"]
    vals = [m["accuracy"], m["precision"], m["recall"], m["f1_score"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, [v * 100 for v in vals], color="#1565c0", width=0.55)
    ax.bar_label(bars, labels=[f"{v*100:.2f}%" for v in vals], padding=3)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model performance on the test set")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "performance_metrics.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_features(vectorizer, clf, n=15):
    terms = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]
    top_fake = np.argsort(coefs)[-n:]
    top_real = np.argsort(coefs)[:n]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(terms[top_real], -coefs[top_real], color="#2e7d32")
    axes[0].set_title("Terms that push towards REAL")
    axes[1].barh(terms[top_fake], coefs[top_fake], color="#c62828")
    axes[1].set_title("Terms that push towards FAKE")
    for ax in axes:
        ax.set_xlabel("Logistic Regression weight (absolute)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "top_features.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ([str(t) for t in terms[top_fake][::-1]], [str(t) for t in terms[top_real]])


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    t0 = time.time()

    # 1. Load and clean the dataset
    df, data_info = load_dataset()
    print(f"[1] Dataset loaded: {data_info}")
    plot_class_distribution(df)

    # 2. Preprocess (cleaning, lowercasing, tokenisation, stop words, lemmatisation)
    print("[2] Preprocessing text ...")
    df["processed"] = df["content"].apply(preprocess)
    example = df.iloc[0]
    preprocessing_example = {
        "original": example["content"][:400],
        "cleaned": clean_text(example["content"])[:400],
        "preprocessed": example["processed"][:400],
    }

    # 3. Train / test split (stratified, 80/20)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        df["processed"], df["target"], df.index,
        test_size=TEST_SIZE, stratify=df["target"], random_state=RANDOM_STATE)
    print(f"[3] Train: {len(X_train)}  Test: {len(X_test)}")

    # 4. TF-IDF + Logistic Regression. The regularisation strength C is chosen by
    #    5-fold cross-validation on the TRAINING data only; the vectoriser is
    #    refitted inside each fold so no test information leaks into training.
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.7,
                                  sublinear_tf=True, max_features=100_000)),
        ("clf", LogisticRegression(max_iter=2000, solver="liblinear")),
    ])
    grid = GridSearchCV(
        pipe, {"clf__C": [0.1, 1, 10, 30, 100]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1", n_jobs=-1)
    print("[4] Training with 5-fold cross-validation ...")
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    vectorizer, clf = best.named_steps["tfidf"], best.named_steps["clf"]
    cv_results = [{"C": p["clf__C"], "mean_cv_f1": round(float(s), 4)}
                  for p, s in zip(grid.cv_results_["params"], grid.cv_results_["mean_test_score"])]
    print(f"    Best C = {grid.best_params_['clf__C']}  CV F1 = {grid.best_score_:.4f}")

    # 5. Test on the held-out data (vectoriser fitted on training data only)
    y_pred = clf.predict(vectorizer.transform(X_test))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "positive_class": "FAKE",
    }
    train_acc = float(accuracy_score(y_train, clf.predict(vectorizer.transform(X_train))))
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4)
    print("[5] Test results\n" + report)
    print(f"    Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    plot_confusion_matrix(cm)
    plot_metrics(metrics)
    top_fake, top_real = plot_top_features(vectorizer, clf)

    # Misclassified examples for the discussion in Chapter Four
    wrong = idx_test[(y_pred != y_test.values)]
    mis = df.loc[wrong, ["title", "label"]].copy()
    mis["predicted"] = ["FAKE" if p == 1 else "REAL" for p in y_pred[y_pred != y_test.values]]
    mis.to_csv(os.path.join(REPORT_DIR, "misclassified_samples.csv"), index=False)

    # 6. Save the model and the results
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.joblib"))
    joblib.dump(clf, os.path.join(MODEL_DIR, "model.joblib"))

    results = {
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": data_info,
        "split": {"train": int(len(X_train)), "test": int(len(X_test)),
                  "test_size": TEST_SIZE, "stratified": True, "random_state": RANDOM_STATE},
        "tfidf": {"ngram_range": "(1, 2)", "min_df": 2, "max_df": 0.7, "sublinear_tf": True,
                  "vocabulary_size": int(len(vectorizer.vocabulary_))},
        "logistic_regression": {"C": grid.best_params_["clf__C"], "solver": "liblinear",
                                "max_iter": 2000},
        "cross_validation": cv_results,
        "train_accuracy": train_acc,
        "test_metrics": metrics,
        "top_fake_terms": top_fake,
        "top_real_terms": top_real,
        "preprocessing_example": preprocessing_example,
        "training_time_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(REPORT_DIR, "classification_report.txt"), "w") as f:
        f.write(report + f"\nConfusion matrix (positive = FAKE): TN={tn} FP={fp} FN={fn} TP={tp}\n")
    print(f"[6] Saved model and reports in {results['training_time_seconds']}s")


if __name__ == "__main__":
    main()
