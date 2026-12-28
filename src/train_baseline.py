import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from config import PROCESSED_DIR, MODEL_DIR, LOG_DIR, SEED
from utils import set_seed, binary_metrics, save_json


def main():
    set_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])

    clf = LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        C=1.0,
        random_state=SEED,
    )
    clf.fit(X_train, train_df["label"])

    val_prob = clf.predict_proba(X_val)[:, 1]
    metrics = binary_metrics(val_df["label"], val_prob)
    save_json(metrics, os.path.join(LOG_DIR, "baseline_val_metrics.json"))

    joblib.dump(clf, os.path.join(MODEL_DIR, "baseline_lr.joblib"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))

    print("Baseline validation metrics:", metrics)


if __name__ == "__main__":
    main()
