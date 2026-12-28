import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
import joblib
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

from config import (
    PROCESSED_DIR, MODEL_DIR, LOG_DIR, FIG_DIR,
    MAX_LEN, BATCH_SIZE, EMBED_DIM, HIDDEN_DIM,
    NUM_FILTERS, DROPOUT, SEED, CPU_THREADS,
)
from models import TextCNN, BiLSTM
from utils import set_seed, binary_metrics, save_json


class TestDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def encode(self, text):
        ids = [self.vocab.get(w, 1) for w in text.split()[:MAX_LEN]]
        if len(ids) < MAX_LEN:
            ids += [0] * (MAX_LEN - len(ids))
        return ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.tensor(self.encode(self.texts[idx]), dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def plot_curves(y_true, y_prob, metrics, name):
    os.makedirs(FIG_DIR, exist_ok=True)

    cm = np.array(metrics["confusion_matrix"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{name}_confusion_matrix.png"))
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"{name} ROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{name}_roc.png"))
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["baseline", "textcnn", "bilstm"],
        required=True,
    )
    args = parser.parse_args()

    set_seed(SEED)
    torch.set_num_threads(CPU_THREADS)

    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    y_true = test_df["label"].values

    if args.model == "baseline":
        vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
        clf = joblib.load(os.path.join(MODEL_DIR, "baseline_lr.joblib"))
        X_test = vectorizer.transform(test_df["text"])
        y_prob = clf.predict_proba(X_test)[:, 1]
    else:
        with open(os.path.join(MODEL_DIR, "vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)

        ds = TestDataset(
            test_df["text"].tolist(),
            test_df["label"].tolist(),
            vocab,
        )
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

        if args.model == "textcnn":
            model = TextCNN(
                vocab_size=len(vocab),
                embed_dim=EMBED_DIM,
                num_filters=NUM_FILTERS,
                dropout=DROPOUT,
            )
        else:
            model = BiLSTM(
                vocab_size=len(vocab),
                embed_dim=EMBED_DIM,
                hidden_dim=HIDDEN_DIM,
                dropout=DROPOUT,
            )

        model.load_state_dict(
            torch.load(os.path.join(MODEL_DIR, f"{args.model}.pt"), map_location="cpu")
        )
        model.eval()

        probs = []
        with torch.no_grad():
            for x, _ in loader:
                logits = model(x)
                prob = torch.softmax(logits, dim=1)[:, 1].numpy()
                probs.extend(prob)
        y_prob = np.array(probs)

    metrics = binary_metrics(y_true, y_prob)
    save_json(metrics, os.path.join(LOG_DIR, f"{args.model}_test_metrics.json"))
    plot_curves(y_true, y_prob, metrics, args.model)

    err_df = test_df.copy()
    err_df["prob"] = y_prob
    err_df["pred"] = (y_prob >= 0.5).astype(int)
    err_df[err_df["label"] != err_df["pred"]].to_csv(
        os.path.join(LOG_DIR, f"{args.model}_misclassified.csv"),
        index=False,
    )

    print(f"{args.model} test metrics:", metrics)


if __name__ == "__main__":
    main()
