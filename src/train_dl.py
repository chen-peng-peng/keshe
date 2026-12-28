import os
import json
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import (
    PROCESSED_DIR, MODEL_DIR, LOG_DIR,
    VOCAB_SIZE, MAX_LEN, MIN_FREQ,
    BATCH_SIZE, EMBED_DIM, HIDDEN_DIM,
    NUM_FILTERS, DROPOUT, LR, EPOCHS,
    PATIENCE, SEED, CPU_THREADS,
)
from models import TextCNN, BiLSTM
from utils import set_seed, binary_metrics, save_json


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def encode(self, text):
        ids = [
            self.vocab.get(w, 1)
            for w in text.split()[:MAX_LEN]
        ]
        if len(ids) < MAX_LEN:
            ids += [0] * (MAX_LEN - len(ids))
        return ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.tensor(self.encode(self.texts[idx]), dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def build_vocab(texts):
    counter = Counter()
    for text in texts:
        counter.update(text.split())

    vocab = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.most_common(VOCAB_SIZE - 2):
        if freq >= MIN_FREQ:
            vocab[word] = len(vocab)
    return vocab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["textcnn", "bilstm"], required=True)
    args = parser.parse_args()

    set_seed(SEED)
    torch.set_num_threads(CPU_THREADS)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))

    vocab = build_vocab(train_df["text"].tolist())
    with open(os.path.join(MODEL_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    train_ds = TextDataset(train_df["text"].tolist(), train_df["label"].tolist(), vocab)
    val_ds = TextDataset(val_df["text"].tolist(), val_df["label"].tolist(), vocab)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    vocab_size = len(vocab)
    if args.model == "textcnn":
        model = TextCNN(
            vocab_size=vocab_size,
            embed_dim=EMBED_DIM,
            num_filters=NUM_FILTERS,
            dropout=DROPOUT,
        )
    else:
        model = BiLSTM(
            vocab_size=vocab_size,
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            dropout=DROPOUT,
        )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    best_f1 = -1.0
    patience_counter = 0
    log_rows = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

        train_loss = total_loss / len(train_ds)

        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                prob = torch.softmax(logits, dim=1)[:, 1].numpy()
                probs.extend(prob)
                ys.extend(y.numpy())

        metrics = binary_metrics(np.array(ys), np.array(probs))
        scheduler.step(metrics["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_roc_auc": metrics["roc_auc"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        log_rows.append(row)
        print(row)

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"{args.model}.pt"))
            save_json(metrics, os.path.join(LOG_DIR, f"{args.model}_val_metrics.json"))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

    pd.DataFrame(log_rows).to_csv(
        os.path.join(LOG_DIR, f"{args.model}_train_log.csv"),
        index=False,
    )


if __name__ == "__main__":
    main()
