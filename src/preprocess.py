import os
import nltk

nltk.data.path.append(os.path.abspath("nltk_data"))
import re
import json
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split

from config import DATA_DIR, PROCESSED_DIR, SEED


STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean_text(text):
    text = text.replace("<br />", " ").lower()
    tokens = re.findall(r"[a-z]+", text)
    tokens = [
        STEMMER.stem(w)
        for w in tokens
        if w not in STOPWORDS and len(w) > 1
    ]
    return " ".join(tokens)


def load_split(split):
    rows = []
    for label, sub in [(1, "pos"), (0, "neg")]:
        folder = os.path.join(DATA_DIR, split, sub)
        for fn in os.listdir(folder):
            path = os.path.join(folder, fn)
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                rows.append((clean_text(text), label))
    return rows


def split_and_save(df):
    """去重后再做分层划分，避免相同文本跨训练/验证/测试集合。"""
    input_total = int(len(df))
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    removed_duplicates = input_total - int(len(df))
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)

    summary = {
        "dataset": "IMDB Movie Reviews",
        "source_total": input_total,
        "removed_duplicates": removed_duplicates,
        "total": int(len(df)),
        "train": int(len(train_df)),
        "val": int(len(val_df)),
        "test": int(len(test_df)),
        "train_label_dist": train_df["label"].value_counts().to_dict(),
        "val_label_dist": val_df["label"].value_counts().to_dict(),
        "test_label_dist": test_df["label"].value_counts().to_dict(),
        "split": "70/15/15 stratified, seed=42",
        "leakage_control": "deduplicate identical preprocessed texts before splitting",
        "preprocess": "lower, regex tokenize, stopwords removal, Porter stemming",
    }
    with open(os.path.join(PROCESSED_DIR, "data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main():
    rows = load_split("train") + load_split("test")
    df = pd.DataFrame(rows, columns=["text", "label"])
    summary = split_and_save(df)
    print(summary)


if __name__ == "__main__":
    main()
