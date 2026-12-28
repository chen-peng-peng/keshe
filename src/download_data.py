"""下载并解压 IMDB 数据集和 NLTK 英文停用词。

用法（在项目根目录执行）：
    python src/download_data.py
"""
import os
import shutil
import tarfile
import urllib.request
import zipfile

import nltk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
ACL_IMDB_DIR = os.path.join(DATA_DIR, "aclImdb")
TAR_PATH = os.path.join(DATA_DIR, "aclImdb_v1.tar.gz")
DATASET_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def download_imdb():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.isdir(ACL_IMDB_DIR):
        if not os.path.isfile(TAR_PATH):
            print("Downloading IMDB to", TAR_PATH)
            urllib.request.urlretrieve(DATASET_URL, TAR_PATH)
        print("Extracting IMDB to", DATA_DIR)
        with tarfile.open(TAR_PATH, "r:gz") as tar:
            tar.extractall(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, "aclImdb")):
            print("IMDB ready:", ACL_IMDB_DIR)
        else:
            raise RuntimeError("解压完成但未找到 data/aclImdb 目录")

    for split in ("train", "test"):
        for label in ("pos", "neg"):
            folder = os.path.join(ACL_IMDB_DIR, split, label)
            print(folder, len(os.listdir(folder)))


def ensure_stopwords():
    local_nltk = os.path.join(ROOT, "nltk_data")
    os.makedirs(local_nltk, exist_ok=True)
    if local_nltk not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk)
    try:
        nltk.corpus.stopwords.words("english")
        print("NLTK stopwords ready:", local_nltk)
        return
    except LookupError:
        pass

    print("Downloading NLTK stopwords to", local_nltk)
    ok = nltk.download("stopwords", download_dir=local_nltk, quiet=True)
    if not ok:
        # 网络无法访问 NLTK 源时，尝试用项目内已下载的 zip 兜底
        zip_path = os.path.join(local_nltk, "stopwords.zip")
        if os.path.isfile(zip_path):
            target = os.path.join(local_nltk, "corpora")
            os.makedirs(target, exist_ok=True)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(target)
        else:
            raise RuntimeError("无法下载 NLTK stopwords，请检查网络后重试")
    # 兼容用户目录中已有的 NLTK 数据
    default_target = os.path.join(os.path.expanduser("~"), "nltk_data", "corpora", "stopwords")
    local_target = os.path.join(local_nltk, "corpora", "stopwords")
    if os.path.isdir(local_target) and not os.path.exists(default_target):
        os.makedirs(os.path.dirname(default_target), exist_ok=True)
        shutil.copytree(local_target, default_target)
    print("NLTK stopwords ready:", local_nltk)


if __name__ == "__main__":
    download_imdb()
    ensure_stopwords()
