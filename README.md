# 基于深度学习的文本分类系统（IMDB 情感分析）

本项目为综合课程设计 II（自然语言处理方向）作业，完成 IMDB 电影评论二分类情感分析。项目实现了 **TF-IDF + 逻辑回归（LR）** 基线、**TextCNN** 和 **BiLSTM** 两种深度模型，并完成数据清洗、去重、分层划分、训练、验证、测试与误差分析。

## 实验结果

测试集共 7,436 条，只在模型训练与验证集模型选择完成后评估一次。

| 模型 | Accuracy | Macro-F1 | AUC |
|---|---:|---:|---:|
| **TF-IDF + LR** | 0.8975 | 0.8975 | 0.9617 |
| TextCNN | 0.8768 | 0.8767 | 0.9500 |
| BiLSTM | 0.8728 | 0.8728 | 0.9443 |

- 综合表现最佳：**TF-IDF + LR**（Accuracy 0.8975 / Macro-F1 0.8975 / AUC 0.9617）。
- 详细测试结果、训练日志、误分类样本见 `results/logs/`，混淆矩阵和 ROC 曲线见 `results/figures/`。
- 课堂展示 PPT 见 [`presentation.pptx`](presentation.pptx)。

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── AI_USE.md
├── presentation.pptx              # 5-10 分钟课堂展示 PPT
├── 自然语言处理.ipynb              # 结果展示与一键复现 Notebook
├── data/
│   ├── 下载说明.md
│   └── processed/                 # 去重、分层划分后的 train/val/test.csv
├── src/
│   ├── config.py                  # 全局超参数与随机种子
│   ├── download_data.py           # 下载 IMDB 数据集与 NLTK 停用词
│   ├── preprocess.py              # 清洗、分词、词干、去重、分层划分
│   ├── train_baseline.py          # TF-IDF + LR 基线
│   ├── train_dl.py                # TextCNN / BiLSTM 训练
│   ├── models.py                  # 两个深度模型结构
│   ├── evaluate.py                # 测试集评估、混淆矩阵、ROC、误分类导出
│   └── utils.py                   # 随机种子、指标计算、JSON 保存
└── results/
    ├── models/                    # 模型权重、TF-IDF 向量器、词表
    ├── logs/                      # 训练日志、验证/测试指标、误分类 CSV
    └── figures/                   # 混淆矩阵与 ROC 图
```

## 实验环境

- 操作系统：Windows
- Python：3.9.13
- CPU：Intel(R) Core(TM) Ultra 5 125H（14 核 / 18 线程），内存 32 GB
- GPU：无，使用 CPU 训练；`torch.set_num_threads(4)`
- 主要依赖：
  - `torch == 2.8.0+cpu`
  - `scikit-learn == 1.0.2`
  - `pandas == 1.4.4`
  - `numpy == 1.26.4`
  - `nltk == 3.7`
  - `matplotlib == 3.5.2`
  - `seaborn == 0.11.2`
  - `joblib == 1.1.0`

> 若仅需 CPU 版本 PyTorch，可先执行：
> `pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载数据与停用词

原始 IMDB 数据集体积较大，未纳入 Git；`data/processed/` 中已包含预处理后的数据，并已提交模型权重与日志。

若需要从原始数据完整复现：

```bash
python src/download_data.py
```

该脚本会下载并解压 `data/aclImdb/`，同时下载 NLTK 英文停用词到项目内的 `nltk_data/`。

### 3. 完整训练与评估流程

```bash
python src/preprocess.py
python src/train_baseline.py
python src/train_dl.py --model textcnn
python src/train_dl.py --model bilstm
python src/evaluate.py --model baseline
python src/evaluate.py --model textcnn
python src/evaluate.py --model bilstm
```

如果只想查看现有结果或快速复现评估，可直接打开 `自然语言处理.ipynb`（默认 `RUN_TRAINING = False`，读取 `results/` 中已有结果；改为 `True` 后从头训练）。仅运行评估不需要原始数据：

```bash
python src/evaluate.py --model baseline
python src/evaluate.py --model textcnn
python src/evaluate.py --model bilstm
```

## 数据与预处理（防泄漏）

- 数据集：IMDB Movie Reviews，原始 50,000 条（原始 train/test 各 25,000 条，正负各半）；
- 预处理：去 HTML 标签、转小写、正则提取英文词元、去 NLTK 停用词与单字符词、Porter 词干提取；
- 去重：对预处理后的文本去重，移除 428 条重复文本，保留 49,572 条唯一文本；
- 划分：按 70% / 15% / 15% 分层划分，固定 `SEED = 42`；
- 防泄漏校验：训练 / 验证 / 测试两两文本交集均为 0；测试集只在最终评估使用。

| 数据集 | 样本数 | 正类 | 负类 |
|---|---:|---:|---:|
| 训练集 `train.csv` | 34,700 | 17,415 | 17,285 |
| 验证集 `val.csv` | 7,436 | 3,732 | 3,704 |
| 测试集 `test.csv` | 7,436 | 3,732 | 3,704 |

更详细的数据来源与划分说明见 `data/下载说明.md` 和 `data/processed/data_summary.json`。

## 模型与训练设置

| 模型 | 关键配置 |
|---|---|
| TF-IDF + LR | TF-IDF 20,000 维、1–2 gram、`min_df=2`、`sublinear_tf=True`；LogisticRegression `C=1.0`、`solver=liblinear` |
| TextCNN | Embedding 100 维；Conv1d 卷积核 3/4/5，各 100 个；ReLU + 全局最大池化；Dropout 0.5 |
| BiLSTM | Embedding 100 维；双向 LSTM，`hidden_dim=64`；拼接双向输出 + 最大池化；Dropout 0.5 |

统一训练配置：

- 优化器：Adam，学习率 `1e-3`，batch size 64；
- 最大序列长度 200，词表大小 20,000，最小词频 2；
- 最多训练 8 个 epoch，Dropout 0.5；
- `ReduceLROnPlateau(mode="max", factor=0.5, patience=1)`；
- 早停 `patience=2`；按验证集 Macro-F1 保存最佳模型权重；
- 词表与 TF-IDF 向量器均只在训练集上拟合。

## 评估与误差分析

- 评估指标：Accuracy、Macro-F1、混淆矩阵、ROC/AUC；
- 输出文件：
  - `results/logs/*_val_metrics.json`：验证集指标；
  - `results/logs/*_test_metrics.json`：测试集指标；
  - `results/logs/*_train_log.csv`：深度模型逐轮训练日志；
  - `results/logs/*_misclassified.csv`：误分类样本、预测概率与预测标签；
  - `results/figures/*_confusion_matrix.png`、`*_roc.png`：可视化结果。

典型误分类来源包括：否定与转折（如 “not bad”“but”）、混合情感与讽刺、超过 `max_len=200` 的长评论被截断，以及池化层未显式屏蔽 padding。对应改进方向包括 BERT/RoBERTa 微调、自训练词向量、阈值调优、mask pooling 与长文本分段。

## 可复现性与防泄漏

- 全局随机种子 `SEED = 42`（Python、NumPy、PyTorch、DataLoader 生成器均已固定）；
- 数据先去重、再分层划分，保证三个集合之间无重复文本；
- 训练集用于更新参数，验证集用于早停、学习率调度和模型选择，测试集仅用于最终评估一次；
- 依赖版本已在 `requirements.txt` 中固定。

## 代码仓库

本目录已初始化为 Git 仓库并完成提交，远程仓库已推送到 GitHub：

- 远程仓库链接：<https://github.com/chen-peng-peng/keshe>
- 默认分支：`main`

## AI 使用声明

见 [`AI_USE.md`](AI_USE.md)。
