# 手撕 Bert

从零实现 BERT 模型（PyTorch），包含预训练（MLM + NSP）和句子分类下游任务。

## 项目结构

```
├── Bert/
│   ├── Bert.py                     # Bert 核心结构：Embedding / Attention / Encoder / Pooler
│   ├── BertClassification.py       # BertForSentenceClassification 分类头
│   └── BertModelTrain.py           # 预训练相关：NSP / MLM / LMTransformHead / PretrainingModel
├── my_datasets/
│   ├── Tokenizer.py                # Tokenizer + pad_sequence + process_cache 缓存装饰器
│   ├── BertPretrainingDataset.py   # LoadBertPretrainingDataset 预训练数据集
│   └── SingleSentenceClassification.py # LoadSingleSentenceClassification 分类数据集
├── eval/
│   ├── SentenceClassificationEval.py # 分类任务评估 (evaluate)
│   └── PretrainedEval.py             # 预训练任务评估 (accuracy + evaluate)
├── my_utils/
│   ├── log_helper.py               # 日志工具
│   └── config_helper.py            # BertConfig 配置解析
├── SentenceClassificationTrain.py  # 句子分类训练入口
├── BertPretrain.py                 # 预训练入口
├── data/                           # 训练数据
├── dict/                           # BERT 配置文件 (bert.ini)
├── cache/                          # 模型权重保存目录
└── logs/                           # 训练日志
```

## 环境要求

- Python 3.10
- PyTorch
- transformers (用于 BertTokenizer)
- jieba
- scikit-learn
- opencc
- tqdm

## 模型架构

- **Embedding**: Token + Position + Segment 三元 Embedding
- **Encoder**: 12 层 Transformer Encoder，12 头自注意力，768 维隐藏层
- **Pooler**: [CLS] token 输出经 Dense + Tanh 池化
- **预训练**: Masked LM (MLM) + Next Sentence Prediction (NSP) 双任务
- **分类**: 取 [CLS] 池化输出接 Linear 分类器

## 快速开始

### 预训练

使用宋词数据集进行 MLM + NSP 预训练：

```bash
python BertPretrain.py
```

默认配置：`epochs=10`, `batch_size=64`, `lr=4e-5`，使用 AdamW + Polynomial Decay 调度器。

### 句子分类

使用头条文本数据集进行句子分类微调：

```bash
python SentenceClassificationTrain.py
```

默认配置：`epochs=10`, `batch_size=64`, `lr=5e-5`，每 2 个 epoch 验证并保存最佳模型。

## 配置参数

BERT 模型参数在 `dict/bert.ini` 中配置，包含 Embedding、Attention、Intermediate、Output、BertEncoder 五个段落。
