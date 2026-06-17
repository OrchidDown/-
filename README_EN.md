# Chinese Named Entity Recognition based Key Information Extraction System

> **基于命名实体识别的关键信息抽取系统**
>
> BERT + BiLSTM + Attention + CRF Multi-level Joint Architecture

![Python](https://img.shields.io/badge/Python-3.8-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-orange) ![License](https://img.shields.io/badge/License-MIT-green)

[中文文档](./README.md) | English Documentation

---

## 📖 Introduction

In the era of information explosion, **80% of internet information** exists in textual form, containing abundant valuable entity information. Traditional manual annotation and rule-driven methods suffer from low efficiency, poor generalization, high cost, and perform especially poorly on tasks involving ambiguous entity boundaries and semantic ambiguity.

This project implements a **Key Information Extraction System based on Named Entity Recognition (NER)**, adopting a **BERT + BiLSTM + Attention + CRF** four-layer joint deep learning architecture. Combined with dynamic sampling and class weight adjustment strategies, the system achieves an overall accuracy of **0.98** on the CCIR-2021 Chinese information extraction dataset, and a lightweight front-end/back-end separated Web application is built based on the Flask framework.

### 🎯 Key Features

- **🤖 Multi-level Joint Model**: BERT Encoding → BiLSTM Sequence Modeling → Attention Mechanism → CRF Global Decoding
- **⚖️ Data Balancing Strategy**: Oversampling, undersampling, and class weight compensation for label imbalance
- **🌐 Web Visual Interaction**: Flask-based front-end/back-end separation, supporting text input, entity highlighting, statistical charts and result export
- **🎯 High-precision Recognition**: Overall accuracy 0.98, with over 60% improvement in low-frequency entity (B-ORG/B-LOC) recall
- **📚 Complete Training Pipeline**: Includes ablation studies comparing the main model with multiple baseline models

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│            Chinese Named Entity Recognition System             │
├─────────────────────────────────────────────────────────────┤
│  Input Layer  │  Chinese Text → Tokenizer → [CLS] text [SEP] │
├───────────────┼──────────────────────────────────────────────┤
│  Encoding     │  BERT (chinese-bert-wwm-ext) → 768-dim       │
│  Layer        │  dynamic semantic vectors                     │
├───────────────┼──────────────────────────────────────────────┤
│  Sequence     │  BiLSTM → 256-dim hidden states (×2),       │
│  Layer        │  concatenated to 512-dim                      │
├───────────────┼──────────────────────────────────────────────┤
│  Optimization │  Attention → Dynamic context weights →       │
│  Layer        │  Key feature focusing                         │
├───────────────┼──────────────────────────────────────────────┤
│  Decoding     │  CRF → Viterbi Algorithm → Globally          │
│  Layer        │  optimal label sequence (BIO)               │
├───────────────┼──────────────────────────────────────────────┤
│  Output       │  Entity recognition results                  │
│  Layer        │  (PER / ORG / LOC / GPE)                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
ner_all/
├── README.md                    # Chinese Documentation
├── README_EN.md                 # English Documentation
├── environment.yaml             # Conda Environment Configuration
└── ner/                         # Project Source Code
    ├── BERT_BiLSTM_Attention_CRF_Training.ipynb  # Main Model Training
    ├── Baseline_Models_Training.ipynb            # Baseline Ablation Studies
    │
    ├── data/                    # Preprocessed Data
    │   └── ccir_2021_processed.json
    │
    ├── datasets/                # Raw Dataset
    │   └── CCIR_2021/
    │       ├── train.txt
    │       ├── test.txt
    │       ├── label_names.txt
    │       └── ccfbdci.json
    │
    ├── models/                  # Trained Model Weights
    │   ├── bert_bilstm_attention.pth
    │   └── bert_bilstm_attention_crf.pth
    │
    ├── pretrained_models/       # Pretrained BERT Models
    │   ├── chinese-bert-wwm-ext/        # Main model (HIT)
    │   └── chinese_wwm_L-12_H-768_A-12/  # Baseline experiment
    │
    └── logs/                    # TensorBoard Training Logs
        └── bert_bilstm_attention_crf/
```

---

## 🔧 Environment Setup

### Hardware Requirements
- **GPU**: NVIDIA CUDA 11.8+ (8GB+ VRAM recommended)
- **Memory**: 16GB+
- **Disk**: 10GB free space (including pretrained models)

### Software Dependencies
- Python 3.8
- PyTorch 2.4.1
- Transformers 4.46.3
- pytorch-crf 0.7.2
- scikit-learn 1.3.2
- Flask 3.0.3

### One-Click Installation
```bash
# Create and activate conda environment
conda env create -f environment.yaml
conda activate nlp

# Launch Jupyter Notebook
jupyter notebook
```

---

## 🚀 Quick Start

### 1. Train the Main Model
Open `ner/BERT_BiLSTM_Attention_CRF_Training.ipynb` and execute all cells in order:
- Data loading & preprocessing
- Model definition (BERT, BERT-CRF, BERT-BiLSTM-CRF, BERT-BiLSTM-Attention-CRF)
- Model training with early stopping
- Evaluation metrics (Precision / Recall / F1 / Macro / Micro)
- Model saving to `models/` directory

### 2. Baseline Ablation Studies
Open `ner/Baseline_Models_Training.ipynb` for comparison experiments.

### 3. Launch the Web Service
```bash
cd ner
python app.py
# Open http://localhost:5000 in your browser
```

---

## 📊 Entity Label Schema

We adopt the **BIO tagging scheme** with 9 labels:

| Label | Meaning | Example |
|:-----:|:--------|:--------|
| `O` | Non-entity | - |
| `B-PER` | Person (Begin) | 刘 / 德 / 华 |
| `I-PER` | Person (Inside) |  |
| `B-ORG` | Organization (Begin) | 华 / 为 |
| `I-ORG` | Organization (Inside) |  |
| `B-LOC` | Location (Begin) | 长江 / 大桥 |
| `I-LOC` | Location (Inside) |  |
| `B-GPE` | Geo-Political Entity (Begin) | 重 / 庆 / 市 |
| `I-GPE` | Geo-Political Entity (Inside) |  |

---

## 📈 Experimental Results

| Evaluation Metric | Our Model | Baseline (Char+BiLSTM+CRF) |
|:-----------------:|:---------:|:--------------------------:|
| **Overall Accuracy** | **0.98** | 0.95 |
| **Macro-F1** | **0.93** | 0.78 |
| **Micro-F1** | **0.98** | - |
| PER Class F1 | 0.96 | - |
| ORG Class F1 | 0.96 | - |
| LOC Class F1 | 0.93 | - |

> The model performs exceptionally well on low-frequency entity recognition: the B-ORG recall rate has been improved from 0.58 to **0.90**, and B-LOC recall rate from 0.56 to **0.94**, both with relative improvements of more than 60%.

---

## 🧠 Model Design Details

### 1️⃣ Bottom Feature Extraction Layer — BERT
We use the `chinese-bert-wwm-ext` model from HIT (Harbin Institute of Technology), which is optimized for Chinese via the Whole Word Masking strategy. Each Chinese character is encoded into a 768-dimensional dynamic semantic vector, with [CLS] and [SEP] tokens preserved.

### 2️⃣ Sequence Feature Extraction Layer — BiLSTM
- Bidirectional LSTM with 256-dim hidden states
- Concatenated forward + backward outputs to 512-dim
- Captures long-range contextual dependencies

### 3️⃣ Weighted Feature Optimization Layer — Attention
- Q, K, V each with 64 dimensions
- Computes global attention weights via dot product
- Solves entity boundary ambiguity (e.g., hierarchical segmentation of "南京市长江大桥")

### 4️⃣ Feature Decoding Layer — CRF
- Global optimal label sequence search (Viterbi Algorithm)
- Learns label transition constraints (e.g., B-PER is usually followed by I-PER)
- Improves overall consistency of sequence labeling

---

## 🎓 Training Configuration

| Hyperparameter | Value |
|:--------------|:------|
| Optimizer | AdamW |
| Initial Learning Rate | 5e-5 |
| Weight Decay | 0.01 |
| LR Scheduler | Cosine Annealing |
| Minimum LR | 1e-6 |
| Batch Size | 32 |
| Max Sequence Length | 128 |
| Gradient Clipping | 1.0 |
| Early Stopping Patience | 3 |
| Loss Function | Cross-Entropy + Class Weights |

---

## 📚 Dataset

**CCIR-2021**: A Chinese Named Entity Recognition benchmark dataset released in 2021 by the China Computer Federation Information Retrieval Conference (CCIR) in collaboration with Alibaba DAMO Academy.

- Train / Validation / Test = 6 : 2 : 2
- Total samples: 11,808
- Domains: Finance & Real Estate, Home & Living, Education, Technology, Fashion, Politics, Gaming, Entertainment, Sports
- Labeling: BIO scheme

---

## 🛠️ Tech Stack

| Category | Tools |
|:---------|:------|
| Language | Python 3.8 |
| Deep Learning Framework | PyTorch 2.4.1 |
| Pretrained Models | Transformers 4.46.3, chinese-bert-wwm-ext |
| Sequence Labeling | pytorch-crf 0.7.2 |
| Data Processing | scikit-learn, NumPy, Pandas |
| Web Framework | Flask 3.0.3 |
| Visualization | TensorBoard, Matplotlib |
| IDE | Jupyter Notebook |

---

## 📄 License

This project is open-source under the MIT License.
