# 基于命名实体识别的关键信息抽取系统

> **Chinese Named Entity Recognition based Key Information Extraction System**
>
> BERT + BiLSTM + Attention + CRF 多层级联合架构

![Python](https://img.shields.io/badge/Python-3.8-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-orange) ![License](https://img.shields.io/badge/License-MIT-green)

---

## 📖 项目简介

在信息爆炸时代，互联网中 80% 的信息以文本形式存在，其中蕴含大量有价值的实体信息。传统的人工标注与规则驱动方法效率低下、泛化能力差、成本高昂，且在实体边界模糊、语义歧义等场景中表现欠佳。

本项目实现了一个**基于命名实体识别（NER）的关键信息抽取系统**，采用 **BERT + BiLSTM + Attention + CRF** 四层联合深度学习架构，结合动态采样、类别权重调整等策略，在 CCIR-2021 中文信息抽取数据集上取得了 **0.98** 的整体准确率，并基于 Flask 框架构建了轻量化的前后端分离 Web 应用。

### 🎯 核心特性

- **🤖 多层级联合模型**：BERT 编码 → BiLSTM 序列建模 → 注意力机制聚焦 → CRF 全局解码
- **⚖️ 数据平衡策略**：针对标签分布不均，采用过采样、欠采样与类别权重补偿
- **🌐 Web 可视化交互**：基于 Flask 前后端分离，支持文本输入、实体高亮、统计图与结果导出
- **🎯 高精度识别**：整体准确率 0.98，低频实体（B-ORG/B-LOC）召回率提升超过 60%
- **📚 完整训练流程**：包含主模型与多种基线模型的消融对比实验

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                  中文命名实体识别系统                          │
├─────────────────────────────────────────────────────────────┤
│  输入层  │  中文文本 → Tokenizer → [CLS] 文本 [SEP]            │
├──────────┼──────────────────────────────────────────────────┤
│  编码层  │  BERT (chinese-bert-wwm-ext) → 768 维动态向量        │
├──────────┼──────────────────────────────────────────────────┤
│  序列层  │  BiLSTM → 双向 256 维隐状态拼接 (512 维)              │
├──────────┼──────────────────────────────────────────────────┤
│  优化层  │  Attention → 动态上下文权重计算 → 关键特征聚焦         │
├──────────┼──────────────────────────────────────────────────┤
│  解码层  │  CRF → 维特比算法 → 全局最优标签序列 (BIO)            │
├──────────┼──────────────────────────────────────────────────┤
│  输出层  │  实体识别结果 (PER/ORG/LOC/GPE)                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 📂 项目结构

```
ner_all/
├── README.md                    # 中文项目说明
├── README_EN.md                 # 英文项目说明
├── environment.yaml             # Conda 环境配置
└── ner/                         # 项目核心代码目录
    ├── BERT_BiLSTM_Attention_CRF_Training.ipynb  # 主模型训练 Notebook
    ├── Baseline_Models_Training.ipynb            # 基线模型消融实验
    │
    ├── data/                    # 预处理后数据
    │   └── ccir_2021_processed.json
    │
    ├── datasets/                # 原始数据集
    │   └── CCIR_2021/
    │       ├── train.txt
    │       ├── test.txt
    │       ├── label_names.txt
    │       └── ccfbdci.json
    │
    ├── models/                  # 训练好的模型权重
    │   ├── bert_bilstm_attention.pth
    │   └── bert_bilstm_attention_crf.pth
    │
    ├── pretrained_models/       # 预训练 BERT 模型
    │   ├── chinese-bert-wwm-ext/        # 主模型使用 (哈工大)
    │   └── chinese_wwm_L-12_H-768_A-12/  # 基线实验使用
    │
    └── logs/                    # TensorBoard 训练日志
        └── bert_bilstm_attention_crf/
```

---

## 🔧 环境配置

### 硬件要求
- GPU：NVIDIA CUDA 11.8+（推荐 8GB 以上显存）
- 内存：16GB 及以上
- 硬盘：10GB 可用空间（含预训练模型）

### 软件依赖
- Python 3.8
- PyTorch 2.4.1
- Transformers 4.46.3
- pytorch-crf 0.7.2
- scikit-learn 1.3.2
- Flask 3.0.3

### 一键安装
```bash
# 创建并激活 conda 环境
conda env create -f environment.yaml
conda activate nlp

# 启动 Jupyter Notebook
jupyter notebook
```

---

## 🚀 快速开始

### 1. 训练主模型
打开 `ner/BERT_BiLSTM_Attention_CRF_Training.ipynb`，按顺序执行所有 Cell：
- 数据加载与预处理
- 模型定义（BERT、BERT-CRF、BERT-BiLSTM-CRF、BERT-BiLSTM-Attention-CRF）
- 模型训练与早停
- 评估指标计算（Precision / Recall / F1 / 宏平均 / 微平均）
- 模型保存到 `models/` 目录

### 2. 基线消融实验
打开 `ner/Baseline_Models_Training.ipynb` 进行对比实验。

### 3. 启动 Web 服务
```bash
cd ner
python app.py
# 浏览器访问 http://localhost:5000
```

---

## 📊 实体标签体系

采用 **BIO 标注模式**，共 9 类标签：

| 标签 | 含义 | 示例 |
|:----:|:----|:----|
| `O` | 非实体 | - |
| `B-PER` | 人名起始 | 刘 / 德 / 华 |
| `I-PER` | 人名内部 |  |
| `B-ORG` | 组织名起始 | 华 / 为 |
| `I-ORG` | 组织名内部 |  |
| `B-LOC` | 地名起始 | 长江 / 大桥 |
| `I-LOC` | 地名内部 |  |
| `B-GPE` | 地理政治实体起始 | 重 / 庆 / 市 |
| `I-GPE` | 地理政治实体内部 |  |

---

## 📈 实验结果

| 评价指标 | 本项目模型 | 基线模型 (Char+BiLSTM+CRF) |
|:--------|:--------:|:------------------------:|
| **整体准确率 (Accuracy)** | **0.98** | 0.95 |
| **宏平均 (Macro-F1)** | **0.93** | 0.78 |
| **微平均 (Micro-F1)** | **0.98** | - |
| PER 类别 F1 | 0.96 | - |
| ORG 类别 F1 | 0.96 | - |
| LOC 类别 F1 | 0.93 | - |

> 本模型在低频实体识别场景中表现尤为突出：B-ORG 召回率从 0.58 提升至 **0.90**，B-LOC 召回率从 0.56 提升至 **0.94**，相对提升均超过 60%。

---

## 🧠 模型设计详解

### 1️⃣ 底层特征提取层 - BERT
使用哈工大 `chinese-bert-wwm-ext`（基于全词掩码策略优化的中文 BERT 模型），将每个汉字编码为 768 维动态语义向量，保留 [CLS] 与 [SEP] 标记。

### 2️⃣ 序列特征提取层 - BiLSTM
- 双向 LSTM 隐藏层维度 256
- 前向 + 后向拼接为 512 维
- 捕捉上下文长距离依赖关系

### 3️⃣ 加权特征优化层 - Attention
- Q、K、V 维度均为 64
- 通过点积计算全局关联权重
- 解决实体边界模糊问题（如"南京市长江大桥"的层次切分）

### 4️⃣ 特征解码层 - CRF
- 全局最优标签序列搜索（维特比算法）
- 学习标签转移约束（如 B-PER 后通常接 I-PER）
- 提升序列标注的整体一致性

---

## 🎓 训练配置

| 超参数 | 取值 |
|:------|:----|
| 优化器 | AdamW |
| 初始学习率 | 5e-5 |
| 权重衰减 | 0.01 |
| 学习率调度 | 余弦退火 (Cosine Annealing) |
| 最小学习率 | 1e-6 |
| Batch Size | 32 |
| 序列最大长度 | 128 |
| 梯度裁剪阈值 | 1.0 |
| 早停耐心值 | 3 |
| 损失函数 | 交叉熵 + 类别权重 |

---

## 📚 数据集

**CCIR-2021**：由中国计算机学会信息检索会议（CCIR）联合阿里巴巴达摩院等机构于 2021 年发布的中文命名实体识别基准数据集。

- 训练集 / 验证集 / 测试集 = 6 : 2 : 2
- 总样本数：11,808 条
- 涉及领域：财经房产、家居、教育、科技、时尚、时政、游戏、娱乐、体育
- 采用 BIO 标注体系

---

## 🛠️ 技术栈

| 类别 | 工具 |
|:----|:----|
| 编程语言 | Python 3.8 |
| 深度学习框架 | PyTorch 2.4.1 |
| 预训练模型 | Transformers 4.46.3, chinese-bert-wwm-ext |
| 序列标注 | pytorch-crf 0.7.2 |
| 数据处理 | scikit-learn, NumPy, Pandas |
| Web 框架 | Flask 3.0.3 |
| 可视化 | TensorBoard, Matplotlib |
| 开发环境 | Jupyter Notebook |

---

## 📄 许可证

本项目采用 MIT 许可证开源。
