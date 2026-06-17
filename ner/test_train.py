# -*- coding: utf-8 -*-
"""快速冒烟测试：只跑 1 个 batch"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
sys.path.insert(0, r'd:\Code\ner_all\ner')

from train_local import (
    Config, NERDataset, load_data, BERT_BiLSTM_Attention_CRF
)
from torch.utils.data import DataLoader, Subset
from transformers import BertTokenizer
from torch.optim import AdamW
import torch

print(">>> 加载数据...")
texts, labels, label2id, id2label = load_data(Config.data_path)
print(f"标签: {label2id}")
print(f"数据量: {len(texts)}")

print("\n>>> 加载分词器...")
tokenizer = BertTokenizer.from_pretrained(Config.bert_model)

print("\n>>> 加载模型...")
device = Config.device
model = BERT_BiLSTM_Attention_CRF(Config.bert_model, len(label2id))
model.to(device)
print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

print("\n>>> 测试 1 个 batch...")
dataset = NERDataset(texts[:8], labels[:8], tokenizer, label2id, Config.max_len)
loader = DataLoader(dataset, batch_size=4, shuffle=False)

optimizer = AdamW(model.parameters(), lr=Config.lr)
model.train()

for i, batch in enumerate(loader):
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    token_type_ids = batch.get('token_type_ids')
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)
    labels_batch = batch['labels'].to(device)

    loss = model(input_ids, attention_mask, token_type_ids, labels_batch)
    print(f"  Batch {i+1}: Loss = {loss.item():.4f}")

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

print("\n>>> 测试推理...")
model.eval()
with torch.no_grad():
    batch = next(iter(loader))
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    token_type_ids = batch.get('token_type_ids')
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)

    preds = model(input_ids, attention_mask, token_type_ids)
    print(f"  预测标签数: {len(preds[0])}")
    print(f"  预测样例 (前 10 个 token): {[id2label[p] for p in preds[0][:10]]}")

print("\n✓ 冒烟测试通过！可以开始正式训练。")
