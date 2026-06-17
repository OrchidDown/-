import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
sys.path.insert(0, r'd:\Code\ner_all\ner')

from train_local import NERDataset, load_data, BERT_BiLSTM_Attention_CRF
from transformers import BertTokenizer
from torch.utils.data import DataLoader
import torch

Config_local = type('Config', (), {
    'bert_model': r"d:\Code\ner_all\ner\pretrained_models\chinese-bert-wwm-ext",
    'data_path': r"d:\Code\ner_all\ner\data\ccir_2021_processed.json",
    'max_len': 128,
    'device': torch.device("cuda" if torch.cuda.is_available() else "cpu")
})

print(">>> 加载数据...")
texts, labels, label2id, id2label = load_data(Config_local.data_path)

print(">>> 加载分词器...")
tokenizer = BertTokenizer.from_pretrained(Config_local.bert_model)

print(">>> 检查 tokenization...")
sample_text = texts[0]
sample_labels = labels[0]
print(f"原始文本: {sample_text}")
print(f"字符数: {len(sample_text)}")
print(f"标签数: {len(sample_labels)}")

tokens = tokenizer.tokenize(sample_text)
print(f"Token数: {len(tokens)}")
print(f"Tokens: {tokens}")

print("\n>>> 字符-Token对齐检查:")
char_idx = 0
for i, token in enumerate(tokens):
    char_count = len(token) if not token.startswith('##') else len(token[2:])
    print(f"  Token[{i}]: '{token}' -> 字符范围: {char_idx}-{char_idx+char_count}")
    char_idx += char_count

print(f"\n>>> 创建 Dataset 测试...")
dataset = NERDataset(texts[:2], labels[:2], tokenizer, label2id, Config_local.max_len)
loader = DataLoader(dataset, batch_size=2, shuffle=False)

print("\n>>> 检查 batch 数据:")
for batch in loader:
    input_ids = batch['input_ids']
    attention_mask = batch['attention_mask']
    labels_batch = batch['labels']
    
    print(f"input_ids shape: {input_ids.shape}")
    print(f"attention_mask shape: {attention_mask.shape}")
    print(f"labels shape: {labels_batch.shape}")
    
    print("\n第一个样本:")
    tokens_decoded = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    print(f"Tokens: {tokens_decoded[:20]}...")
    print(f"Labels: {[id2label[l.item()] for l in labels_batch[0]][:20]}...")
    
    # 检查非 O 标签位置
    non_o_positions = [i for i, l in enumerate(labels_batch[0]) if l.item() != 0]
    print(f"非 O 标签位置: {non_o_positions[:10]}")
    for pos in non_o_positions[:5]:
        print(f"  位置 {pos}: Token='{tokens_decoded[pos]}', Label={id2label[labels_batch[0][pos].item()]}")

print("\n>>> 模型前向传播测试...")
device = Config_local.device
model = BERT_BiLSTM_Attention_CRF(Config_local.bert_model, len(label2id))
model.to(device)
model.eval()

with torch.no_grad():
    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels_batch = batch['labels'].to(device)
        
        # 测试 loss
        loss = model(input_ids, attention_mask, labels=labels_batch)
        print(f"Loss: {loss.item()}")
        
        # 测试推理
        preds = model(input_ids, attention_mask)
        print(f"预测序列长度: {len(preds[0])}")
        print(f"第一个样本预测标签: {[id2label[p] for p in preds[0]][:20]}")
        break

print("\n>>> 检查 CRF mask...")
mask = attention_mask[0].bool()
print(f"mask shape: {mask.shape}")
print(f"mask[:20]: {mask[:20].tolist()}")
