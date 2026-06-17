# -*- coding: utf-8 -*-
"""
BERT-BiLSTM-Attention-CRF 命名实体识别模型训练脚本
适用于本地 GPU 训练
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from transformers import BertModel, BertTokenizer
from torchcrf import CRF
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

# ==================== 配置 ====================
class Config:
    bert_model = "/root/autodl-fs/ner_all/ner/pretrained_models/chinese-bert-wwm-ext"
    data_path = "/root/autodl-fs/ner_all/ner/data/ccir_2021_processed.json"
    model_save_dir = "/root/autodl-fs/ner_all/ner/models"
    max_len = 128
    batch_size = 64            # RTX 4090 显存充足，增大 batch size
    lstm_hidden_size = 256
    dropout_prob = 0.3
    lr = 3e-5
    epochs = 30                # 云平台训练增加 epoch
    split_ratios = [0.8, 0.1, 0.1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42

    # 早停配置
    early_stop_patience = 5    # 连续 5 个 epoch 无提升则停止
    early_stop_min_delta = 0.001  # 最小提升阈值

    # 余弦退火配置
    cosine_T_0 = 10            # 第一次重启周期（epoch 数）
    cosine_T_mult = 2          # 重启后周期倍增系数
    cosine_eta_min = 1e-7      # 最小学习率

torch.manual_seed(Config.seed)
np.random.seed(Config.seed)

# ==================== 数据处理 ====================
class NERDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, label2id, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        char_labels = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        tokens = self.tokenizer.tokenize(text)[:self.max_len - 2]
        label_ids = [self.label2id['O']] * self.max_len

        char_idx = 0
        for i in range(len(tokens)):
            token = tokens[i]
            if token == '[UNK]':
                char_idx += 1
            elif token.startswith('##'):
                token = token[2:]
                label_ids[i + 1] = label_ids[i] if i > 0 else self.label2id['O']
            else:
                if char_idx < len(char_labels):
                    label = char_labels[char_idx]
                    if label in self.label2id:
                        label_ids[i + 1] = self.label2id[label]
                char_idx += len(token)

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding.get('token_type_ids', torch.zeros_like(encoding['input_ids'])).flatten(),
            'labels': torch.tensor(label_ids, dtype=torch.long)
        }

def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 验证数据
    valid_data = []
    for item in data:
        if 'text' in item and 'labels' in item and len(item['text']) == len(item['labels']):
            valid_data.append(item)

    print(f"有效数据量: {len(valid_data)}/{len(data)}")

    # 提取文本和标签
    texts = [item['text'] for item in valid_data]
    labels = [item['labels'] for item in valid_data]

    # 构建标签词典
    all_labels = set()
    for item in valid_data:
        all_labels.update(item['labels'])

    label2id = {'O': 0}
    idx = 1
    for tag in sorted(all_labels):
        if tag != 'O':
            label2id[tag] = idx
            idx += 1
    id2label = {v: k for k, v in label2id.items()}

    return texts, labels, label2id, id2label

# ==================== 模型定义 ====================
class BERT_BiLSTM_Attention_CRF(nn.Module):
    def __init__(self, bert_model_name, num_tags, lstm_hidden_size=256, dropout_prob=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.dropout = nn.Dropout(dropout_prob)
        self.lstm = nn.LSTM(
            self.bert.config.hidden_size,
            lstm_hidden_size,
            num_layers=1,
            bidirectional=True,
            batch_first=True
        )
        self.attention = nn.Linear(2 * lstm_hidden_size, 1)
        self.classifier = nn.Linear(2 * lstm_hidden_size, num_tags)
        self.crf = CRF(num_tags, batch_first=True)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        sequence_output = self.dropout(outputs.last_hidden_state)

        lstm_out, _ = self.lstm(sequence_output)
        attn_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=-1)
        attn_out = lstm_out * attn_weights.unsqueeze(-1)
        emissions = self.classifier(attn_out)

        mask = attention_mask.bool()
        if labels is not None:
            loss = -self.crf(emissions, labels, mask=mask)
            loss = loss / input_ids.size(0)
            return loss
        else:
            tags = self.crf.decode(emissions, mask=mask)
            return tags

# ==================== 训练评估函数 ====================
def train_epoch(model, train_loader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    start_time = time.time()

    for batch_idx, batch in enumerate(train_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch.get('token_type_ids')
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        loss = model(input_ids, attention_mask, token_type_ids, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 20 == 0:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | "
                  f"Loss: {loss.item():.4f} | Time: {elapsed:.1f}s")

    return total_loss / len(train_loader)

def evaluate(model, data_loader, id2label, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch.get('token_type_ids')
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            labels = batch['labels'].to(device)

            preds = model(input_ids, attention_mask, token_type_ids)

            for i in range(len(preds)):
                pred_tags = preds[i]
                true_labels = labels[i].cpu().numpy()
                attention = attention_mask[i].cpu().numpy()

                # 跳过 [CLS] 和 [SEP]、[PAD]
                pred_seq = []
                true_seq = []
                for j in range(1, len(attention) - 1):
                    if attention[j] == 0:
                        break
                    pred_seq.append(id2label[pred_tags[j]])
                    true_seq.append(id2label[true_labels[j]])

                all_preds.append(pred_seq)
                all_labels.append(true_seq)

    f1 = f1_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)

    return f1, precision, recall, all_preds, all_labels

# ==================== 主训练流程 ====================
def main():
    print("=" * 60)
    print("BERT-BiLSTM-Attention-CRF 训练")
    print("=" * 60)
    print(f"设备: {Config.device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # 加载数据
    print(">>> 加载数据...")
    texts, labels, label2id, id2label = load_data(Config.data_path)
    num_tags = len(label2id)
    print(f"标签数量: {num_tags}")
    print(f"标签: {label2id}")
    print()

    # 加载 tokenizer
    print(">>> 加载分词器...")
    tokenizer = BertTokenizer.from_pretrained(Config.bert_model)
    print()

    # 构建数据集
    print(">>> 划分数据集...")
    dataset = NERDataset(texts, labels, tokenizer, label2id, Config.max_len)
    total = len(dataset)
    train_size = int(total * Config.split_ratios[0])
    val_size = int(total * Config.split_ratios[1])
    test_size = total - train_size - val_size
    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(Config.seed)
    )
    print(f"训练集: {len(train_set)} | 验证集: {len(val_set)} | 测试集: {len(test_set)}")
    print()

    # DataLoader
    train_loader = DataLoader(train_set, batch_size=Config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=Config.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=Config.batch_size, shuffle=False, num_workers=0)

    # 初始化模型
    print(">>> 初始化模型...")
    model = BERT_BiLSTM_Attention_CRF(
        Config.bert_model,
        num_tags,
        Config.lstm_hidden_size,
        Config.dropout_prob
    )
    model.to(Config.device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # 优化器和调度器
    optimizer = AdamW(model.parameters(), lr=Config.lr, weight_decay=0.01)
    # 余弦退火调度器
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=Config.cosine_T_0,      # 第一次重启周期
        T_mult=Config.cosine_T_mult,  # 重启后周期倍增
        eta_min=Config.cosine_eta_min  # 最小学习率
    )

    # 训练
    print("=" * 60)
    print(f">>> 开始训练，最大 {Config.epochs} 个 Epoch")
    print(f">>> 早停耐心: {Config.early_stop_patience} | 余弦退火 T_0: {Config.cosine_T_0}")
    print("=" * 60)
    best_f1 = 0
    no_improve_count = 0  # 早停计数器
    os.makedirs(Config.model_save_dir, exist_ok=True)

    for epoch in range(Config.epochs):
        print(f"\n>>> Epoch {epoch+1}/{Config.epochs}")
        print(f"  当前学习率: {optimizer.param_groups[0]['lr']:.2e}")

        train_loss = train_epoch(model, train_loader, optimizer, Config.device, epoch)
        print(f"  平均训练损失: {train_loss:.4f}")

        # 更新学习率（余弦退火）
        scheduler.step()

        f1, precision, recall, _, _ = evaluate(model, val_loader, id2label, Config.device)
        print(f"  验证集: F1={f1:.4f} | P={precision:.4f} | R={recall:.4f}")

        # 保存最佳模型 & 早停判断
        if f1 > best_f1 + Config.early_stop_min_delta:
            best_f1 = f1
            no_improve_count = 0  # 重置计数器
            save_path = os.path.join(Config.model_save_dir, "bert_bilstm_attention_crf.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'label2id': label2id,
                'id2label': id2label,
                'f1': f1,
                'config': {
                    'bert_model': Config.bert_model,
                    'num_tags': num_tags,
                    'lstm_hidden_size': Config.lstm_hidden_size,
                    'dropout_prob': Config.dropout_prob,
                    'max_len': Config.max_len
                }
            }, save_path)
            print(f"  ✓ 保存最佳模型 (F1={f1:.4f}) -> {save_path}")
        else:
            no_improve_count += 1
            print(f"  ⚠ 无提升 ({no_improve_count}/{Config.early_stop_patience})")

            # 早停判断
            if no_improve_count >= Config.early_stop_patience:
                print(f"\n>>> 早停触发！连续 {Config.early_stop_patience} 个 epoch 无提升")
                break

    # 测试集评估
    print("\n" + "=" * 60)
    print(">>> 测试集最终评估")
    print("=" * 60)
    test_f1, test_p, test_r, test_preds, test_labels = evaluate(model, test_loader, id2label, Config.device)
    print(f"测试集: F1={test_f1:.4f} | P={test_p:.4f} | R={test_r:.4f}")
    print()
    print("详细分类报告:")
    print(classification_report(test_labels, test_preds))

    print("\n训练完成！")
    print(f"最佳模型保存在: {os.path.join(Config.model_save_dir, 'bert_bilstm_attention_crf.pth')}")

if __name__ == '__main__':
    main()
