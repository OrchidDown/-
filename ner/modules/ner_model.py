# -*- coding: utf-8 -*-
"""
NER 模型加载与推理模块
"""

import os
import torch
import json
from transformers import BertModel, BertTokenizer
from torchcrf import CRF
import torch.nn as nn

# 标签映射
LABEL2ID = {
    "O": 0, "B-PER": 1, "I-PER": 2, "B-ORG": 3,
    "I-ORG": 4, "B-LOC": 5, "I-LOC": 6, "B-GPE": 7, "I-GPE": 8
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# 实体类型中文名称
ENTITY_NAMES = {
    "PER": "人名",
    "ORG": "组织",
    "LOC": "地点",
    "GPE": "地理政治实体"
}


class BertBiLSTMAttentionCRF(nn.Module):
    """BERT + BiLSTM + Attention + CRF 模型"""

    def __init__(self, bert_path, class_weights=None):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_path)
        self.lstm = nn.LSTM(768, 256, bidirectional=True, batch_first=False)
        self.attention = nn.Sequential(
            nn.Linear(512, 256),
            nn.Tanh(),
            nn.Linear(256, 1, bias=False)
        )
        self.classifier = nn.Linear(512, len(LABEL2ID))
        self.crf = CRF(len(LABEL2ID))
        self.class_weights = class_weights

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        sequence = outputs.last_hidden_state.permute(1, 0, 2)

        lstm_out, _ = self.lstm(sequence)

        attn_weights = self.attention(lstm_out).squeeze(-1)
        attn_weights = attn_weights.masked_fill(attention_mask.permute(1, 0) == 0, float('-inf'))
        attn_weights = torch.softmax(attn_weights, dim=0)
        attn_weights = attn_weights.unsqueeze(-1)

        context = torch.sum(attn_weights * lstm_out, dim=0)

        emissions = self.classifier(lstm_out.permute(1, 0, 2))
        emissions = emissions.permute(1, 0, 2)

        if self.class_weights is not None:
            emissions = emissions * self.class_weights.unsqueeze(0).unsqueeze(1)

        if labels is not None:
            mask = attention_mask.bool().permute(1, 0)
            labels = labels.permute(1, 0)
            loss = -self.crf(emissions, labels, mask=mask).mean()
            return loss, emissions.permute(1, 0, 2)
        return emissions.permute(1, 0, 2)


class NERModel:
    """NER 推理模型封装"""

    def __init__(self, model_path=None, bert_path=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.model_path = model_path
        self.bert_path = bert_path

    def load(self, model_path=None, bert_path=None):
        """加载模型和分词器"""
        model_path = model_path or self.model_path
        bert_path = bert_path or self.bert_path

        if bert_path is None:
            # 默认使用预训练模型路径
            bert_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "pretrained_models", "chinese-bert-wwm-ext"
            )

        if model_path is None:
            # 默认使用主模型路径
            model_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "models", "bert_bilstm_attention_crf.pth"
            )

        self.tokenizer = BertTokenizer.from_pretrained(bert_path)
        self.model = BertBiLSTMAttentionCRF(bert_path)
        self.model.to(self.device)
        self.model.eval()

        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state_dict, strict=False)
            print(f"模型已从 {model_path} 加载")
        else:
            print(f"警告: 模型文件 {model_path} 不存在，使用未训练模型")

        return self

    def predict(self, text, max_length=128):
        """对单条文本进行 NER 预测"""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("模型未加载，请先调用 load() 方法")

        encoding = self.tokenizer(
            text,
            padding='max_length',
            max_length=max_length,
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        with torch.no_grad():
            emissions = self.model(input_ids, attention_mask)
            emissions = emissions.permute(1, 0, 2)
            mask = attention_mask.bool().permute(1, 0)
            tags = self.model.crf.decode(emissions, mask=mask)

        tokens = self.tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
        labels = [ID2LABEL.get(t, "O") for t in tags[0]]

        entities = self._extract_entities(text, tokens, labels)

        return {
            "text": text,
            "entities": entities,
            "labels": labels[1:len(text) + 1] if len(labels) > len(text) else labels
        }

    def _extract_entities(self, text, tokens, labels):
        """从预测标签中提取实体"""
        entities = []
        current_entity = None
        current_type = None
        current_start = None

        char_idx = 0
        for i, (token, label) in enumerate(zip(tokens, labels)):
            # 跳过特殊 token
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue

            # 处理中文 BERT 的 sub-token（每个汉字单独成 token）
            if token.startswith('##'):
                char = token[2:]
            else:
                char = token

            if label.startswith('B-'):
                # 保存前一个实体
                if current_entity is not None:
                    entities.append({
                        "text": current_entity,
                        "type": current_type,
                        "start": current_start,
                        "end": char_idx
                    })
                # 开始新实体
                current_type = label[2:]
                current_entity = char
                current_start = char_idx
            elif label.startswith('I-') and current_type == label[2:]:
                # 继续当前实体
                current_entity += char
            else:
                # 结束当前实体
                if current_entity is not None:
                    entities.append({
                        "text": current_entity,
                        "type": current_type,
                        "start": current_start,
                        "end": char_idx
                    })
                    current_entity = None
                    current_type = None
                    current_start = None

            char_idx += 1 if char and not char.startswith('##') else 0

        # 处理最后一个实体
        if current_entity is not None:
            entities.append({
                "text": current_entity,
                "type": current_type,
                "start": current_start,
                "end": char_idx
            })

        return entities

    def predict_batch(self, texts, max_length=128):
        """批量预测"""
        return [self.predict(text, max_length) for text in texts]


# 全局单例
_global_model = None


def get_model():
    """获取全局模型实例（单例）"""
    global _global_model
    if _global_model is None:
        _global_model = NERModel().load()
    return _global_model
