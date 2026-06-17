# -*- coding: utf-8 -*-
"""
数据处理模块：文本清洗、格式验证、导出生成
"""

import re
import os
import json
import csv
import io
from datetime import datetime


class TextProcessor:
    """文本预处理"""

    # 非 UTF-8 检测模式
    INVALID_CHARS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')

    # HTML 标签
    HTML_TAGS = re.compile(r'<[^>]+>')

    # 特殊控制字符
    CONTROL_CHARS = re.compile(r'[\x00-\x1f\x7f-\x9f]')

    @classmethod
    def clean_text(cls, text):
        """清洗文本，移除无效字符"""
        if not text:
            return ""

        # 强制 UTF-8
        try:
            text = text.encode('utf-8', errors='ignore').decode('utf-8')
        except Exception:
            text = str(text)

        # 移除控制字符
        text = cls.CONTROL_CHARS.sub('', text)

        # 移除 HTML 标签
        text = cls.HTML_TAGS.sub('', text)

        # 标准化空白字符
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    @classmethod
    def detect_invalid_chars(cls, text):
        """检测无效字符，返回位置列表"""
        invalid_positions = []
        for i, char in enumerate(text):
            if cls.INVALID_CHARS.match(char):
                invalid_positions.append(i)
        return invalid_positions

    @classmethod
    def split_sentences(cls, text):
        """按句子分割文本"""
        # 使用标点和换行符分割
        sentences = re.split(r'([。！？\n]+)', text)
        result = []
        for i in range(0, len(sentences) - 1, 2):
            sent = sentences[i] + sentences[i + 1]
            if sent.strip():
                result.append(sent.strip())
        if len(sentences) % 2 == 1 and sentences[-1].strip():
            result.append(sentences[-1].strip())
        return result

    @classmethod
    def read_file(cls, filepath, max_size_mb=50):
        """读取文件内容"""
        max_size = max_size_mb * 1024 * 1024

        if os.path.getsize(filepath) > max_size:
            raise ValueError(f"文件大小超过 {max_size_mb}MB 限制")

        # 检测编码
        encoding = cls._detect_encoding(filepath)

        with open(filepath, 'r', encoding=encoding, errors='ignore') as f:
            content = f.read()

        return content

    @classmethod
    def _detect_encoding(cls, filepath):
        """简单编码检测"""
        # 尝试不同编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16']

        for enc in encodings:
            try:
                with open(filepath, 'r', encoding=enc) as f:
                    f.read(1024)
                return enc
            except UnicodeDecodeError:
                continue

        return 'utf-8'


class ResultExporter:
    """结果导出器"""

    @staticmethod
    def to_json(ner_result, pretty=True):
        """导出为 JSON 格式"""
        output = {
            "timestamp": datetime.now().isoformat(),
            "text": ner_result["text"],
            "entity_count": len(ner_result["entities"]),
            "entities": ner_result["entities"],
            "statistics": ResultExporter._calc_statistics(ner_result["entities"])
        }

        indent = 2 if pretty else None
        return json.dumps(output, ensure_ascii=False, indent=indent)

    @staticmethod
    def to_csv(ner_result):
        """导出为 CSV 格式"""
        output = io.StringIO()
        writer = csv.writer(output)

        # 表头
        writer.writerow(['序号', '实体文本', '实体类型', '起始位置', '结束位置', '类型中文名'])

        for i, entity in enumerate(ner_result["entities"], 1):
            entity_type = entity.get("type", "UNKNOWN")
            writer.writerow([
                i,
                entity["text"],
                entity_type,
                entity.get("start", 0),
                entity.get("end", 0),
                ResultExporter._get_type_name(entity_type)
            ])

        return output.getvalue()

    @staticmethod
    def to_text(ner_result):
        """导出为带标注的文本格式"""
        text = ner_result["text"]
        entities = ner_result["entities"]

        # 按起始位置排序
        entities = sorted(entities, key=lambda x: x.get("start", 0))

        result_parts = []
        last_end = 0

        for entity in entities:
            start = entity.get("start", 0)
            end = entity.get("end", 0)
            entity_type = entity.get("type", "UNKNOWN")

            # 添加实体前的文本
            result_parts.append(text[last_end:start])

            # 添加带标注的实体
            type_abbr = entity_type[:3].upper()
            result_parts.append(f"<{type_abbr}>{entity['text']}</{type_abbr}>")

            last_end = end

        # 添加剩余文本
        result_parts.append(text[last_end:])

        return ''.join(result_parts)

    @staticmethod
    def _calc_statistics(entities):
        """计算实体统计"""
        stats = {}
        for entity in entities:
            entity_type = entity.get("type", "UNKNOWN")
            stats[entity_type] = stats.get(entity_type, 0) + 1

        return {
            "total": len(entities),
            "by_type": stats,
            "type_names": {t: ResultExporter._get_type_name(t) for t in stats.keys()}
        }

    @staticmethod
    def _get_type_name(entity_type):
        """获取实体类型中文名"""
        type_map = {
            "PER": "人名",
            "ORG": "组织",
            "LOC": "地点",
            "GPE": "地理政治实体",
            "UNKNOWN": "未知"
        }
        return type_map.get(entity_type, entity_type)


class FileParser:
    """文件解析器"""

    SUPPORTED_EXTENSIONS = {'.txt', '.csv'}

    @classmethod
    def parse(cls, filepath):
        """解析文件，返回文本列表"""
        ext = os.path.splitext(filepath)[1].lower()

        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件格式: {ext}，仅支持 {cls.SUPPORTED_EXTENSIONS}")

        if ext == '.txt':
            return cls._parse_txt(filepath)
        elif ext == '.csv':
            return cls._parse_csv(filepath)

    @classmethod
    def _parse_txt(cls, filepath):
        """解析 TXT 文件"""
        content = TextProcessor.read_file(filepath)

        # 按段落分割
        paragraphs = re.split(r'\n\s*\n', content)

        # 过滤空段落
        return [p.strip() for p in paragraphs if p.strip()]

    @classmethod
    def _parse_csv(cls, filepath):
        """解析 CSV 文件"""
        content = TextProcessor.read_file(filepath)

        lines = content.split('\n')
        result = []

        try:
            reader = csv.reader(lines)
            for row in reader:
                # 取第一列或整行作为文本
                if row:
                    text = row[0] if row else ''
                    if text.strip():
                        result.append(text.strip())
        except Exception:
            # CSV 解析失败，按行处理
            for line in lines:
                if line.strip():
                    result.append(line.strip())

        return result
