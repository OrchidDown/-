"""检查数据"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json

data_path = r'd:\Code\ner_all\ner\data\ccir_2021_processed.json'
print(f'文件存在: {os.path.exists(data_path)}')
print(f'文件大小: {os.path.getsize(data_path) / 1024 / 1024:.2f} MB')

with open(data_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f'总条数: {len(data)}')
print(f'第一条样例:')
if len(data) > 0:
    item = data[0]
    print(json.dumps(item, ensure_ascii=False, indent=2)[:500])
