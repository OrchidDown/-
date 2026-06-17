import json

with open(r'd:\Code\ner_all\ner\data\ccir_2021_processed.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

for i in range(3):
    item = data[i]
    text = item['text']
    labels = item['labels']
    print(f"=== 样例 {i+1} ===")
    print(f"文本: {text}")
    print(f"文本长度: {len(text)}")
    print(f"标签数量: {len(labels)}")
    print(f"标签: {labels}")
    print()
    
    print("字符-标签对应:")
    for char, label in zip(text, labels):
        if label != 'O':
            print(f"  '{char}' -> {label}")
    print()
