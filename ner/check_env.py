"""环境检查脚本"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import transformers
from torchcrf import CRF

print('=' * 50)
print('环境信息')
print('=' * 50)
print(f'Python: {os.sys.version.split()[0]}')
print(f'torch: {torch.__version__}')
print(f'transformers: {transformers.__version__}')
print(f'torchcrf: OK')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'CUDA version: {torch.version.cuda}')
print('=' * 50)
