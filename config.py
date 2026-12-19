"""统一管理项目参数，其他文件直接导入使用。"""
from pathlib import Path
import torch

# 项目所在目录，避免从不同工作目录运行时找不到文件
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'dataset' / 'raw'
OUTPUT_DIR = ROOT / 'outputs'
MODEL_PATH = OUTPUT_DIR / 'best_model.pth'

# ImageFolder 按文件夹字母顺序分配标签 0~5
CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
CLASS_NAMES = {
    'cardboard': '纸板', 'glass': '玻璃', 'metal': '金属',
    'paper': '纸张', 'plastic': '塑料', 'trash': '其他垃圾'
}

IMAGE_SIZE = 128       # 图片宽和高
BATCH_SIZE = 32        # 每批图片数量
EPOCHS = 30            # 完整遍历训练集的次数
LEARNING_RATE = 0.001  # 参数更新步长
SEED = 42              # 随机种子
MEAN = (0.5, 0.5, 0.5) # RGB 三通道归一化均值
STD = (0.5, 0.5, 0.5)  # RGB 三通道归一化标准差

# 优先使用 NVIDIA GPU，其次 Apple GPU，最后 CPU
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')
