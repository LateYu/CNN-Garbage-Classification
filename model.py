"""自定义 CNN：四个卷积模块提取特征，全连接层完成分类。"""
import torch
import torch.nn as nn
from config import CLASSES, IMAGE_SIZE

class CNN(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            # 模块1：[N, 3, 128, 128] -> [N, 32, 64, 64]
            nn.Conv2d(3, 32, 3, padding=1), # 卷积提取局部特征
            nn.BatchNorm2d(32),            # 归一化特征，稳定训练
            nn.ReLU(),                     # 引入非线性
            nn.MaxPool2d(2),               # 宽高减半
            # 模块2：[N, 32, 64, 64] -> [N, 64, 32, 32]
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 模块3：[N, 64, 32, 32] -> [N, 128, 16, 16]
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 模块4：[N, 128, 16, 16] -> [N, 256, 8, 8]
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 固定特征图尺寸为 4×4
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                 # [N, 256, 4, 4] -> [N, 4096]
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),              # 训练时随机丢弃部分输出
            nn.Linear(256, num_classes)   # [N, 6] 原始分类得分
        )

    def forward(self, images):
        features = self.features(images)
        outputs = self.classifier(features)
        return outputs  # CrossEntropyLoss 直接接收 logits，不加 Softmax

if __name__ == '__main__':
    model = CNN()
    images = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    print('输入:', images.shape)
    print('输出:', model(images).shape)
