"""读取划分清单，并将图片转换成模型需要的张量。"""
import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from config import DATA_DIR, OUTPUT_DIR, CLASSES, IMAGE_SIZE, BATCH_SIZE, MEAN, STD

# 训练集使用随机增强，帮助模型学习不同角度的图片
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),  # HWC 图片 -> CHW 张量，像素缩放到 [0, 1]
    transforms.Normalize(MEAN, STD)
])

# 验证、测试和预测不使用随机增强，保证评估条件一致
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

class GarbageDataset(Dataset):
    def __init__(self, split):
        # split 可以是 train、val 或 test
        manifest_path = OUTPUT_DIR / 'split.json'
        if not manifest_path.exists():
            raise FileNotFoundError('请先运行 python split_data.py')
        with open(manifest_path, 'r', encoding='utf-8') as file:
            manifest = json.load(file)
        self.paths = manifest[split]
        self.targets = []
        for image_path in self.paths:
            # 例如 paper/paper1.jpg 的第一个目录就是类别 paper
            class_name = Path(image_path).parts[0]
            label = CLASSES.index(class_name)
            self.targets.append(label)
        if split == 'train':
            self.transform = train_transform
        else:
            self.transform = eval_transform

    def __len__(self):
        # DataLoader 通过这个方法获取数据集大小
        return len(self.paths)

    def __getitem__(self, index):
        # 根据索引读取一张图片和它的真实标签
        image_path = DATA_DIR / self.paths[index]
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert('RGB'))
        label = self.targets[index]
        return image_tensor, label


def get_loader(split, batch_size=BATCH_SIZE):
    dataset = GarbageDataset(split)
    # 只有训练集需要每轮打乱顺序
    shuffle = split == 'train'
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def get_dataloaders(batch_size=BATCH_SIZE):
    train_loader = get_loader('train', batch_size)
    val_loader = get_loader('val', batch_size)
    test_loader = get_loader('test', batch_size)
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    train_loader, val_loader, test_loader = get_dataloaders()
    print('训练集:', len(train_loader.dataset))
    print('验证集:', len(val_loader.dataset))
    print('测试集:', len(test_loader.dataset))
    images, labels = next(iter(train_loader))
    print('图片批次形状:', images.shape)
    print('标签批次形状:', labels.shape)
