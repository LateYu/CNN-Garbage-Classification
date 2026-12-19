"""训练、验证、保存最优模型和绘制学习曲线。"""
import argparse
import random
import json
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # 不打开绘图窗口，直接保存图片
import matplotlib.pyplot as plt
from config import DEVICE, SEED, OUTPUT_DIR, MODEL_PATH, CLASSES, EPOCHS, LEARNING_RATE
from data import get_loader
from model import CNN


# ==================== 单轮训练 ====================
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()  # 启用 Dropout，更新 BatchNorm 统计量
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()       # 清空上一批梯度
        outputs = model(images)     # 前向传播
        loss = criterion(outputs, labels)  # 计算交叉熵损失
        loss.backward()             # 反向传播
        optimizer.step()            # 更新模型参数

        with torch.no_grad():
            # 即使启用类别加权，日志仍统计未加权损失，方便比较实验。
            loss_sum += nn.functional.cross_entropy(outputs, labels, reduction='sum').item()
            # 每行对应一张图片，取六个得分中最高分的类别编号。
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, 100 * correct / total


# ==================== 模型验证 ====================
def evaluate(model, loader):
    model.eval()  # 关闭 Dropout，使用已保存的 BatchNorm 统计量
    criterion = nn.CrossEntropyLoss(reduction='sum')
    loss_sum = 0.0
    correct = 0
    total = 0

    # eval() 切换模型行为，no_grad() 关闭梯度记录。
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item()
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    # 按图片总数求平均，避免最后一个小批次占比过高。
    return loss_sum / total, 100 * correct / total


# ==================== 训练曲线 ====================
def plot_results(history):
    epochs = []
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    for record in history:
        epochs.append(record['epoch'])
        train_losses.append(record['train_loss'])
        val_losses.append(record['val_loss'])
        train_accuracies.append(record['train_acc'])
        val_accuracies.append(record['val_acc'])

    # 损失曲线
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'loss.png', dpi=150)
    plt.close()

    # 准确率曲线
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracies, label='Train Accuracy')
    plt.plot(epochs, val_accuracies, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'accuracy.png', dpi=150)
    plt.close()


# ==================== 从这里开始读：训练主流程 ====================
def train(epochs=EPOCHS, weighted=False):
    random.seed(SEED)
    torch.manual_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print('当前设备:', DEVICE)

    # 测试集留到最终评估，训练时只使用训练集和验证集。
    train_loader = get_loader('train')
    val_loader = get_loader('val')
    model = CNN().to(DEVICE)

    # 启用 --weighted 时，训练样本越少的类别，单张图片的权重越大。
    weights = None
    if weighted:
        labels = torch.tensor(train_loader.dataset.targets)
        counts = torch.bincount(labels, minlength=len(CLASSES)).float()
        if (counts == 0).any():
            raise ValueError('训练集缺少类别，无法计算类别权重')
        weights = counts.sum() / (len(CLASSES) * counts)
        weights = weights.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 验证损失连续 4 轮没有改善时，将学习率减半。
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5)

    best_acc = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader)
        scheduler.step(val_loss)
        print(f'Epoch {epoch}/{epochs} | Train Loss {train_loss:.4f} Acc {train_acc:.2f}% | Val Loss {val_loss:.4f} Acc {val_acc:.2f}%')

        # 按验证准确率保存最优模型，分数相同时保留较早的一轮。
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print('已保存最优模型')

        # 每轮更新记录，训练中断后也能查看已完成的轮次。
        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'train_acc': train_acc, 'val_loss': val_loss, 'val_acc': val_acc})
        with open(OUTPUT_DIR / 'history.json', 'w', encoding='utf-8') as file:
            json.dump(history, file, indent=4)

    plot_results(history)
    print(f'最优验证准确率: {best_acc:.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--weighted', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('训练轮数必须大于0')
    train(args.epochs, args.weighted)
