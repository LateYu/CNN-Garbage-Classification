"""使用独立测试集评估最优模型，生成报告和混淆矩阵。"""
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from config import DEVICE, OUTPUT_DIR, CLASSES
from data import get_loader
from predict import load_model


def test():
    model = load_model()  # 已切换到 eval 模式
    test_loader = get_loader('test')
    criterion = nn.CrossEntropyLoss(reduction='sum')
    loss_sum = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item()
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            # 收集所有真实标签和预测标签，用于分类报告
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predicted.cpu().tolist())
    test_loss = loss_sum / total
    test_acc = correct / total
    report = classification_report(all_labels, all_predictions,
        labels=list(range(len(CLASSES))), target_names=CLASSES,
        digits=4, zero_division=0)
    summary = f'Test samples: {total}\nLoss: {test_loss:.4f}\nAccuracy: {test_acc:.2%}\n\n'
    print(summary + report)
    with open(OUTPUT_DIR / 'test_report.txt', 'w', encoding='utf-8') as file:
        file.write(summary + report)
    plot_confusion_matrix(all_labels, all_predictions)


def plot_confusion_matrix(labels, predictions):
    # 横轴为预测类别，纵轴为真实类别
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay.from_predictions(labels, predictions,
        labels=list(range(len(CLASSES))), display_labels=CLASSES,
        xticks_rotation=45, cmap='Blues', ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'confusion_matrix.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    test()
