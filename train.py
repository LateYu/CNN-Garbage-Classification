"""训练、验证、保存最优模型和绘制学习曲线。"""
# 解析命令行参数，例如 --epochs 50 和 --weighted。
import argparse
# Python 随机数模块，用于设置随机种子。
import random
# 将每轮训练指标保存为 JSON 文件，方便后续读取。
import json
# PyTorch 核心库，提供张量、自动求导和模型保存等功能。
import torch
# PyTorch 核心库，提供张量、自动求导和模型保存等功能。
import torch.nn as nn
# 绘图库；先设置 Agg 后端，再导入 pyplot，避免弹出窗口。
import matplotlib
matplotlib.use('Agg')  # 不打开绘图窗口，直接保存图片
# 绘图库；先设置 Agg 后端，再导入 pyplot，避免弹出窗口。
import matplotlib.pyplot as plt
# 从配置文件读取设备、随机种子、输出路径、类别、轮数和学习率。
from config import DEVICE, SEED, OUTPUT_DIR, MODEL_PATH, CLASSES, EPOCHS, LEARNING_RATE
# 导入数据加载函数，根据 train 或 val 获取对应的 DataLoader。
from data import get_loader
# 导入自定义 CNN 六分类模型。
from model import CNN


# 【一、训练一轮】遍历训练集所有批次，更新模型参数，并返回平均损失和准确率。
# model 是模型，loader 是数据加载器，criterion 是损失函数，optimizer 是优化器。
def train_one_epoch(model, loader, criterion, optimizer):
    # 切换到训练模式：Dropout 随机失活，BatchNorm 使用批次统计量并更新运行统计量。
    model.train()  # 启用 Dropout，更新 BatchNorm 统计量
    # 累计所有样本的未加权交叉熵损失总和，初始为 0。
    loss_sum = 0.0
    # 累计预测正确的图片数量。
    correct = 0
    # 累计已经处理的图片总数。
    total = 0
    # 每次读取一个批次：images 形状通常为 [N, 3, 128, 128]，labels 为 [N]。
    # N 是实际批次大小，最后一批可能不足 BATCH_SIZE。
    for images, labels in loader:
        # 将图片张量移动到模型所在设备（CUDA、MPS 或 CPU）。
        images = images.to(DEVICE)
        # 将真实类别标签移动到同一设备，标签为 0~5 的整数索引。
        labels = labels.to(DEVICE)
        # PyTorch 默认累积梯度，因此每批训练前必须清空旧梯度。
        optimizer.zero_grad()       # 清空上一批梯度
        # 前向传播，得到 [N, 6] 的原始分类得分（logits），不是概率。
        outputs = model(images)     # 前向传播
        # 计算预测得分与真实标签之间的交叉熵；内部包含 LogSoftmax。
        # 如果启用了类别加权，此处计算的是加权损失，用于反向传播。
        loss = criterion(outputs, labels)
        # 自动求导，计算损失对各个可训练参数的梯度；此时尚未更新参数。
        loss.backward()             # 反向传播
        # Adam 根据梯度和学习率等内部状态更新模型参数。
        optimizer.step()            # 更新模型参数

        # 日志统一记录未加权交叉熵总和，便于不同实验比较
        # 加权损失不能直接用 loss.item() * 批次大小还原总和
        # 关闭梯度记录，下面的指标统计或验证不需要反向传播，可节省内存。
        with torch.no_grad():
            # 重新计算未加权交叉熵，reduction="sum" 表示直接求当前批次所有样本损失之和。
            # .item() 将单元素 Tensor 转为 Python 数值；这样不同加权实验的日志口径一致。
            loss_sum += nn.functional.cross_entropy(outputs, labels, reduction='sum').item()
            # 沿类别维度寻找最大得分的索引，每张图片得到一个预测标签，形状为 [N]。
            predicted = outputs.argmax(dim=1)
            # 逐个比较预测与真实标签，True 表示正确；sum() 统计正确数，item() 转为数值。
            correct += (predicted == labels).sum().item()
            # labels.size(0) 是当前批次真实样本数，累加后得到已处理的样本总数。
            total += labels.size(0)
    # 平均损失 = 损失总和 / 样本总数；准确率 = 正确数 / 样本总数 × 100。
    # 返回两个数值，供主训练函数记录。
    return loss_sum / total, 100 * correct / total


# 【二、验证模型】在验证集上计算平均损失和准确率，不更新模型参数。
def evaluate(model, loader):
    # 切换到评估模式：关闭 Dropout，BatchNorm 使用训练期间保存的运行统计量。
    model.eval()  # 关闭 Dropout，使用已保存的 BatchNorm 统计量
    # 使用未加权交叉熵，并直接返回当前批次的损失总和，与训练日志口径一致。
    criterion = nn.CrossEntropyLoss(reduction='sum')
    # 累计所有样本的未加权交叉熵损失总和，初始为 0。
    loss_sum = 0.0
    # 累计预测正确的图片数量。
    correct = 0
    # 累计已经处理的图片总数。
    total = 0
    # 关闭梯度记录，下面的指标统计或验证不需要反向传播，可节省内存。
    with torch.no_grad():
        # 每次读取一个批次：images 形状通常为 [N, 3, 128, 128]，labels 为 [N]。
        # N 是实际批次大小，最后一批可能不足 BATCH_SIZE。
        for images, labels in loader:
            # 将图片张量移动到模型所在设备（CUDA、MPS 或 CPU）。
            images = images.to(DEVICE)
            # 将真实类别标签移动到同一设备，标签为 0~5 的整数索引。
            labels = labels.to(DEVICE)
            # 前向传播，得到 [N, 6] 的原始分类得分（logits），不是概率。
            outputs = model(images)
            # 计算当前验证批次损失总和并累加，不执行 backward 或 optimizer.step。
            loss_sum += criterion(outputs, labels).item()
            # 沿类别维度寻找最大得分的索引，每张图片得到一个预测标签，形状为 [N]。
            predicted = outputs.argmax(dim=1)
            # 逐个比较预测与真实标签，True 表示正确；sum() 统计正确数，item() 转为数值。
            correct += (predicted == labels).sum().item()
            # labels.size(0) 是当前批次真实样本数，累加后得到已处理的样本总数。
            total += labels.size(0)
    # 平均损失 = 损失总和 / 样本总数；准确率 = 正确数 / 样本总数 × 100。
    # 返回两个数值，供主训练函数记录。
    return loss_sum / total, 100 * correct / total


# 【三、绘制训练曲线】history 是列表，每个元素是保存一轮训练指标的字典。
def plot_results(history):
    # 将每轮记录分别取出，便于绘制曲线
    # 创建空列表，保存每一轮的轮次编号，作为横坐标。
    epochs = []
    # 保存每轮训练集平均损失。
    train_losses = []
    # 保存每轮验证集平均损失。
    val_losses = []
    # 保存每轮训练集准确率（百分数）。
    train_accuracies = []
    # 保存每轮验证集准确率（百分数）。
    val_accuracies = []
    # 依次读取每一轮的记录，将字典中的指标取出放入对应列表。
    for record in history:
        # append 将一个值添加到列表末尾，保持各项指标与轮次一一对应。
        epochs.append(record['epoch'])
        train_losses.append(record['train_loss'])
        val_losses.append(record['val_loss'])
        train_accuracies.append(record['train_acc'])
        val_accuracies.append(record['val_acc'])

    # 创建独立画布，宽 8 英寸、高 5 英寸。
    plt.figure(figsize=(8, 5))
    # 横坐标是轮次，纵坐标是训练损失，label 用于图例。
    plt.plot(epochs, train_losses, label='Train Loss')
    # 在同一画布上绘制验证损失，方便观察过拟合现象。
    plt.plot(epochs, val_losses, label='Val Loss')
    # 设置横坐标名称。
    plt.xlabel('Epoch')
    # 设置纵坐标名称。
    plt.ylabel('Loss')
    # 显示图例，区分训练集和验证集曲线。
    plt.legend()
    # 自动调整图表布局，减少标签被裁切的情况。
    plt.tight_layout()
    # 将当前画布保存到 outputs 目录，dpi=150 表示图片分辨率设置。
    plt.savefig(OUTPUT_DIR / 'loss.png', dpi=150)
    # 关闭当前画布，释放绘图资源，避免影响下一张图。
    plt.close()

    # 创建独立画布，宽 8 英寸、高 5 英寸。
    plt.figure(figsize=(8, 5))
    # 绘制训练准确率曲线。
    plt.plot(epochs, train_accuracies, label='Train Accuracy')
    # 绘制验证准确率曲线，观察模型在未参与参数更新的数据上的表现。
    plt.plot(epochs, val_accuracies, label='Val Accuracy')
    # 设置横坐标名称。
    plt.xlabel('Epoch')
    # 设置纵坐标名称。
    plt.ylabel('Accuracy (%)')
    # 显示图例，区分训练集和验证集曲线。
    plt.legend()
    # 自动调整图表布局，减少标签被裁切的情况。
    plt.tight_layout()
    # 将当前画布保存到 outputs 目录，dpi=150 表示图片分辨率设置。
    plt.savefig(OUTPUT_DIR / 'accuracy.png', dpi=150)
    # 关闭当前画布，释放绘图资源，避免影响下一张图。
    plt.close()


# 【四、主训练函数】负责初始化、循环训练与验证、保存模型和绘图。
# epochs 默认取 config.py 中的 EPOCHS；weighted 默认 False（不加权）。
def train(epochs=EPOCHS, weighted=False):
    # 固定 Python 随机数种子，使实验更容易复现。
    random.seed(SEED)
    # 固定 PyTorch 随机种子，例如影响参数初始化；不保证所有设备完全确定性。
    torch.manual_seed(SEED)
    # 创建输出目录；parents=True 允许创建父目录，exist_ok=True 表示已存在也不报错。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 显示当前运行设备，方便确认是否使用 GPU 或 Apple MPS。
    print('当前设备:', DEVICE)
    # 读取训练集加载器，训练集用于更新模型参数。
    train_loader = get_loader('train')
    # 读取验证集加载器，验证集用于评价和选择模型，不用于更新参数。
    val_loader = get_loader('val')
    # 创建六分类 CNN，并将模型参数移动到指定设备。
    model = CNN().to(DEVICE)

    # 可选：样本越少的类别，损失权重越大
    # 默认不设置类别权重，所有类别的损失权重相同。
    weights = None
    # 只有启用类别加权时，才执行下面的权重计算。
    if weighted:
        # 获取训练集所有真实标签并转换为 Tensor，仅使用训练集统计类别数量。
        labels = torch.tensor(train_loader.dataset.targets)
        # 统计每个类别的样本数；minlength 保证至少有六个计数，float 转为浮点数。
        counts = torch.bincount(labels, minlength=len(CLASSES)).float()
        # 检查是否有任何类别的样本数为 0，避免计算权重时除以零。
        if (counts == 0).any():
            # 主动报错并停止训练，提醒检查数据集划分。
            raise ValueError('训练集缺少类别，无法计算类别权重')
        # 权重公式：总样本数 / (类别数 × 该类别样本数)。
        # 例如总数 600、6 类，某类 50 张，则权重为 2；某类 200 张，则权重为 0.5。
        # 样本越少权重越大，但不保证一定提高准确率。
        weights = counts.sum() / (len(CLASSES) * counts)
        # 将类别权重移动到模型所在设备，避免设备不一致。
        weights = weights.to(DEVICE)
    # 创建训练损失函数：weights 为 None 时普通交叉熵，否则为类别加权交叉熵。
    # 默认 reduction="mean"；加权时按目标类别权重之和归一化。
    criterion = nn.CrossEntropyLoss(weight=weights)
    # 创建 Adam 优化器，传入所有模型参数，lr 为初始学习率。
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 验证损失连续多轮不改善时，将学习率减半
    # 创建学习率调度器，根据验证损失变化自动降低学习率。
    # mode="min" 表示损失越小越好；patience=3 表示允许连续 3 次未改善，
    # 第 4 次连续未改善时降低学习率；factor=0.5 表示学习率乘以 0.5。
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5)
    # 记录历史最高验证准确率，初始为 -1，确保第一轮有效准确率可以触发保存。
    best_acc = -1.0
    # 创建空列表，用于保存每轮训练和验证指标。
    history = []
    # 从第 1 轮循环到第 epochs 轮；range 的结束值不包含在内。
    for epoch in range(1, epochs + 1):
        # 执行一轮训练，返回训练集平均损失和准确率。
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        # 完成本轮训练后，在验证集上评估当前模型。
        val_loss, val_acc = evaluate(model, val_loader)
        # 将本轮验证损失交给调度器，判断是否需要降低下一轮的学习率。
        scheduler.step(val_loss)
        # 输出当前轮次及训练、验证指标；.4f 保留四位小数，.2f 保留两位小数。
        print(f'Epoch {epoch}/{epochs} | Train Loss {train_loss:.4f} Acc {train_acc:.2f}% | Val Loss {val_loss:.4f} Acc {val_acc:.2f}%')
        # 只根据验证集选择模型，不使用测试集调参
        # 只有当前验证准确率严格超过历史最高值，才更新最优模型。
        if val_acc > best_acc:
            # 更新历史最高验证准确率。
            best_acc = val_acc
            # 保存模型参数及缓冲区（如 BatchNorm 运行统计量），不是完整模型对象。
            # 测试和预测时需要先创建相同 CNN，再加载这些权重。
            torch.save(model.state_dict(), MODEL_PATH)
            # 提示本轮模型优于之前的模型，权重文件已更新。
            print('已保存最优模型')
        # 将本轮轮次、训练损失、训练准确率、验证损失和验证准确率保存为一个字典。
        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'train_acc': train_acc, 'val_loss': val_loss, 'val_acc': val_acc})
        # 以写入模式打开训练历史文件，每轮覆盖为截至当前轮次的完整记录。
        # with 语句结束后会自动关闭文件。
        with open(OUTPUT_DIR / 'history.json', 'w', encoding='utf-8') as file:
            # 将 Python 列表转换为 JSON 写入文件，indent=4 使内容更易阅读。
            json.dump(history, file, indent=4)
    # 所有轮次结束后，根据完整训练历史生成 loss.png 和 accuracy.png。
    plot_results(history)
    # 输出整个训练过程中的最高验证准确率，不是测试集准确率。
    print(f'最优验证准确率: {best_acc:.2f}%')


# 【五、程序入口】直接运行 train.py 时执行；被其他文件 import 时不会自动训练。
if __name__ == '__main__':
    # 支持命令行修改训练轮数和启用类别加权
    # 创建命令行参数解析器，PyCharm 直接运行也可以使用默认参数。
    parser = argparse.ArgumentParser()
    # 允许通过 --epochs 指定训练轮数，必须是整数，未指定则使用 EPOCHS。
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    # 布尔开关：传入 --weighted 为 True，不传入为 False。
    parser.add_argument('--weighted', action='store_true')
    # 解析运行参数，将结果保存到 args 对象。
    args = parser.parse_args()
    # 检查训练轮数是否合法，至少需要训练一轮。
    if args.epochs < 1:
        # 输出参数错误信息并结束程序。
        parser.error('训练轮数必须大于0')
    # 将解析得到的轮数和加权开关传给主训练函数，正式开始训练。
    train(args.epochs, args.weighted)
