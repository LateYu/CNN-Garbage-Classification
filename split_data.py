import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from config import DATA_DIR, OUTPUT_DIR, CLASSES, SEED


def split():
    # 1. 加载原始数据集，自动获取图片路径和类别标签
    dataset = ImageFolder(DATA_DIR)

    # 检查数据集的类别是否与配置文件一致
    if dataset.classes != CLASSES:
        raise ValueError(f"数据集类别不匹配：{dataset.classes}")

    # 保存每张图片的相对路径和类别标签
    image_paths = []
    labels = []

    for image_path, label in dataset.samples:
        # 去掉数据集根目录，例如得到 paper/paper1.jpg
        relative_path = Path(image_path).relative_to(DATA_DIR)
        image_paths.append(str(relative_path))
        labels.append(label)

    # 2. 第一次划分：80%训练集，20%临时数据集
    # 同时划分图片路径和标签，保证二者一一对应
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels,
        test_size=0.2,
        random_state=SEED,
        stratify=labels
    )

    # 3. 第二次划分：将剩余20%平均分成验证集和测试集
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.5,
        random_state=SEED,
        stratify=temp_labels
    )

    # 4. 将三个数据集的图片路径保存到字典中
    split_data = {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths
    }

    # 创建输出目录（如果已经存在，则不重复创建）
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = OUTPUT_DIR / "split.json"

    # 将字典写入JSON文件，方便data.py读取
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=4, ensure_ascii=False)

    # 5. 输出数据集划分结果
    print("数据集划分完成！")
    print("图片总数：", len(dataset))
    print("训练集：", len(train_paths))
    print("验证集：", len(val_paths))
    print("测试集：", len(test_paths))
    print("保存路径：", save_path)


if __name__ == "__main__":
    split()
