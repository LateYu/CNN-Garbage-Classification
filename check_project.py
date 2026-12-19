"""使用随仓库提供的图片与权重自检，不下载数据，不写入实验目录。"""
from PIL import Image
import torch

from config import ROOT, DEVICE, CLASSES, CLASS_NAMES
from predict import load_model, predict_image


def main():
    print("运行设备", DEVICE)
    model = load_model()
    names = {CLASS_NAMES[key] for key in CLASSES}
    for filename in ("cardboard5.jpg", "plastic373.jpg", "plastic196.jpg"):
        path = ROOT / "images" / filename
        with Image.open(path) as image:
            scores = predict_image(model, image)
        if set(scores) != names or not all(0 <= p <= 1 for p in scores.values()):
            raise ValueError(f"{path.name} 类别或概率异常")
        if abs(sum(scores.values()) - 1) > 1e-5:
            raise ValueError("六类得分之和应接近 1")
        best = max(scores, key=scores.get)
        print(f"{path.name} → {best} {scores[best]:.2%}")

    with torch.no_grad():
        output = model(torch.zeros(2, 3, 128, 128, device=DEVICE))
    if output.shape != (2, 6) or not torch.isfinite(output).all():
        raise ValueError("模型输出异常")
    print("离线自检通过")


if __name__ == "__main__":
    main()
