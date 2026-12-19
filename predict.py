"""加载最优模型，预测单张图片；也供 Gradio 界面调用。"""
import argparse
import torch
from PIL import Image
from config import DEVICE, MODEL_PATH, CLASSES, CLASS_NAMES
from data import eval_transform
from model import CNN


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError('请先运行 python train.py')
    model = CNN().to(DEVICE)
    weights = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model


def predict_image(model, image):
    # RGB 图片 -> [3,128,128] -> [1,3,128,128]
    image_tensor = eval_transform(image.convert('RGB'))
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
    # 取出唯一一张图片的六个概率，转成普通 Python 列表
    probabilities = probabilities[0].cpu().tolist()
    scores = {}
    for index in range(len(CLASSES)):
        class_name = CLASS_NAMES[CLASSES[index]]
        scores[class_name] = probabilities[index]
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='待预测图片路径')
    args = parser.parse_args()
    model = load_model()
    with Image.open(args.image) as image:
        scores = predict_image(model, image)
    # max 根据字典中的概率选出类别名称
    best_class = max(scores, key=scores.get)
    print('预测类别:', best_class)
    print(f'置信度: {scores[best_class]:.2%}')
    for class_name, probability in scores.items():
        print(f'{class_name}: {probability:.2%}')
