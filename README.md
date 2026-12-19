# 基于 CNN 的智能垃圾分类系统

## 环境与数据
推荐 Python 3.11，使用虚拟环境。安装匹配版本的 torch/torchvision（CUDA 用户参考 PyTorch 官方安装说明）。

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

从 https://github.com/garythung/trashnet 获取原始数据集（仓库 README 提供数据下载入口），解压后将六个类别文件夹直接放入 dataset/raw/：cardboard、glass、metal、paper、plastic、trash。不要多套一层目录。本包不含原始图片或预训练权重。若所用版本有官方测试划分，应保留该划分并调整 split_data.py；本项目针对未划分的原始图片。划分前建议去除重复或近重复图片。

## 运行顺序
```bash
python split_data.py
python train.py
python test.py
python predict.py images/test.jpg
python app.py
```
将自己的图片放在 images/test.jpg，或传入其他路径。浏览器打开终端显示的本地 URL（通常 http://127.0.0.1:7860）。

快速检查：python train.py --epochs 1。正式实验默认 30 轮，可使用 --weighted 启用类别加权交叉熵；日志中的 Loss 始终为未加权样本平均交叉熵，便于对比。固定划分清单，不要在调参过程中重划测试集。不同硬件结果可能不同。每次训练覆盖 outputs 中的模型与训练曲线；测试报告需重新生成，比较实验前请备份输出目录。

## 文件说明
config.py 公共参数；split_data.py 分层划分清单；data.py 加载和增强；model.py 四个卷积模块；train.py 训练与验证；test.py 最终测试；predict.py 推理；app.py Gradio 本地界面。

## 局限
TrashNet 主要是单物体、较简单背景图片。六类材质不等同于四类投放标准，不能可靠识别未知物体或多件垃圾。模型置信度未经校准。测试集只用于最终评估，不用于调参。

## V1.1 新手版
建议阅读顺序：config → split_data → data → model → train → predict → test → app。
每个文件采用显式导入、普通循环和中文注释。训练与验证函数分开；保留原权重结构及 JSON 接口。
运行 data.py 可检查数据批次，运行 model.py 可检查模型形状。
