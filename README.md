# 基于 CNN 的智能垃圾分类系统

[![自动测试](https://github.com/LateYu/CNN-Garbage-Classification/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/LateYu/CNN-Garbage-Classification/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)
![Gradio](https://img.shields.io/badge/Gradio-5%20%7C%206-F59E0B)

用 PyTorch 从零搭建四层卷积网络，识别单张照片中的**纸板、玻璃、金属、纸张、塑料和其他垃圾**。仓库附带[训练好的权重](outputs/best_model.pth)，可以直接在 Gradio 网页中试用，也可以从数据划分开始完整训练。

![垃圾分类 CNN 结构图：128 × 128 图片经过四个卷积模块、自适应平均池化和两层全连接，得到六类得分](assets/cnn-architecture.svg)

| 测试准确率 | 宏平均 F1 | 最佳验证准确率 | 模型参数量 |
| :---: | :---: | :---: | :---: |
| **79.05%** | **77.23%** | **79.84%** | **1,439,750** |

[识别效果](#识别效果) · [快速体验](#快速体验) · [九课学习路线](#九课学习路线) · [模型结构](#模型结构) · [准确率分析](#准确率分析) · [重新训练](#重新训练) · [常见问题](docs/09-常见问题.md)

## 识别效果

**同样是塑料，模型能区分吗？** 下面是用仓库权重在 TrashNet 测试集上实际运行的三个案例。网页会显示六类得分，表中只列出前两名。

| 纸板 · 正确 | 塑料 · 正确 | 塑料 · 误判 |
| :---: | :---: | :---: |
| ![纸板](images/cardboard5.jpg) | ![塑料样本一](images/plastic373.jpg) | ![塑料样本二](images/plastic196.jpg) |
| **纸板 99.93%** | **塑料 99.74%** | **金属 49.96%** |
| 第二名为塑料 0.06% | 第二名为玻璃 0.26% | 第二名为塑料 19.55% |

最后一张图中，金属得分不到 50%，仍是六类中的最高分，因此系统输出了「金属」。单张图的置信度来自 Softmax，未经校准。要判断模型整体表现，需要看它在整组测试图片上答对了多少张。

> 本项目适合单件物品、简单背景的照片。模型遇到未知物品也会选出一个类别，六类标签不能直接用作当地垃圾投放指南。

## 快速体验

推荐 Python 3.11。只做预测时无需下载数据集，程序会依次尝试 CUDA、Apple MPS 和 CPU。

```bash
git clone https://github.com/LateYu/CNN-Garbage-Classification.git
cd CNN-Garbage-Classification
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell 请改用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python check_project.py
python predict.py images/plastic196.jpg
python app.py
```

打开终端显示的本地地址（通常为 `http://127.0.0.1:7860`），在「图片识别」中上传照片，点击「开始识别」查看预测类别和六类得分。切换到「实验结果」可查看混淆矩阵和测试报告。

也可以把自己的照片保存为项目根目录的 `sample.jpg`，运行 `python predict.py sample.jpg`。

### 权重与离线自检

[下载权重（5.51 MiB）](https://github.com/LateYu/CNN-Garbage-Classification/raw/refs/heads/main/outputs/best_model.pth) · [训练记录](outputs/history.json) · [分类报告](outputs/test_report.txt)

克隆仓库已包含权重。安装依赖后，`python check_project.py` 会依次预测三张样例并检查六类输出，无需联网。自检通过表示推理流程可运行，误判样例会照常显示为金属。

<details>
<summary>核对随附模型的 SHA-256</summary>

```bash
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('outputs/best_model.pth').read_bytes()).hexdigest())"
```

原始权重的校验值为 `d2841c07f2caa53c737e585ae80ca9237cd9362ae37cb6ba5fd7cb5f671548b5`。重新训练后会改变。

</details>

## 九课学习路线

课堂演示可先做第 7 课的两张图片对比，再用第 3、4 课解释卷积网络，最后用第 6 课检查误判。完整训练从第 1 课开始。

| 课次 | 讲义 | 实训问题 |
| :---: | --- | --- |
| 01 | [环境配置](docs/01-环境配置.md) | 先让第一张图跑通 |
| 02 | [认识TrashNet](docs/02-认识TrashNet.md) | 一张照片怎样对应一个标签？ |
| 03 | [卷积与池化](docs/03-卷积与池化.md) | 卷积核怎样发现一条边？ |
| 04 | [模型搭建](docs/04-模型搭建.md) | 从 128 × 128 到六个得分 |
| 05 | [模型训练](docs/05-模型训练.md) | 跟踪一次参数更新 |
| 06 | [模型评估](docs/06-模型评估.md) | 从混淆矩阵读出错误 |
| 07 | [图片预测](docs/07-图片预测.md) | 比较两张塑料照片 |
| 08 | [优化与测试](docs/08-优化与测试.md) | 怎样公平比较类别加权？ |
| 09 | [常见问题](docs/09-常见问题.md) | 按报错定位问题 |

## 模型结构

每个卷积模块依次执行 **3×3 卷积 → 批归一化 → ReLU → 2×2 最大池化**。卷积保留宽高，池化让宽高各减半。图中尺寸按「通道 × 高 × 宽」排列，省略批次维度。

```mermaid
flowchart TD
    A["RGB 输入 · 3 × 128 × 128"] --> B["卷积模块 1 · 32 × 64 × 64"]
    B --> C["卷积模块 2 · 64 × 32 × 32"]
    C --> D["卷积模块 3 · 128 × 16 × 16"]
    D --> E["卷积模块 4 · 256 × 8 × 8"]
    E --> F["自适应平均池化 · 256 × 4 × 4"]
    F --> G["展平 4096 → 全连接 256 → ReLU → Dropout 0.5"]
    G --> H["全连接 · 6 个原始得分"]
    H --> I["训练 · 交叉熵损失"]
    H --> J["预测 · Softmax → 得分最高的类别"]
    classDef feature fill:#e9efff,stroke:#5263ad,color:#182b50
    classDef output fill:#dcf7ef,stroke:#008570,color:#10473d
    class B,C,D,E feature
    class I,J output
```

为什么全连接层接收 **4,096** 个输入？池化后共有 256 张特征图，每张保留 4 × 4 个值，展平后就是 256 × 4 × 4 = 4,096。运行 `python model.py` 可以检查两张图片的输出形状 `[2, 6]`。

## 准确率分析

![TrashNet 六分类测试准确率 79.05%，六类召回率见下方分析](assets/recall.svg)

独立测试集共 **253 张**，模型答对 **200 张**，误判 **53 张**，交叉熵损失为 **0.5353**。以下统计来自[测试报告](outputs/test_report.txt)。

| 类别 | 正确数 / 样本数 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 纸板 cardboard | 38 / 41 | 95.00% | 92.68% | **93.83%** |
| 玻璃 glass | 43 / 50 | 74.14% | 86.00% | 79.63% |
| 金属 metal | 26 / 41 | 70.27% | 63.41% | 66.67% |
| 纸张 paper | 51 / 59 | 87.93% | 86.44% | 87.18% |
| 塑料 plastic | 34 / 49 | 69.39% | 69.39% | 69.39% |
| 其他垃圾 trash | 8 / 13 | 72.73% | 61.54% | 66.67% |

### 哪些类别最容易混淆？

下图每一行代表真实类别，每一列代表模型预测。对角线是答对的数量，其他格子显示错误去向。

<p align="center">
  <img src="outputs/confusion_matrix.png" width="680" alt="六类测试集混淆矩阵，金属被误判为玻璃 7 次，塑料被误判为金属 6 次">
</p>

- **纸板识别最稳定。** 41 张纸板中找出 38 张，召回率为 92.68%。模型给出的 40 次纸板预测中有 38 次正确，精确率为 95.00%。
- **金属和塑料最值得优先改进。** 两类各错 15 张，合计占全部错误的 **56.60%**。其中 7 张金属被判为玻璃，6 张塑料被判为金属。下一轮可优先补充不同光照、角度下的容器照片，用验证集检查这两类的召回率。
- **其他垃圾的样本较少。** 测试集中只有 13 张，多识别对 1 张就会让该类召回率提高约 7.69 个百分点。宏平均 F1 给每类相同权重，能帮助观察小类别的表现。

### 训练过程中发生了什么？

![30 轮训练集与验证集的准确率和交叉熵损失曲线](docs/training.png)

根据 [30 轮训练记录](outputs/history.json)，验证准确率从第 1 轮的 **55.34%** 提升到第 30 轮的 **79.84%**，同期验证损失从 **1.2961** 降至 **0.6009**。第 30 轮验证准确率最高，训练准确率为 80.85%。测试准确率比最佳验证准确率低约 0.79 个百分点。两者在本次划分上接近，复杂背景下的表现仍需另行评估。

## 重新训练

1. 从 [TrashNet](https://github.com/garythung/trashnet) 下载数据集。将六个类别文件夹直接放入 `dataset/raw/`，例如 `dataset/raw/plastic/plastic196.jpg`。仓库只附带三张演示图，训练需要完整数据集。
2. 备份 `outputs/` 中需要保留的权重和结果。重新训练会覆盖模型，测试会更新报告和混淆矩阵。
3. 在项目根目录依次运行以下命令。

```bash
python split_data.py
python train.py
python test.py
```

| 环节 | 本项目的设置 |
| --- | --- |
| [数据划分](split_data.py) | 随机种子 42，按类别分层。此次训练 2,021 张、验证 253 张、测试 253 张 |
| [图像处理](data.py) | 缩放至 128 × 128 并归一化，仅训练集使用随机水平翻转和 ±15° 旋转 |
| [模型训练](train.py) | Adam，初始学习率 0.001，批大小 32，默认 30 轮，按验证损失调整学习率 |
| [模型评估](test.py) | 保存验证准确率最高的权重，训练完成后在独立测试集上评估 |

只检查训练流程可运行 `python train.py --epochs 1`。比较类别不均衡的影响可运行 `python train.py --weighted`，训练日志仍记录未加权平均交叉熵。比较实验时请保留同一份 `outputs/split.json`，只用验证集调参。不同数据版本和设备可能导致结果变化。

**代码阅读顺序**　[配置](config.py) → [数据划分](split_data.py) → [数据加载](data.py) → [网络结构](model.py) → [训练](train.py) → [测试](test.py) → [预测](predict.py) → [网页界面](app.py)

## 项目维护与来源

- [自动测试](https://github.com/LateYu/CNN-Garbage-Classification/actions/workflows/test.yml) · [贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) · [反馈问题](https://github.com/LateYu/CNN-Garbage-Classification/issues/new/choose)
- 在本地执行 `python -m unittest discover -s tests -v`，验证图像处理、网络形状、参数更新和样例推理。
- 数据与三张示例照片来自 Gary Thung 和 Mindy Yang 的 [TrashNet](https://github.com/garythung/trashnet)。[上游许可](images/LICENSE)随样例保留。
