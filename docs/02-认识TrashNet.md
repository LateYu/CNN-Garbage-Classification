# 第 2 课 · 一张照片怎样对应一个标签？

从 [TrashNet 的 data 目录](https://github.com/garythung/trashnet/tree/master/data) 获取 dataset-resized.zip。解压后把六个文件夹直接放在 `dataset/raw/`，例如 `dataset/raw/glass/glass1.jpg`。先检查并处理重复图片，再划分数据。

```bash
python split_data.py
python data.py
```

[划分脚本](../split_data.py) 先按类别比例分出 80% 训练样本，再把剩余样本等分。种子为 42。标签编号取决于目录的字母顺序。下表来自本次实验的清单。

| 编号 | 目录 | 训练 | 验证 | 测试 |
| ---: | --- | ---: | ---: | ---: |
0 | cardboard | 322 | 40 | 41
1 | glass | 401 | 50 | 50
2 | metal | 328 | 41 | 41
3 | paper | 475 | 60 | 59
4 | plastic | 385 | 48 | 49
5 | trash | 110 | 14 | 13

**检查点**　共 2,527 张，本次划分为 2,021 / 253 / 253。第一批图片形状应为 `[32, 3, 128, 128]`。自定义数据的数量会有所不同。

**练习**　打开本地的 `outputs/split.json`，寻找 plastic196.jpg。为什么要保留同一份清单做对照实验？

---

[上一课](01-环境配置.md) · [返回首页](../README.md#九课学习路线) · [下一课](03-卷积与池化.md)
