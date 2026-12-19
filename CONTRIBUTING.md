# 参与项目

欢迎提交教学勘误、复现问题和模型改进。先搜索[已有问题](https://github.com/LateYu/CNN-Garbage-Classification/issues)，再附上最短复现步骤。请勿上传令牌、个人信息、完整数据集或来源不明的图片。

## 本地验证

在项目根目录安装依赖后运行以下命令，无需下载 TrashNet 全集。

```bash
python check_project.py
python -m unittest discover -s tests -v
```

修改数据处理时，检查 RGB 转换、类别顺序和张量尺寸。修改网络结构时，说明现有权重是否兼容。提交教学文档时，请从项目根目录实跑示例，检查相对链接。

## 提交实验

从 main 建立分支。训练前请在独立副本中备份 outputs，以免覆盖随仓库提供的模型。比较实验请固定数据版本、划分清单与随机种子，记录设备、轮次、学习率和验证指标。避免用测试集选参数。

提交前运行 `git status --short` 和 `git diff --stat`。仅选择本次改动需要的文件，尤其留意 outputs 下已被 Git 跟踪的权重和报告。提交 Pull Request 时写明动机、验证方式和已知限制。
