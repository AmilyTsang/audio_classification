## 项目说明：音频分类（ResNet + Mel 频谱图）

本项目实现了一个**基于音频的二分类任务**（类别由数据集文件夹名决定），核心思路是：

- 将原始 `.wav` 音频转换为 **Mel 频谱图图片**；
- 使用 **ResNet 系列卷积神经网络**（默认 ResNet101）对频谱图进行图像分类；
- 支持简单的频谱图降噪、数据集划分、均值方差计算，以及 Top1/Top2 准确率评估。

---

## 环境与依赖

- **Python**: 建议使用 Python 3.7–3.10
- **深度学习框架与数据处理**
  - `torch`
  - `torchvision`
  - `numpy`
  - `matplotlib`
  - `Pillow`
- **音频与信号处理**
  - `librosa`
  - `scipy`
- **图像处理 / OpenCV**
  - `opencv-python`

示例安装命令（根据你本机的 Python 环境调整）：

```bash
pip install torch torchvision torchaudio
pip install numpy matplotlib Pillow librosa scipy opencv-python
```

---

## 目录结构与脚本功能

- **`wav2mel.py`**
  - 功能：将原始音频转换为 Mel 频谱图，并保存为 `.jpg` 图片。
  - 主要步骤：
    - 使用 `librosa` 读取音频（采样率 16kHz），进行裁剪静音、预加重；
    - 计算 STFT，再通过 Mel 滤波器组得到 Mel 频谱；
    - 进行对数幅度与归一化处理；
    - 使用 `matplotlib` 将频谱绘制为图像，并保存到指定目录（如 `noise_mel`）。
- **`reduece_noise.py`**（建议重命名为 `reduce_noise.py`）
  - 功能：对 Mel 频谱图做**简单的图像减法降噪**。
  - `noise_avg()`：对噪声音频的 Mel 频谱图求平均，生成 `noise_average.jpg`。
  - `noise_red()`：将目标语音 Mel 频谱图减去平均噪声图，得到“降噪后”频谱图，用于后续训练。
- **`spile_data.py`**
  - 功能：按照 8:2 的比例将 Mel 频谱图划分为训练集和验证集。
  - 输入：`wav_data/mel_image/<类别名>/` 下的所有图像。
  - 输出：
    - `wav_data/train/<类别名>/`
    - `wav_data/val/<类别名>/`
- **`mean_std.py`**
  - 功能：计算图像数据集（如 `./root_data/root_images`）的 **通道均值和方差**。
  - 输出结果可直接用于 `transforms.Normalize(mean, std)`，以提高训练稳定性。
- **`model.py`**
  - 功能：定义 ResNet 系列网络结构，包括：
    - 残差块 `BasicBlock`（18/34 层）和 `Bottleneck`（50/101/152 层）；
    - 通用 `ResNet` 类，支持 `include_top` 控制是否包含最后的全连接层；
    - 快捷构造函数：`resnet18/resnet34/resnet50/resnet101/resnet152`。
  - 默认 `num_classes=1000`，在训练脚本中会根据任务类别数重设。
- **`trian.py`**（应为 `train.py`，建议重命名）
  - 功能：**训练分类模型**（默认 ResNet101，二分类）。
  - 关键步骤：
    - 使用 `ImageFolder("wav_data/train")` 和 `ImageFolder("wav_data/val")` 加载数据；
    - 训练集数据增强：随机裁剪、水平/垂直翻转、转 Tensor；
    - 生成 `class_indices.json`，保存“类别索引 → 类别名”映射；
    - 使用 `CrossEntropyLoss` + `Adam(lr=0.002)` 进行优化；
    - 训练 500 个 epoch，每个 epoch 后在验证集上评估准确率；
    - 当验证准确率提升时，保存最佳模型权重到 `resNet101.pth`。
- **`predict.py`**
  - 功能：使用训练好的模型对验证集进行预测，统计 **Top1/Top2 准确率**。
  - 关键逻辑：
    - 从 `./wav_data/val_noise/<类别名>/` 读取图片，文件夹名视为真实标签；
    - 使用与训练时一致的预处理（Resize + ToTensor）；
    - 加载 `class_indices.json` 解析类别名称；
    - 创建 `resnet101(num_classes=2)` 并加载 `resNet101.pth` 权重；
    - 对每张图片计算 softmax 概率，得到 top1、top2 预测；
    - 统计：
      - `top1_accuracy = top1 正确样本数 / 总样本数`
      - `top2_accuracy = (top1 正确 + top2 正确) / 总样本数`。
- **`class_indices.json`**
  - 由训练脚本自动生成，用于在预测阶段将模型输出的类别索引转换为具体类别名称。
- **`resource/` 目录**
  - 存放与音频处理、词典相关的资源文件（如 `dict/lexicon.txt` 等），可用于其他语音任务或扩展项目。

---

## 整体数据与模型流程

1. **音频 → Mel 频谱图**
  - 使用 `wav2mel.py` 将原始 `.wav` 音频转换为 Mel 频谱图 `.jpg`。
2. **（可选）Mel 图降噪**
  - 使用 `reduece_noise.py` 生成平均噪声频谱，并对目标频谱做图像减法去噪。
3. **数据集划分**
  - 通过 `spile_data.py` 将 Mel 图像划分到 `wav_data/train` 与 `wav_data/val` 中。
4. **（可选）计算均值/方差**
  - 运行 `mean_std.py` 获取数据集的通道均值和方差，方便在训练和预测时使用 `Normalize`。
5. **模型训练**
  - 运行 `trian.py`（即训练脚本）：
    - 读取 `wav_data/train`、`wav_data/val`；
    - 训练 ResNet101 模型，保存最佳权重为 `resNet101.pth`；
    - 同时生成 `class_indices.json`。
6. **模型评估与预测**
  - 运行 `predict.py`：
    - 加载 `resNet101.pth` 和 `class_indices.json`；
    - 对验证数据进行推理；
    - 输出 Top1/Top2 准确率以及每个样本的预测详情。

---

## 使用建议与可改进点

- **路径配置**
  - 当前部分脚本（例如 `wav2mel.py`、`reduece_noise.py`）中的数据路径是硬编码的 Windows 绝对路径（如 `E:\...`），建议改为：
    - 使用配置文件（`config.json` / `yaml`）或
    - 使用命令行参数传入路径，
    以便在不同机器上快速迁移。
- **归一化**
  - 训练和预测脚本中的 `transforms.Normalize` 目前被注释掉了。
  - 建议结合 `mean_std.py` 的计算结果启用归一化，以提升模型收敛速度和泛化能力。
- **预测脚本性能**
  - 目前 `predict.py` 在循环内部重复创建模型并加载权重，效率较低。
  - 建议将：
    - 模型构建、参数加载、`model.eval()` 调用
    - 放在图片循环 **外面**，只执行一次。
- **脚本命名与规范**
  - `trian.py` 建议更名为 `train.py`；
  - `reduece_noise.py` 建议更名为 `reduce_noise.py`；
  - 统一使用小写 + 下划线风格，便于维护。
- **数据增强与过拟合**
  - 目前数据增强较简单（随机裁剪 + 翻转），如果出现过拟合：
    - 可以适当启用颜色扰动（`ColorJitter`）或随机缩放裁剪；
    - 也可以尝试更浅层网络（如 ResNet18/34），或增加正则化（如 `weight_decay`、Dropout 等）。
- **超参数与配置管理**
  - 当前如 `num_classes=2`、`batch_size=64`、`epochs=500` 等训练超参数都直接写在脚本里。
  - 建议通过命令行参数（如 `argparse`）或配置文件统一管理，便于复现实验和调参。
- **噪声建模的灵活性**
  - `reduece_noise.py` 中对平均噪声图除以 10 这一系数是经验设定，缺少可调节性。
  - 建议将该系数作为参数暴露出来，或通过简单实验/可视化选择更合适的缩放因子。

---

## 快速上手（示意流程）

1. 准备原始音频数据，并修改 `wav2mel.py` 路径配置；
2. 运行 `wav2mel.py` 生成 Mel 频谱图；
3. （可选）运行 `reduece_noise.py` 做频谱降噪；
4. 将 Mel 图整理到 `wav_data/mel_image/<类别名>/`；
5. 运行 `spile_data.py` 划分训练/验证集；
6. 运行 `trian.py` 进行模型训练，得到 `resNet101.pth` 和 `class_indices.json`；
7. 运行 `predict.py` 对验证集进行分类并查看准确率。

---

## 总结

本项目展示了一个较为完整的**「音频 → 频谱图 → CNN 图像分类」**流程，适合用于：

- 学习音频预处理与 Mel 频谱图生成；
- 练习基于 ResNet 的图像分类建模；
- 在简单二分类或多分类音频场景中快速搭建原型系统。

