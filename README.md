# YOLO 目标检测模型训练脚手架

本项目是一个基于 PyTorch 和 Ultralytics 框架搭建的通用 YOLO 模型训练与部署脚手架。它提供了数据准备、模型训练、验证评估、推理预测和跨平台模型导出的全套工程化脚本，方便快捷地在您自己的数据集上进行训练与优化。

---

## 📁 目录结构说明

```text
systemdiagram-yolo-train/
├── data/                      # 数据存放目录（通常已在 .gitignore 中忽略）
│   ├── raw/                   # 📥 [用户放置] 原始数据集。应包含 images/ 和 labels/ 子目录
│   └── dataset/               # 🔄 [脚本生成] 经过 data_prepare.py 切分后的标准 YOLO 格式数据集
│       ├── images/            # 存放训练集和验证集的图像
│       │   ├── train/
│       │   └── val/
│       └── labels/            # 存放训练集和验证集的标注文件 (.txt)
│           ├── train/
│           └── val/
├── configs/                   # ⚙️ 配置文件目录
│   ├── data.yaml              # 数据集配置（包含类别名称和数据集路径，由脚本自动更新）
│   └── train_config.yaml      # 训练超参数配置（epochs, batch size, imgsz, 优化器等）
├── src/                       # 🛠️ 核心源代码
│   ├── __init__.py
│   ├── data_prepare.py        # 数据集划分与 data.yaml 生成脚本
│   ├── train.py               # 核心训练脚本
│   ├── val.py                 # 模型验证评估脚本
│   ├── predict.py             # 批量推理与可视化脚本
│   ├── export.py              # 模型权重导出脚本（ONNX, TensorRT, OpenVINO 等）
│   └── utils/                 # 工具类
│       ├── __init__.py
│       ├── helpers.py         # YAML 读取、目录及设备检测等辅助工具
│       └── logger.py          # 终端彩色日志输出工具
├── tests/                     # 🧪 测试用例目录
│   └── smoke_test.py          # 一键集成冒烟测试脚本
├── pyproject.toml             # Python 项目及依赖配置文件
└── README.md                  # 本说明文件
```

---

## 🚀 快速上手指南

### 1. 环境准备

推荐使用 Python 3.11 及以上版本。本项目支持使用 `uv` 或 `pip` 管理环境。

```bash
# 1. 创建虚拟环境
uv venv
# 2. 激活虚拟环境 (Windows)
.venv\Scripts\activate
# 3. 安装依赖包 (开发模式)
uv pip install -e .
# 或使用普通 pip: python -m pip install -e .
```

> [!TIP]
> 如果您有显卡并打算在 GPU 上训练，建议根据您的 CUDA 版本手动重装支持 CUDA 的 PyTorch：
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 2. 数据准备与切分

第一步，您需要将自己收集的原始图片和 YOLO 格式的标签放置到 `data/raw/` 目录下：
- 图片放置到：`data/raw/images/` （支持 `.jpg`, `.png`, `.bmp` 等格式）
- YOLO 格式标签放置到：`data/raw/labels/` （应与图片同名，且为 `.txt` 文件）

然后运行以下命令自动将数据集划分为 **训练集 (80%)** 和 **验证集 (20%)**，并自动生成 `configs/data.yaml`：

```bash
python src/data_prepare.py --raw_dir data/raw --dataset_dir data/dataset --ratio 0.8
```

### 3. 模型训练

训练超参数可在 `configs/train_config.yaml` 中根据需要修改。修改完成后，运行以下命令启动训练：

```bash
python src/train.py --config configs/train_config.yaml --data configs/data.yaml
```

**支持的常用命令行参数：**
- `--epochs`：覆盖配置文件中的训练轮数。例如：`--epochs 10`
- `--batch`：覆盖配置文件中的批次大小。例如：`--batch 8`

训练过程中，所有的日志、图表（如 `loss` 曲线、`PR` 曲线等）和最佳模型权重都会自动保存在 `runs/train/yolo_experiment/` 中。

### 4. 模型评估与验证

当训练结束后，您可以在验证集上评估指定模型权重（例如 `best.pt`）的性能：

```bash
python src/val.py --model runs/train/yolo_experiment/weights/best.pt --data configs/data.yaml
```

运行后会在控制台打印 `Precision`, `Recall`, `mAP@50`, `mAP@50:95` 等关键评估指标，并在 `runs/val/` 下生成混淆矩阵等可视化图表。

### 5. 推理预测

对新的单张图像、图像文件夹或视频文件进行目标检测推理：

```bash
python src/predict.py --model runs/train/yolo_experiment/weights/best.pt --source d:/path/to/test_images/ --conf 0.25
```

预测完成后的标注结果图将保存在 `runs/predict/` 目录中。

### 6. 模型导出

训练好模型后，您可以将其导出为更高效的推理模型格式（如 ONNX、TensorRT 等）：

```bash
# 导出为 ONNX 格式
python src/export.py --model runs/train/yolo_experiment/weights/best.pt --format onnx
# 导出为 TensorRT FP16 格式 (需在相应 GPU 环境中运行)
python src/export.py --model runs/train/yolo_experiment/weights/best.pt --format engine --half
```

---

## 🧪 自动化集成测试

本项目自带一键集成测试脚本。该脚本会自动在工作目录下生成微型的模拟数据集，并完整地调用 **划分、训练 (1 epoch)、评估、推理、导出** 的全部链路。您只需运行以下命令即可检验开发环境和框架是否完全就绪：

```bash
python tests/smoke_test.py
```
若控制台输出 `冒烟测试全部通过！`，说明您随时可以导入真实数据并开展大规模 YOLO 模型的训练了。
