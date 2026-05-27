# YOLOv26 配电箱一次系统图检测 - 标注与增量训练工作流手册

本文档固化了本项目中**批次化数据导入、Label Studio 增量标注、本地标签递归同步、多目录数据集自动切分、YOLOv26 重新训练**的完整闭环工作流。

当你在不同阶段收集到新的图纸时，通过**按日期/批次建目录**存放，可以避免每次打包全部数据（大大缩小 JSON 体积，防止 Label Studio 上传卡顿），并且实现自动化闭环。

---

## 🔄 增量目录闭环图示

```text
 ┌─────────────────┐       ┌─────────────────┐       ┌──────────────────┐
 │  按批次新建目录  ├──────>│ 只打包当前批次  ├──────>│   Label Studio   │
 │(data/origin/批次)│       │ JSON (小体积)   │       │ (一键上传开始标注)│
 └─────────────────┘       └─────────────────┘       └─────────┬────────┘
                                                               │
 ┌─────────────────┐       ┌─────────────────┐       ┌─────────▼────────┐
 │ 启动 YOLO 训练   │<──────│ 运行切分脚本    │<──────│ 导出整个项目JSON │
 │ (一键训练v26模型)│       │ (递归合并且打散) │       │ (递归自动写回批次)│
 └─────────────────┘       └─────────────────┘       └──────────────────┘
```

---

## 📁 增量数据目录设计

为了方便管理，我们在 `data/origin/` 下采取**按批次新建目录**的架构。每一次新增图纸，都应该为其新建一个独立的文件夹：

```text
data/origin/
├── batch_20260527/         <-- 新增批次 A 目录
│   ├── images/             <-- 存放该批次的图片
│   └── labels/             <-- 存放该批次的标注 (.txt)
├── batch_20260528/         <-- 新增批次 B 目录
│   ├── images/
│   └── labels/
└── images/                 <-- 兼容项目初期未分批次的老图纸
└── labels/                 <-- 兼容项目初期未分批次的老标注
```

---

## 🛠️ 增量标注与训练标准流程 (SOP)

### 第一阶段：放入新图纸与规范化命名

当你今天收集到了 50 张新图纸并准备开始标注：

1. **新建批次文件夹**：
   在 `data/origin/` 下新建一个命名为 `batch_当前日期` 的文件夹。在其下创建 `images` 和 `labels` 两个子目录：
   - 把 50 张新图纸放入：`data/origin/batch_20260527/images/`
   - 若有历史遗留的标注文件，放入：`data/origin/batch_20260527/labels/`
2. **规范化命名（限制在该批次下）**：
   运行以下命令，指定 `--raw_dir` 参数为当前新批次。它会自动把新图纸及其标签重命名为随机且唯一的 8 位 UUID，**绝不会影响或污染你其它批次下的数据**：
   ```bash
   python src/rename_dataset.py --raw_dir data/origin/batch_20260527
   ```

---

### 第二阶段：在 Label Studio 中开展增量标注

由于采用了批次阻断，你每次只需要在 Label Studio 中标注当前这批新的图纸，**无需打包全部历史图片，极大地缩减了上传包的体积**：

1. **生成当前批次的导入 JSON**：
   运行以下命令，指定目标目录为当前新批次。这只会将当前这 50 张图片和它们已有的标注转换为 Base64 嵌入 JSON，文件极小，上传完全不卡顿：
   ```bash
   python src/prepare_label_studio_json.py --raw_dir data/origin/batch_20260527
   ```
   *生成的包路径为：`data/label_studio_import.json`*。
2. **双击启动 Label Studio**：
   双击运行项目根目录下的 **[start_label_studio.bat](file:///d:/Documents/Code/ai/systemdiagram-yolo-train/start_label_studio.bat)**，在浏览器中访问：`http://localhost:8080`。
3. **上传并标注**：
   * 在 Label Studio 里新建项目（或在现有项目里追加）。
   * 点击 **Import**，**仅将 `data/label_studio_import.json` 这一个文件拖入网页上传**。
   * 开始针对当前批次拉框标注。

---

### 第三阶段：标注成果自动写回对应批次目录

标注完成后，我们需要把在网页上画好的框同步回本地对应的 `labels/` 目录下。你**不需要**记住哪个图纸属于哪个批次，脚本会自动进行全局检索：

1. **从网页端导出 JSON**：
   * 在项目右上角点击 **Export**。
   * 格式**选择第一项 JSON** 导出下载（*得到如 `project-xx-at-xxxx.json` 的文件*）。
2. **运行同步解析脚本（零配置，自动写回）**：
   直接运行同步脚本：
   ```bash
   python src/parse_label_studio_json.py
   ```
   * 按照终端提示，**直接拖入你下载的那个 JSON 文件并回车**，默认输出目录敲回车（即 `data/origin`）。
   * **自动匹配机制**：脚本会自动在 `data/origin` 的**所有子文件夹**中深度搜索图纸。一旦在 `data/origin/batch_20260527/images/` 找到了对应的图片，它就会自动将换算后的 YOLO 标注 `.txt` 写入并更新到 **`data/origin/batch_20260527/labels/`** 下。完美实现了“哪里取图，写回哪里”的精准无感同步！

---

### 第四阶段：切分数据并启动重新训练

当你将最新的标注数据落盘后，即可一键切分多目录数据并开始新一轮的训练：

1. **一键递归划分数据集**：
   运行以下命令。划分脚本现在**已升级为递归搜索模式**。它会自动遍历扫描 `data/origin/` 下**所有子批次目录**中的 `images` 文件夹，将它们全部汇总、随机打散，并按 **80% 训练集、20% 验证集** 的比例拷贝到 `data/dataset` 训练目录中，同时自动维护更新 `configs/data.yaml`：
   ```bash
   python -m src.data_prepare --raw_dir data/origin --dataset_dir data/dataset --ratio 0.8
   ```
2. **启动 YOLOv26 重新训练**：
   ```bash
   python -m src.train --config configs/train_config.yaml --data configs/data.yaml
   ```

---

## 💡 标注与训练小贴士 (Tips)
* **不要手动修改 `data/dataset`**：再次强调，YOLO 训练读取的 `data/dataset` 目录只由 `data_prepare.py` 写入。你在本地唯一的修改入口是 `data/origin/`。
* **增量标注时无需删除旧项目**：你可以持续在 Label Studio 中新建不同的项目（每个项目只做这批 50 张新图的标注），最后只导出对应的 `project-xx-at-xxx.json`，运行解析脚本能精准写回它应属的那个日期批次目录下。
* **删除或修改历史标注**：如果你要修改历史批次里的图片标注，可以把那张老图片所属的子目录重新用 `prepare_label_studio_json.py` 打包导入，在页面上修改，导出 JSON 运行同步脚本，它依然能够精确找到原老目录的 `labels` 路径并予以覆盖更新。
