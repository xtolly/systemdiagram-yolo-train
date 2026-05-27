import os
import shutil
import random
import argparse
from pathlib import Path
from src.utils.logger import logger
from src.utils.helpers import ensure_dir, save_yaml, load_yaml

# 支持的图像格式
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP'}

def split_dataset(raw_dir, dataset_dir, train_ratio=0.8, seed=42):
    """
    递归划分原始数据集为 YOLO 训练集和验证集。
    
    支持多批次目录结构，如:
    raw_dir/
      ├── batch_1/
      │     ├── images/
      │     └── labels/
      └── batch_2/
            ├── images/
            └── labels/
    """
    random.seed(seed)
    raw_path = Path(raw_dir)
    
    image_files = []
    image_to_label_map = {}
    
    # 递归搜索所有名为 'images' 的目录
    for root, dirs, files in os.walk(raw_path):
        if Path(root).name == "images":
            images_dir = Path(root)
            labels_dir = images_dir.parent / "labels"
            
            for f in images_dir.iterdir():
                if f.is_file() and f.suffix in IMAGE_EXTENSIONS:
                    image_files.append(f)
                    # 映射其对应的 label 物理路径
                    image_to_label_map[f] = labels_dir / f"{f.stem}.txt"
                    
    if len(image_files) == 0:
        logger.warning(f"在 {raw_dir} 及其子目录中未找到任何图片文件！")
        return False
        
    logger.info(f"共发现 {len(image_files)} 张原始图片，开始进行划分...")
    
    # 乱序
    random.shuffle(image_files)
    
    # 划分点
    split_idx = int(len(image_files) * train_ratio)
    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]
    
    # 定义目标数据集结构
    dst_path = Path(dataset_dir)
    dst_dirs = {
        "train_img": dst_path / "images" / "train",
        "val_img": dst_path / "images" / "val",
        "train_lbl": dst_path / "labels" / "train",
        "val_lbl": dst_path / "labels" / "val"
    }
    
    # 确保目录存在并清理旧数据
    for key, d in dst_dirs.items():
        if d.exists():
            shutil.rmtree(d)
        ensure_dir(d)
        
    # 复制文件的辅助函数
    def copy_subset(images, img_dir, lbl_dir):
        copied_count = 0
        for img_file in images:
            # 复制图片
            dst_img = img_dir / img_file.name
            shutil.copy(img_file, dst_img)
            
            # 获取对应的标注文件路径
            lbl_file = image_to_label_map[img_file]
            if lbl_file.exists():
                dst_lbl = lbl_dir / lbl_file.name
                shutil.copy(lbl_file, dst_lbl)
            else:
                # 若无对应的 txt，生成一个空标注（对于 YOLO 代表背景类）
                with open(lbl_dir / f"{img_file.stem}.txt", "w") as f:
                    pass
            copied_count += 1
        return copied_count

    # 执行复制
    train_count = copy_subset(train_images, dst_dirs["train_img"], dst_dirs["train_lbl"])
    val_count = copy_subset(val_images, dst_dirs["val_img"], dst_dirs["val_lbl"])
    
    logger.info(f"数据划分完成！")
    logger.info(f"  - 训练集: {train_count} 张图片")
    logger.info(f"  - 验证集: {val_count} 张图片")
    
    return True

def update_data_yaml(dataset_dir, data_yaml_path):
    """
    根据实际生成的数据集更新 configs/data.yaml 配置文件中的路径。
    """
    dataset_abs_path = os.path.abspath(dataset_dir)
    
    # 如果原配置文件存在，保留类别 names，只修改 path
    if os.path.exists(data_yaml_path):
        try:
            config_data = load_yaml(data_yaml_path)
        except Exception:
            config_data = {}
    else:
        config_data = {}
        
    config_data["path"] = dataset_abs_path.replace("\\", "/") # YOLO 支持正斜杠，防止 Windows 路径转义问题
    config_data["train"] = "images/train"
    config_data["val"] = "images/val"
    
    if "names" not in config_data or not config_data["names"]:
        config_data["names"] = {0: "target_object"}
        
    save_yaml(config_data, data_yaml_path)
    logger.info(f"已成功更新 YOLO 数据集配置文件: {data_yaml_path}")

def main():
    parser = argparse.ArgumentParser(description="YOLO 数据准备与集划分工具")
    parser.add_argument("--raw_dir", type=str, default="data/raw", help="原始数据目录，内含 images 和 labels 文件夹")
    parser.add_argument("--dataset_dir", type=str, default="data/dataset", help="输出的 YOLO 标准数据集目录")
    parser.add_argument("--ratio", type=float, default=0.8, help="训练集所占比例 (默认 0.8)")
    parser.add_argument("--yaml_path", type=str, default="configs/data.yaml", help="输出的 data.yaml 路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认 42)")
    
    args = parser.parse_args()
    
    success = split_dataset(args.raw_dir, args.dataset_dir, args.ratio, args.seed)
    if success:
        update_data_yaml(args.dataset_dir, args.yaml_path)

if __name__ == "__main__":
    main()
