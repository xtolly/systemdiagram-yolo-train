import os
import re
import uuid
import argparse
import sys
from pathlib import Path

# 将项目根目录加入到 Python 模块搜索路径中
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.logger import logger

def rename_dataset_to_uuid(raw_dir):
    """
    遍历 raw_dir 下的 images 和 labels 目录，
    将所有不符合 8 位 UUID (十六进制) 命名规范的文件，
    重命名为唯一的 8 位 UUID，并保持图像和标注文件名的一致性。
    """
    images_dir = Path(raw_dir) / "images"
    labels_dir = Path(raw_dir) / "labels"
    
    if not images_dir.exists() or not labels_dir.exists():
        logger.error(f"错误: 找不到指定的图像或标注目录: {images_dir} / {labels_dir}")
        return
        
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP'}
    image_files = [f for f in images_dir.iterdir() if f.suffix in image_extensions]
    
    # 8位UUID十六进制正则表达式
    uuid_pattern = re.compile(r"^[0-9a-fA-F]{8}$")
    
    # 收集当前已有的所有文件名以防止重名冲突
    existing_names = {f.stem for f in images_dir.iterdir()}
    generated_names = set()
    
    rename_queue = []
    
    for img_file in image_files:
        stem = img_file.stem
        
        # 如果当前名字已经是 8 位 UUID 格式，跳过
        if uuid_pattern.match(stem):
            continue
            
        # 生成一个新的、独一无二的 8 位 UUID
        new_stem = None
        while True:
            candidate = uuid.uuid4().hex[:8]
            if candidate not in existing_names and candidate not in generated_names:
                new_stem = candidate
                generated_names.add(candidate)
                break
                
        # 检查是否有对应的 .txt 标注文件
        lbl_file = labels_dir / f"{stem}.txt"
        
        rename_queue.append({
            "old_img": img_file,
            "new_img": images_dir / f"{new_stem}{img_file.suffix}",
            "old_lbl": lbl_file if lbl_file.exists() else None,
            "new_lbl": labels_dir / f"{new_stem}.txt"
        })
        
    if not rename_queue:
        logger.info("未发现命名不统一的文件，所有数据文件均已符合 8 位 UUID 规范。")
        return
        
    logger.info(f"发现 {len(rename_queue)} 组文件命名不符合规范，正在进行重命名...")
    
    success_count = 0
    for item in rename_queue:
        try:
            # 重命名图片
            os.rename(item["old_img"], item["new_img"])
            
            # 重命名对应的标注文件 (若存在)
            if item["old_lbl"] and item["old_lbl"].exists():
                os.rename(item["old_lbl"], item["new_lbl"])
            else:
                # 若无对应的 txt，生成一个空标注（对于 YOLO 代表背景类）
                with open(item["new_lbl"], "w", encoding="utf-8") as f:
                    pass
                    
            success_count += 1
        except Exception as e:
            logger.error(f"重命名组 {item['old_img'].name} 时失败: {e}")
            
    logger.info(f"重命名操作已完成！成功统一了 {success_count} 组文件的命名。")

def main():
    parser = argparse.ArgumentParser(description="YOLO 原始数据集文件名统一为 8 位 UUID 工具")
    parser.add_argument("--raw_dir", type=str, default="data/origin", help="包含 images 和 labels 文件夹的原始数据目录")
    
    args = parser.parse_args()
    rename_dataset_to_uuid(args.raw_dir)

if __name__ == "__main__":
    main()
