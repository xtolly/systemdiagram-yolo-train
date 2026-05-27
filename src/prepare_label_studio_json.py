import os
import json
import base64
import argparse
import sys
from pathlib import Path
from typing import Any, Dict

# 将项目根目录加入到 Python 模块搜索路径中
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.logger import logger
from src.utils.helpers import load_yaml

def yolo_to_label_studio_json(raw_dir, yaml_path, output_json):
    """
    将 YOLO 格式的数据集转换为 Label Studio 支持的 JSON 导入格式。
    为了免去上传图片与配置本地存储的麻烦，图片会被转换为 Base64 编码直接嵌入到 JSON 文件中。
    """
    raw_path = Path(raw_dir)
    images_dir = raw_path / "images"
    labels_dir = raw_path / "labels"
    
    if not images_dir.exists():
        logger.error(f"源数据目录不存在: {images_dir}")
        return
        
    labels_exists = labels_dir.exists()
        
    # 获取类别定义
    class_name = "systemdiagram"
    if os.path.exists(yaml_path):
        try:
            cfg = load_yaml(yaml_path)
            names = cfg.get("names", {})
            if names:
                if 0 in names:
                    class_name = names[0]
                elif "0" in names:
                    class_name = names["0"]
        except Exception as e:
            logger.warning(f"读取 {yaml_path} 失败，将使用默认类别名 '{class_name}': {e}")
            
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP'}
    img_files = [f for f in images_dir.iterdir() if f.suffix in image_extensions]
    
    logger.info(f"开始将 YOLO 数据集转换为 Label Studio Base64 JSON 格式...")
    
    tasks = []
    
    for idx, img_file in enumerate(img_files):
        # 1. 读取图像并转换为 Base64 格式
        try:
            with open(img_file, "rb") as f:
                img_data = f.read()
                
            ext = img_file.suffix.lower()
            mime = "image/png"
            if ext in {'.jpg', '.jpeg'}:
                mime = "image/jpeg"
            elif ext == '.bmp':
                mime = "image/bmp"
                
            base64_str = base64.b64encode(img_data).decode("utf-8")
            image_value = f"data:{mime};base64,{base64_str}"
        except Exception as e:
            logger.error(f"处理图片 {img_file.name} 失败: {e}")
            continue
            
        # 2. 读取并转换对应的 YOLO 标注
        lbl_file = labels_dir / f"{img_file.stem}.txt" if labels_exists else None
        annotations_result = []
        
        if lbl_file and lbl_file.exists():
            try:
                with open(lbl_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                    
                for box_idx, line in enumerate(lines):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 5:
                        # YOLO: class_id x_center y_center width height (归一化到 0-1)
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        
                        # YOLO (中心坐标, 0-1) -> Label Studio (左上角百分比坐标, 0-100)
                        w_ls = w * 100.0
                        h_ls = h * 100.0
                        x_ls = (x_center - w / 2.0) * 100.0
                        y_ls = (y_center - h / 2.0) * 100.0
                        
                        # 坐标越界修正
                        x_ls = max(0.0, min(100.0, x_ls))
                        y_ls = max(0.0, min(100.0, y_ls))
                        w_ls = max(0.0, min(100.0, w_ls))
                        h_ls = max(0.0, min(100.0, h_ls))
                        
                        annotations_result.append({
                            "id": f"box_{box_idx}",
                            "type": "rectanglelabels",
                            "from_name": "label",
                            "to_name": "image",
                            "original_width": 640,  # 图像默认原始尺寸
                            "original_height": 640,
                            "value": {
                                "x": x_ls,
                                "y": y_ls,
                                "width": w_ls,
                                "height": h_ls,
                                "rectanglelabels": [class_name]
                            }
                        })
            except Exception as e:
                logger.error(f"解析标注文件 {lbl_file.name} 失败: {e}")
                
        # 3. 构造任务
        task: Dict[str, Any] = {
            "data": {
                "image": image_value,
                "original_filename": img_file.name  # 记录本地物理文件名，以便在后续导出还原时同名匹配
            }
        }
        # 如果存在标注，将它们归入 annotations 字段（这在导入时会直接生效为“已完成标注”）
        if annotations_result:
            task["annotations"] = [
                {
                    "result": annotations_result
                }
            ]
            
        tasks.append(task)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(img_files):
            logger.info(f"已处理 {idx + 1}/{len(img_files)} 个样本...")
            
    try:
        # 写入 JSON 文件
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False, indent=2)
            
        logger.info(f"转换完成！生成的 JSON 文件保存在: {os.path.abspath(output_json)}")
        logger.info(f"重要提示：在 Label Studio 导入时，您【只需导入该单个 JSON 文件】即可！图片已全部以 Base64 格式内嵌其中，无需上传任何图片文件。")
        logger.info(f"共转换任务数: {len(tasks)}。")
    except Exception as e:
        logger.error(f"写入 JSON 失败: {e}")

def main():
    parser = argparse.ArgumentParser(description="YOLO 数据集转为 Label Studio 统一 JSON 导入工具")
    parser.add_argument("--raw_dir", type=str, default="data/origin", help="包含 images 和 labels 文件夹的原始数据目录")
    parser.add_argument("--yaml_path", type=str, default="configs/data.yaml", help="包含类别定义的 data.yaml 配置文件")
    parser.add_argument("--output_json", type=str, default="data/label_studio_import.json", help="输出的 JSON 导入包路径")
    
    args = parser.parse_args()
    yolo_to_label_studio_json(args.raw_dir, args.yaml_path, args.output_json)

if __name__ == "__main__":
    main()
