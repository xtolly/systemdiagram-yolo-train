import os
import json
import argparse
import sys
from pathlib import Path

# 将项目根目录加入到 Python 模块搜索路径中
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.logger import logger

def parse_label_studio_json(json_path, raw_dir):
    """
    解析从 Label Studio 导出的 JSON 标注文件，
    提取其中的矩形框并换算为 YOLO 格式坐标，
    最后在 raw_dir/labels/ 目录下生成同名 .txt 标注文件。
    """
    raw_path = Path(raw_dir)
    labels_dir = raw_path / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    if not os.path.exists(json_path):
        logger.error(f"错误: 找不到指定的 JSON 文件: {json_path}")
        return
        
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
    except Exception as e:
        logger.error(f"读取或解析 JSON 失败: {e}")
        return
        
    logger.info(f"开始从 Label Studio 导出数据中提取 YOLO 坐标...")
    
    success_count = 0
    box_count = 0
    
    import re
    
    # 递归搜索文件所在图像目录的辅助函数（大小写不敏感，并返回本地真实的文件名）
    def find_image_folder(filename, search_path):
        target = filename.lower()
        for root, dirs, files in os.walk(search_path):
            for f in files:
                if f.lower() == target:
                    return Path(root), f
        return None, None

    def clean_label_studio_filename(filename):
        """
        尝试剥离 Label Studio 自动附加的各种哈希或 UUID 前缀，还原出本地原始文件名。
        """
        # 1. 匹配 36 位标准 UUID 前缀：xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx-
        uuid_pattern = re.compile(r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}-')
        if uuid_pattern.match(filename):
            return uuid_pattern.sub('', filename, count=1)
            
        # 2. 匹配 8 位哈希前缀：xxxxxxxx-
        hash_pattern = re.compile(r'^[0-9a-fA-F]{8}-')
        if hash_pattern.match(filename):
            return hash_pattern.sub('', filename, count=1)
            
        # 3. 兜底：如果包含连字符，且前半部分是随机十六进制哈希，仅剥离第一个连字符前面的内容
        if "-" in filename:
            parts = filename.split("-", 1)
            if re.match(r'^[0-9a-fA-F]{3,15}$', parts[0]):
                return parts[1]
                
        return filename

    for task in tasks:
        # 1. 提取可能包含 Label Studio 前缀的文件名
        raw_filename = None
        data_sec = task.get("data", {})
        
        # 优先使用我们注入的原始文件名
        if "original_filename" in data_sec:
            raw_filename = data_sec["original_filename"]
            
        # 其次使用 file_upload 字段（直接上传图片时 Label Studio 会写入此字段）
        if not raw_filename and "file_upload" in task:
            raw_filename = task["file_upload"]
            
        # 最后兜底解析 image 的 URL
        if not raw_filename:
            image_val = data_sec.get("image", "")
            if image_val and not image_val.startswith("data:"):
                raw_filename = os.path.basename(image_val)
                
        if not raw_filename:
            continue
            
        # 自动定位原图在 data/origin 的哪个子目录 (如 data/origin/batch_20260527/images/)
        img_parent_dir = None
        matched_filename = None
        
        # 策略 A：直接使用 raw_filename 在本地精确匹配
        img_parent_dir, matched_filename = find_image_folder(raw_filename, raw_path)
        
        # 策略 B：如果匹配不到，尝试剥离 Label Studio 自动添加的哈希前缀后再次搜索
        if not img_parent_dir:
            cleaned_filename = clean_label_studio_filename(raw_filename)
            if cleaned_filename != raw_filename:
                img_parent_dir, matched_filename = find_image_folder(cleaned_filename, raw_path)
                
        if img_parent_dir and matched_filename is not None:
            # 找到原图目录，写在与其同级的 labels/ 下
            target_labels_dir = img_parent_dir.parent / "labels"
            stem = Path(matched_filename).stem
        else:
            # 若没找到（比如全新加入），写在默认的 labels 目录
            target_labels_dir = labels_dir
            stem = Path(clean_label_studio_filename(raw_filename)).stem
            logger.warning(f"[WARNING] 未在本地找到图片 '{raw_filename}' 的匹配文件，将在默认 labels 目录生成标注: {stem}.txt")
            
        target_labels_dir.mkdir(parents=True, exist_ok=True)
        lbl_file = target_labels_dir / f"{stem}.txt"
        
        # 2. 读取标注（annotations）
        annotations = task.get("annotations", [])
        if not annotations:
            # 兼容 predictions 导出
            annotations = task.get("predictions", [])
            
        if not annotations:
            # 若没有任何标注信息，生成空的 txt 代表背景类
            with open(lbl_file, "w", encoding="utf-8") as f:
                pass
            success_count += 1
            continue
            
        # 获取第一组标注
        results = annotations[0].get("result", [])
        lines = []
        
        for res in results:
            if res.get("type") == "rectanglelabels":
                val = res.get("value", {})
                
                # 获取百分比坐标值 (0-100)
                x_ls = val.get("x", 0.0)
                y_ls = val.get("y", 0.0)
                w_ls = val.get("width", 0.0)
                h_ls = val.get("height", 0.0)
                
                # Label Studio (左上角百分比, 0-100) -> YOLO (中心归一化坐标, 0-1)
                w = w_ls / 100.0
                h = h_ls / 100.0
                x_center = (x_ls / 100.0) + (w / 2.0)
                y_center = (y_ls / 100.0) + (h / 2.0)
                
                # 约束
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                
                # 配电箱系统图统一类别 ID 为 0
                class_id = 0
                
                lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                box_count += 1
                
        # 写入原始 labels 文件
        with open(lbl_file, "w", encoding="utf-8") as f:
            f.writelines(lines)
            
        success_count += 1
        
    logger.info(f"解析成功！")
    logger.info(f"  - 共解析任务数: {len(tasks)}")
    logger.info(f"  - 生成/同步标注文件: {success_count} 个")
    logger.info(f"  - 共提取有效检测框: {box_count} 个")

def main():
    print("==================================================")
    print("       Label Studio 标注数据本地同步工具")
    print("==================================================")
    print()
    
    # 1. 获取并处理 JSON 路径
    json_path = input("请输入或拖入 Label Studio 导出的 JSON 文件路径: ").strip()
    # 自动剥离 Windows 拖入文件时可能产生的双引号或单引号
    if json_path.startswith(('"', "'")) and json_path.endswith(('"', "'")):
        json_path = json_path[1:-1]
        
    while not json_path or not os.path.exists(json_path):
        if not json_path:
            print("[错误] 路径不能为空，请重新输入！")
        else:
            print(f"[错误] 找不到指定的文件: {json_path}，请确认路径是否正确！")
        json_path = input("请重新输入或拖入 JSON 文件路径: ").strip()
        if json_path.startswith(('"', "'")) and json_path.endswith(('"', "'")):
            json_path = json_path[1:-1]
            
    # 2. 获取输出目录
    raw_dir = input("请输入要同步的本地原始数据目录 (直接回车默认 data/origin): ").strip()
    if not raw_dir:
        raw_dir = "data/origin"
        
    print()
    parse_label_studio_json(json_path, raw_dir)

if __name__ == "__main__":
    main()
