import os
import argparse
from pathlib import Path
from src.utils.logger import logger

def merge_classes(labels_dir, target_class=0):
    """
    遍历指定目录下的所有 YOLO 格式标签文件，将所有类别 ID 修改为目标类别 ID (默认 0)。
    """
    labels_path = Path(labels_dir)
    if not labels_path.exists() or not labels_path.is_dir():
        logger.error(f"标注目录不存在或不是文件夹: {labels_dir}")
        return
        
    txt_files = list(labels_path.glob("*.txt"))
    if not txt_files:
        logger.warning(f"在 {labels_dir} 中未找到任何 .txt 标签文件！")
        return
        
    logger.info(f"开始处理 {len(txt_files)} 个标签文件，统一合并类别为 {target_class}...")
    
    modified_files_count = 0
    modified_lines_count = 0
    
    for file_path in txt_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                
            new_lines = []
            file_modified = False
            
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    new_lines.append(line)
                    continue
                    
                parts = stripped.split()
                # 检查第一位是否为类别 ID (通常应为整数)
                try:
                    current_class = int(parts[0])
                    if current_class != target_class:
                        parts[0] = str(target_class)
                        new_line = " ".join(parts) + "\n"
                        new_lines.append(new_line)
                        file_modified = True
                        modified_lines_count += 1
                    else:
                        new_lines.append(line)
                except ValueError:
                    # 如果第一个元素不是数字，原样保留以防万一
                    new_lines.append(line)
            
            if file_modified:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.writelines(new_lines)
                modified_files_count += 1
                
        except Exception as e:
            logger.error(f"处理文件 {file_path.name} 时发生错误: {e}")
            
    logger.info("类别合并完成！")
    logger.info(f"  - 共扫描文件数: {len(txt_files)}")
    logger.info(f"  - 修改了类别的文件数: {modified_files_count}")
    logger.info(f"  - 从非{target_class}修改为{target_class}的标注框总数: {modified_lines_count}")

def main():
    parser = argparse.ArgumentParser(description="YOLO 类别合并工具 (将所有类别归并为指定类别)")
    parser.add_argument("--labels_dir", type=str, default="data/origin/labels", help="YOLO 标签目录路径")
    parser.add_argument("--target_class", type=int, default=0, help="合并后的目标类别 ID (默认 0)")
    
    args = parser.parse_args()
    merge_classes(args.labels_dir, args.target_class)

if __name__ == "__main__":
    main()
