import os
import shutil
import numpy as np
import cv2
import sys
from pathlib import Path

# 将 src 添加到 Python 路径
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.logger import logger
from src.data_prepare import split_dataset, update_data_yaml
from src.train import run_training
from src.val import run_validation
from src.predict import run_prediction
from src.export import run_export

def generate_mock_data(raw_dir, num_samples=5):
    """自动生成少量模拟图片和标注以供测试"""
    images_dir = Path(raw_dir) / "images"
    labels_dir = Path(raw_dir) / "labels"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"生成模拟数据到: {raw_dir}")
    
    for i in range(num_samples):
        # 1. 生成 128x128 的随机噪点图片
        img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        
        # 画一些几何形状模拟物体，避免过于单调
        cv2.rectangle(img, (20, 20), (60, 60), (0, 255, 0), -1)
        cv2.circle(img, (90, 90), 20, (0, 0, 255), -1)
        
        img_name = f"mock_img_{i}.jpg"
        img_path = images_dir / img_name
        cv2.imwrite(str(img_path), img)
        
        # 2. 生成同名 YOLO 格式标注文件 (.txt)
        # 格式为: class_id x_center y_center width height (归一化到 0-1)
        # 这里模拟两个目标，框的位置大致对应我们画矩形和圆形的位置
        label_path = labels_dir / f"mock_img_{i}.txt"
        with open(label_path, "w") as f:
            f.write("0 0.3125 0.3125 0.3125 0.3125\n")
            f.write("0 0.7031 0.7031 0.3125 0.3125\n")
            
    logger.info(f"成功生成了 {num_samples} 张模拟图片与标注。")

def clean_up(raw_dir, dataset_dir):
    """清理测试产生的临时文件"""
    for d in [raw_dir, dataset_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)
            logger.info(f"清理临时目录: {d}")

def main():
    logger.info("================== 开始 YOLO 框架冒烟测试 ==================")
    
    # 临时目录定义
    raw_dir = "data/test_raw"
    dataset_dir = "data/test_dataset"
    data_yaml_path = "configs/test_data.yaml"
    
    # 1. 生成模拟数据集
    generate_mock_data(raw_dir, num_samples=5)
    
    # 2. 数据划分与 data.yaml 更新测试
    logger.info("\n--- 步骤 2: 数据划分测试 ---")
    success = split_dataset(raw_dir, dataset_dir, train_ratio=0.8, seed=42)
    if not success:
        logger.error("数据划分步骤失败！")
        sys.exit(1)
        
    update_data_yaml(dataset_dir, data_yaml_path)
    
    # 3. 极简训练测试 (1 epoch)
    logger.info("\n--- 步骤 3: 极简训练测试 (1 Epoch) ---")
    # 为了测试快速，我们指定较小的 imgsz 并只跑 1 个 epoch，且使用 CPU 或特定设备
    try:
        run_training(
            config_path="configs/train_config.yaml",
            data_path=data_yaml_path,
            epochs_override=1,
            batch_override=2
        )
    except Exception as e:
        logger.error(f"训练测试失败: {e}")
        sys.exit(1)
        
    # 查找刚刚训练好的模型路径，应该在 runs/train/yolo_experiment/weights/last.pt
    # 因为配置中 name 默认为 yolo_experiment，可以通过 config 查找
    trained_model_path = "runs/train/yolo_experiment/weights/last.pt"
    if not os.path.exists(trained_model_path):
        logger.error(f"找不到训练好的模型文件: {trained_model_path}")
        sys.exit(1)
        
    # 4. 模型评估验证测试
    logger.info("\n--- 步骤 4: 评估验证测试 ---")
    try:
        run_validation(
            model_path=trained_model_path,
            data_path=data_yaml_path,
            device_setting="cpu" # 验证测试用 cpu 即可
        )
    except Exception as e:
        logger.error(f"评估验证测试失败: {e}")
        sys.exit(1)
        
    # 5. 推理预测测试
    logger.info("\n--- 步骤 5: 推理预测测试 ---")
    test_image = os.path.join(dataset_dir, "images", "val", "mock_img_4.jpg")
    if not os.path.exists(test_image):
        # 随机找一张 val 下的图片
        val_img_dir = os.path.join(dataset_dir, "images", "val")
        if os.path.exists(val_img_dir) and len(os.listdir(val_img_dir)) > 0:
            test_image = os.path.join(val_img_dir, os.listdir(val_img_dir)[0])
            
    try:
        run_prediction(
            model_path=trained_model_path,
            source=test_image,
            conf=0.1,
            device_setting="cpu"
        )
    except Exception as e:
        logger.error(f"推理预测测试失败: {e}")
        sys.exit(1)
        
    # 6. 模型导出测试
    logger.info("\n--- 步骤 6: 模型导出测试 ---")
    try:
        run_export(
            model_path=trained_model_path,
            export_format="onnx"
        )
    except Exception as e:
        logger.error(f"模型导出测试失败: {e}")
        sys.exit(1)
        
    # 7. 清理临时产生的数据集文件
    logger.info("\n--- 步骤 7: 清理测试垃圾文件 ---")
    clean_up(raw_dir, dataset_dir)
    if os.path.exists(data_yaml_path):
        os.remove(data_yaml_path)
        logger.info(f"已删除测试配置文件: {data_yaml_path}")
        
    logger.info("\n================== 冒烟测试全部通过！ ==================")

if __name__ == "__main__":
    main()
