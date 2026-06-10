import argparse
import os
from ultralytics import YOLO
import sys
from pathlib import Path

# 将项目根目录加入到 Python 模块搜索路径中
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.logger import logger
from src.utils.helpers import check_device, load_yaml

def run_validation(model_path, data_path, device_setting=0):
    """在验证集上评估指定的 YOLO 模型权重"""
    logger.info(f"正在加载待评估的模型权重: {model_path}")
    if not os.path.exists(model_path):
        logger.error(f"找不到指定的模型权重文件: {model_path}")
        return
        
    if not os.path.exists(data_path):
        logger.error(f"找不到数据集配置文件: {data_path}")
        return
        
    device = check_device(device_setting)
    
    # 加载模型
    model = YOLO(model_path)
    
    logger.info("开始在验证集上运行评估...")
    try:
        metrics = model.val(
            data=os.path.abspath(data_path),
            imgsz=640,
            device=device,
            plots=True
        )
        
        # 提取关键性能指标
        # 针对目标检测的常见指标
        map50 = metrics.results_dict.get("metrics/mAP50(B)", 0.0)
        map50_95 = metrics.results_dict.get("metrics/mAP50-95(B)", 0.0)
        precision = metrics.results_dict.get("metrics/precision(B)", 0.0)
        recall = metrics.results_dict.get("metrics/recall(B)", 0.0)
        
        logger.info("================ 验证指标结果 ================")
        logger.info(f"Precision (精确率): {precision:.4f}")
        logger.info(f"Recall (召回率):    {recall:.4f}")
        logger.info(f"mAP@50:            {map50:.4f}")
        logger.info(f"mAP@50:95:         {map50_95:.4f}")
        logger.info("==============================================")
        logger.info(f"验证结果和相关混淆矩阵、PR 曲线图等保存在: {metrics.save_dir}")
        return metrics
    except Exception as e:
        logger.error(f"评估过程中发生错误: {e}")
        raise e

def main():
    parser = argparse.ArgumentParser(description="YOLO 验证与指标评估控制台")
    parser.add_argument("--model", type=str, default="runs/train/yolo_experiment/weights/best.pt", help="训练好的模型权重文件路径 (.pt)")
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="数据集配置文件路径 (.yaml)")
    parser.add_argument("--device", default="0", help="使用的设备，如 0 或 'cpu'")
    
    args = parser.parse_args()
    run_validation(args.model, args.data, args.device)

if __name__ == "__main__":
    main()
