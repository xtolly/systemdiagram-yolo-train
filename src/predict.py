import argparse
import os
from ultralytics import YOLO
from src.utils.logger import logger
from src.utils.helpers import check_device

def run_prediction(model_path, source, conf=0.25, iou=0.45, device_setting=0, save_txt=False):
    """使用 YOLO 模型在指定的源数据（图像/文件夹）上运行推理预测"""
    logger.info(f"正在加载模型权重进行预测: {model_path}")
    if not os.path.exists(model_path):
        logger.error(f"找不到指定的模型权重文件: {model_path}")
        return
        
    if not os.path.exists(source):
        logger.error(f"找不到指定的输入源文件/目录: {source}")
        return
        
    device = check_device(device_setting)
    
    # 加载模型
    model = YOLO(model_path)
    
    logger.info(f"开始推理，输入源: {source}")
    try:
        results = model.predict(
            source=source,
            conf=conf,
            iou=iou,
            device=device,
            save=True,          # 保存可视化图片
            save_txt=save_txt,  # 是否保存检测框坐标的文本文件
            project="runs/predict",
            name="prediction_run"
        )
        
        # 统计检测数量
        total_objects = 0
        for r in results:
            if r.boxes is not None:
                total_objects += len(r.boxes)
            
        logger.info(f"推理成功完成！")
        logger.info(f"  - 处理了 {len(results)} 张图像")
        logger.info(f"  - 共检测到 {total_objects} 个目标物体")
        
        # 输出保存位置。Ultralytics 会打印保存路径，通常在 runs/predict/prediction_run 中
        if len(results) > 0:
            # 找到输出的保存目录
            save_dir = getattr(results[0], "save_dir", "runs/predict/prediction_run")
            logger.info(f"预测可视化图片已保存至: {save_dir}")
            
        return results
    except Exception as e:
        logger.error(f"推理过程中发生错误: {e}")
        raise e

def main():
    parser = argparse.ArgumentParser(description="YOLO 批量推理预测控制台")
    parser.add_argument("--model", type=str, required=True, help="训练好的模型权重文件路径 (.pt)")
    parser.add_argument("--source", type=str, required=True, help="待检测的图像、视频路径或图像目录路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (默认 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IOU 阈值 (默认 0.45)")
    parser.add_argument("--device", default="0", help="使用的设备，如 0 或 'cpu'")
    parser.add_argument("--save_txt", action="store_true", help="是否保存带检测框坐标的 .txt 文件")
    
    args = parser.parse_args()
    run_prediction(args.model, args.source, args.conf, args.iou, args.device, args.save_txt)

if __name__ == "__main__":
    main()
