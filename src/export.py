import argparse
import os
from ultralytics import YOLO
import sys
from pathlib import Path

# 将项目根目录加入到 Python 模块搜索路径中
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.logger import logger

def run_export(model_path, export_format="onnx", half=False, int8=False, imgsz=640, dynamic=True):
    """将 PyTorch YOLO 权重格式导出为其他格式（如 ONNX, TensorRT, OpenVINO 等）"""
    logger.info(f"正在加载待导出的 PyTorch 模型: {model_path}")
    if not os.path.exists(model_path):
        logger.error(f"找不到指定的模型权重文件: {model_path}")
        return
        
    # 加载模型
    model = YOLO(model_path)
    
    logger.info(f"开始导出，格式为: {export_format} (half={half}, int8={int8}, imgsz={imgsz}, dynamic={dynamic})...")
    try:
        export_args = {
            "format": export_format,
            "half": half,
            "int8": int8,
            "dynamic": dynamic,
            "imgsz": imgsz
        }
        exported_path = model.export(**export_args)
        logger.info(f"模型成功导出！")
        logger.info(f"导出的权重保存在: {exported_path}")
        return exported_path
    except Exception as e:
        logger.error(f"模型导出过程中发生错误: {e}")
        logger.error("请检查当前环境中是否安装了该导出格式所需的依赖库（如: onnx, onnxruntime, tensorrt 等）。")
        raise e

def main():
    parser = argparse.ArgumentParser(description="YOLO 模型导出控制台")
    parser.add_argument("--model", type=str, default="best.pt", help="待导出的模型权重文件路径 (.pt)")
    parser.add_argument("--format", type=str, default="onnx", 
                        choices=["onnx", "engine", "openvino", "tflite", "torchscript"], 
                        help="导出的目标格式 (默认 onnx)")
    parser.add_argument("--half", action="store_true", help="是否采用半精度 FP16 导出（某些格式如 ONNX/Engine 适用）")
    parser.add_argument("--int8", action="store_true", help="是否采用 INT8 量化")
    parser.add_argument("--imgsz", type=int, default=640, help="导出模型的输入图片尺寸 (默认 640)")
    parser.add_argument("--dynamic", action=argparse.BooleanOptionalAction, default=True, help="是否采用动态输入尺寸导出 ONNX 格式 (适用于切片预测等场景，默认 True)")
    
    args = parser.parse_args()
    run_export(
        model_path=args.model,
        export_format=args.format,
        half=args.half,
        int8=args.int8,
        imgsz=args.imgsz,
        dynamic=args.dynamic
    )

if __name__ == "__main__":
    main()
