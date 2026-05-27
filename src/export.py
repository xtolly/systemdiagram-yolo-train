import argparse
import os
from ultralytics import YOLO
from src.utils.logger import logger

def run_export(model_path, export_format="onnx", half=False, int8=False):
    """将 PyTorch YOLO 权重格式导出为其他格式（如 ONNX, TensorRT, OpenVINO 等）"""
    logger.info(f"正在加载待导出的 PyTorch 模型: {model_path}")
    if not os.path.exists(model_path):
        logger.error(f"找不到指定的模型权重文件: {model_path}")
        return
        
    # 加载模型
    model = YOLO(model_path)
    
    logger.info(f"开始导出，格式为: {export_format} (half={half}, int8={int8})...")
    try:
        exported_path = model.export(
            format=export_format,
            half=half,
            int8=int8
        )
        logger.info(f"模型成功导出！")
        logger.info(f"导出的权重保存在: {exported_path}")
        return exported_path
    except Exception as e:
        logger.error(f"模型导出过程中发生错误: {e}")
        logger.error("请检查当前环境中是否安装了该导出格式所需的依赖库（如: onnx, onnxruntime, tensorrt 等）。")
        raise e

def main():
    parser = argparse.ArgumentParser(description="YOLO 模型导出控制台")
    parser.add_argument("--model", type=str, required=True, help="待导出的模型权重文件路径 (.pt)")
    parser.add_argument("--format", type=str, default="onnx", 
                        choices=["onnx", "engine", "openvino", "tflite", "torchscript"], 
                        help="导出的目标格式 (默认 onnx)")
    parser.add_argument("--half", action="store_true", help="是否采用半精度 FP16 导出（某些格式如 ONNX/Engine 适用）")
    parser.add_argument("--int8", action="store_true", help="是否采用 INT8 量化")
    
    args = parser.parse_args()
    run_export(args.model, args.format, args.half, args.int8)

if __name__ == "__main__":
    main()
