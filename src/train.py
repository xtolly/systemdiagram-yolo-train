import os
import argparse
from ultralytics import YOLO
from src.utils.logger import logger
from src.utils.helpers import load_yaml, check_device

def run_training(config_path, data_path, epochs_override=None, batch_override=None):
    """读取配置并执行 YOLO 模型训练"""
    logger.info(f"正在加载训练配置文件: {config_path}")
    cfg = load_yaml(config_path)
    
    # 允许命令行覆盖
    epochs = epochs_override if epochs_override is not None else cfg.get("epochs", 50)
    batch = batch_override if batch_override is not None else cfg.get("batch", 16)
    model_name = cfg.get("model", "yolo26m.pt")
    
    logger.info(f"正在配置数据集路径，使用: {data_path}")
    if not os.path.exists(data_path):
        logger.error(f"数据集配置文件不存在: {data_path}，请先运行 data_prepare.py。")
        return
        
    # 设备检查
    device = check_device(cfg.get("device", 0))
    
    # 初始化 YOLO 模型
    logger.info(f"正在初始化 YOLO 模型: {model_name}")
    try:
        model = YOLO(model_name)
    except Exception as e:
        logger.error(f"模型初始化失败，请检查模型名称或网络连接 (若需在线下载权重): {e}")
        raise e
        
    logger.info("开始 YOLO 训练任务...")
    
    # 构建训练参数，动态支持 train_config.yaml 中配置的所有 YOLO 训练超参数
    train_args = {
        "data": os.path.abspath(data_path),
        "epochs": epochs,
        "batch": batch,
        "device": device,
    }
    
    # 排除不需要作为训练超参数直接传递给 model.train() 的键
    exclude_keys = {"model", "epochs", "batch", "device"}
    for key, val in cfg.items():
        if key not in exclude_keys:
            train_args[key] = val
            
    # 如果指定了 project 路径，转换为绝对路径，避免 YOLO 重复拼接 'runs/detect' 默认前缀
    project_val = train_args.get("project")
    if isinstance(project_val, str) and project_val:
        train_args["project"] = os.path.abspath(project_val)
            
    # 启动训练
    try:
        results = model.train(**train_args)
        logger.info("训练成功完成！")
        project_dir = str(train_args.get("project", "runs/train"))
        name_dir = str(train_args.get("name", "yolo_experiment"))
        logger.info(f"训练日志和模型权重保存在: {os.path.join(project_dir, name_dir)}")
        return results
    except Exception as e:
        logger.error(f"训练过程中发生错误: {e}")
        raise e

def main():
    parser = argparse.ArgumentParser(description="YOLO 训练控制台")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="训练超参数配置文件路径")
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="数据集配置文件路径")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置文件中的训练 epoch 数量")
    parser.add_argument("--batch", type=int, default=None, help="覆盖配置文件中的 batch 数量")
    
    args = parser.parse_args()
    run_training(args.config, args.data, args.epochs, args.batch)

if __name__ == "__main__":
    main()
