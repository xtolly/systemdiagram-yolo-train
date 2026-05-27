import os
import yaml
import torch
from pathlib import Path
from src.utils.logger import logger

def load_yaml(yaml_path):
    """加载 YAML 配置文件"""
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            return data
    except Exception as e:
        logger.error(f"无法读取 YAML 配置文件 {yaml_path}: {e}")
        raise e

def save_yaml(data, yaml_path):
    """保存 YAML 配置文件"""
    try:
        # 确保父目录存在
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
        logger.info(f"配置文件已保存至: {yaml_path}")
    except Exception as e:
        logger.error(f"无法写入 YAML 配置文件 {yaml_path}: {e}")
        raise e

def ensure_dir(dir_path):
    """确保目录存在"""
    path = Path(dir_path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"创建目录: {path.resolve()}")
    return path

def check_device(device_setting):
    """检查并确认执行设备（CPU/GPU）"""
    if str(device_setting).lower() == 'cpu':
        logger.info("使用设备: CPU")
        return 'cpu'
    
    if torch.cuda.is_available():
        num_devices = torch.cuda.device_count()
        logger.info(f"检测到 {num_devices} 个可用的 CUDA 设备。")
        # 如果是整数
        try:
            dev_idx = int(device_setting)
            if dev_idx < num_devices:
                logger.info(f"使用指定的 GPU 设备: cuda:{dev_idx} ({torch.cuda.get_device_name(dev_idx)})")
                return dev_idx
        except ValueError:
            pass
        
        logger.info("使用默认 GPU 设备: cuda:0")
        return 0
    else:
        logger.warning("未检测到可用的 GPU/CUDA。将回退到 CPU 训练！")
        return 'cpu'
