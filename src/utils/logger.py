import logging
import sys

# 颜色控制字符
COLOR_RESET = "\033[0m"
COLOR_INFO = "\033[36m"     # 蓝绿色
COLOR_WARNING = "\033[33m"  # 黄色
COLOR_ERROR = "\033[31m"    # 红色
COLOR_SUCCESS = "\033[32m"  # 绿色

class ColoredFormatter(logging.Formatter):
    """自定义带颜色的日志格式化器"""
    def format(self, record):
        # 备份原始级别名，以便修改
        orig_levelname = record.levelname
        
        # 根据日志级别添加颜色
        if record.levelno == logging.INFO:
            record.levelname = f"{COLOR_INFO}{orig_levelname}{COLOR_RESET}"
        elif record.levelno == logging.WARNING:
            record.levelname = f"{COLOR_WARNING}{orig_levelname}{COLOR_RESET}"
        elif record.levelno == logging.ERROR:
            record.levelname = f"{COLOR_ERROR}{orig_levelname}{COLOR_RESET}"
        
        # 格式化消息
        result = super().format(record)
        
        # 恢复原始级别名
        record.levelname = orig_levelname
        return result

def setup_logger(name="YOLO-Train"):
    """配置日志记录器"""
    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.INFO)
    
    # 输出到终端的 Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # 格式定义
    fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"
    
    formatter = ColoredFormatter(fmt, datefmt=date_fmt)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    return logger

# 创建全局 logger 实例
logger = setup_logger()
