"""
日志工具模块：将控制台输出同时写入日志文件
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional


class TeeLogger:
    """
    将输出同时写入控制台和文件的日志类
    """
    def __init__(self, log_file_path: str):
        """
        初始化日志记录器
        
        Args:
            log_file_path: 日志文件路径
        """
        self.log_file_path = Path(log_file_path)
        # 确保日志文件目录存在
        self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
        # 打开日志文件（追加模式）
        self.log_file = open(self.log_file_path, 'a', encoding='utf-8')
        # 保存原始的stdout和stderr
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        
    def write(self, message: str):
        """
        写入消息到控制台和文件
        """
        # 写入控制台
        self.original_stdout.write(message)
        self.original_stdout.flush()
        # 写入文件
        self.log_file.write(message)
        self.log_file.flush()
        
    def flush(self):
        """
        刷新缓冲区
        """
        self.original_stdout.flush()
        self.log_file.flush()
        
    def close(self):
        """
        关闭日志文件并恢复原始stdout/stderr
        """
        if self.log_file:
            self.log_file.close()
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
        
    def __enter__(self):
        """
        上下文管理器入口
        """
        sys.stdout = self
        sys.stderr = self
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        上下文管理器出口
        """
        self.close()


def setup_logger(output_dir: Optional[str] = None, log_filename: Optional[str] = None) -> TeeLogger:
    """
    设置日志记录器
    
    Args:
        output_dir: 输出目录，如果为None则使用当前目录下的logs文件夹
        log_filename: 日志文件名，如果为None则使用时间戳生成
        
    Returns:
        TeeLogger实例
    """
    if output_dir is None:
        output_dir = Path.cwd() / "logs"
    else:
        output_dir = Path(output_dir) / "logs"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if log_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"train_{timestamp}.log"
    
    log_file_path = output_dir / log_filename
    
    logger = TeeLogger(str(log_file_path))
    logger.__enter__()
    
    return logger
