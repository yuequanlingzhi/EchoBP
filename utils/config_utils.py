"""
配置工具模块：包含配置文件加载相关的函数
"""

from pathlib import Path
from typing import Dict, Any, Optional

try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # tomli for older Python
    except ImportError:
        try:
            import toml as tomllib  # toml library
        except ImportError:
            raise ImportError("需要安装toml库: pip install tomli 或 pip install toml")


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    加载TOML配置文件
    
    Args:
        config_path: 配置文件路径，如果为None则使用默认路径
        
    Returns:
        配置字典
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent / "configs" / "config.toml"
    else:
        config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'rb') as f:
        config = tomllib.load(f)
    
    # 加载backbone配置
    backbone_name = config['model']['backbone']
    backbone_config_path = config_path.parent / config['model']['backbone_config']
    
    if not backbone_config_path.exists():
        raise FileNotFoundError(f"Backbone配置文件不存在: {backbone_config_path}")
    
    with open(backbone_config_path, 'rb') as f:
        backbone_config = tomllib.load(f)
    
    # 合并配置
    config['backbone_config'] = backbone_config
    
    return config


def get_model_loader(backbone_name: str):
    """
    根据backbone名称获取模型配置加载函数
    
    Args:
        backbone_name: backbone名称（如 'lstmBP', 'rnnBP', 'transformerBP', 'resnet1dBP', 'aebp', 'myBP', 'echoBP'）
        
    Returns:
        模型配置加载函数（load_config）
    """
    if backbone_name == 'lstmBP':
        from models.backbone.lstmBP import load_config
        return load_config
    elif backbone_name == 'rnnBP':
        from models.backbone.rnnBP import load_config
        return load_config
    elif backbone_name == 'transformerBP':
        from models.backbone.transformerBP import load_config
        return load_config
    elif backbone_name == 'resnet1dBP':
        from models.backbone.resnet1dBP import load_config
        return load_config
    elif backbone_name == 'aeBP':
        from models.backbone.aeBP import load_config
        return load_config
    elif backbone_name == 'myBP':
        from models.backbone.myBP import load_config
        return load_config
    elif backbone_name == 'echoBP':
        from models.backbone.echoBP import load_config
        return load_config
    elif backbone_name == 'echoBPv2':
        from models.backbone.echoBPv2 import load_config
        return load_config
    elif backbone_name == 'resnet2dBP':
        from models.backbone.resnet2dBP import load_config
        return load_config
    elif backbone_name == 'vitBP':
        from models.backbone.vitBP import load_config
        return load_config
    else:
        raise ValueError(f"未知的backbone: {backbone_name}. 请确保在models/backbone/目录下有对应的文件")

