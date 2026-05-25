"""
统计模型参数量
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.config_utils import load_config, get_model_loader

def format_number(num):
    """格式化数字，添加千位分隔符"""
    return f"{num:,}"

def format_size_mb(num_params):
    """计算参数量对应的内存大小（MB），假设每个参数4字节（float32）"""
    size_bytes = num_params * 4
    size_mb = size_bytes / (1024 * 1024)
    return f"{size_mb:.2f}"

def count_parameters():
    """统计模型参数量"""
    print("=" * 80)
    print("模型参数量统计")
    print("=" * 80)
    
    # 加载配置
    config_path = project_root / "configs" / "config.toml"
    print(f"\n加载配置文件: {config_path}")
    config = load_config(str(config_path))
    
    # 获取backbone配置
    backbone_name = config['model']['backbone']
    backbone_config = config['backbone_config']['model']
    
    print(f"\nBackbone: {backbone_name}")
    print(f"Backbone配置: {config['model']['backbone_config']}")
    
    # 加载模型
    model_loader = get_model_loader(backbone_name)
    model = model_loader(backbone_config, device='cpu')
    
    # 获取模型信息
    model_info = model.get_model_info()
    
    # 打印配置信息
    print("\n" + "-" * 80)
    print("模型配置:")
    print("-" * 80)
    for key, value in model_info.items():
        if key not in ['total_parameters', 'trainable_parameters']:
            print(f"  {key}: {value}")
    
    # 统计参数量
    total_params = model_info['total_parameters']
    trainable_params = model_info['trainable_parameters']
    non_trainable_params = total_params - trainable_params
    
    print("\n" + "-" * 80)
    print("参数量统计:")
    print("-" * 80)
    print(f"  总参数量:        {format_number(total_params)} ({format_size_mb(total_params)} MB)")
    print(f"  可训练参数:      {format_number(trainable_params)} ({format_size_mb(trainable_params)} MB)")
    print(f"  不可训练参数:    {format_number(non_trainable_params)} ({format_size_mb(non_trainable_params)} MB)")
    print(f"  可训练参数比例:  {trainable_params/total_params*100:.2f}%")
    
    # 按模块统计参数量
    print("\n" + "-" * 80)
    print("按模块统计参数量:")
    print("-" * 80)
    
    module_params = {}
    for name, param in model.named_parameters():
        module_name = name.split('.')[0]
        if module_name not in module_params:
            module_params[module_name] = 0
        module_params[module_name] += param.numel()
    
    # 按参数量排序
    sorted_modules = sorted(module_params.items(), key=lambda x: x[1], reverse=True)
    
    for module_name, param_count in sorted_modules:
        percentage = param_count / total_params * 100
        print(f"  {module_name:30s}: {format_number(param_count):>15s} ({percentage:5.2f}%)")
    
    print("\n" + "=" * 80)
    
    return model_info

if __name__ == '__main__':
    count_parameters()

