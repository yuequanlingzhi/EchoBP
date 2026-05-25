"""
检查点工具模块：包含模型检查点保存和加载相关的函数
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from typing import Optional, Dict, Any, Union
import shutil


def get_contrastive_weights_path(
    base_dir: Union[str, Path],
    backbone_name: str,
    input_channels: int,
    base_channels: int,
    contrastive_weights_dir: str = "contrastive_weights",
    enable_downsample: bool = False,
    downsample_factor: int = 1
) -> Path:
    """
    生成对比学习权重文件路径
    
    Args:
        base_dir: 基础目录（通常是output_dir）
        backbone_name: backbone名称
        input_channels: 输入通道数
        base_channels: 基础通道数
        contrastive_weights_dir: 对比学习权重目录名
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        
    Returns:
        权重文件路径
    """
    base_dir = Path(base_dir)
    weights_dir = base_dir / contrastive_weights_dir
    weights_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成文件名：backbone_input_channels_base_channels[_ds{downsample_factor}].pth
    # 如果启用降采样，在文件名中包含降采样倍率
    if enable_downsample and downsample_factor > 1:
        filename = f"{backbone_name}_in{input_channels}_base{base_channels}_ds{downsample_factor}.pth"
    else:
        filename = f"{backbone_name}_in{input_channels}_base{base_channels}.pth"
    return weights_dir / filename


def save_contrastive_weights(
    model: nn.Module,
    base_dir: Union[str, Path],
    backbone_name: str,
    input_channels: int,
    base_channels: int,
    contrastive_weights_dir: str = "contrastive_weights",
    enable_downsample: bool = False,
    downsample_factor: int = 1,
    additional_info: Optional[Dict[str, Any]] = None
):
    """
    保存对比学习权重
    
    Args:
        model: 模型
        base_dir: 基础目录（通常是output_dir）
        backbone_name: backbone名称
        input_channels: 输入通道数
        base_channels: 基础通道数
        contrastive_weights_dir: 对比学习权重目录名
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        additional_info: 额外的信息字典（如训练历史等）
    """
    weights_path = get_contrastive_weights_path(
        base_dir, backbone_name, input_channels, base_channels, 
        contrastive_weights_dir, enable_downsample, downsample_factor
    )
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'backbone': backbone_name,
        'input_channels': input_channels,
        'base_channels': base_channels,
        'enable_downsample': enable_downsample,
        'downsample_factor': downsample_factor,
    }
    
    if additional_info is not None:
        checkpoint.update(additional_info)
    
    torch.save(checkpoint, weights_path)
    print(f"对比学习权重已保存到: {weights_path}")
    if enable_downsample:
        print(f"  降采样配置: enable_downsample={enable_downsample}, downsample_factor={downsample_factor}")


def load_contrastive_weights(
    model: nn.Module,
    base_dir: Union[str, Path],
    backbone_name: str,
    input_channels: int,
    base_channels: int,
    contrastive_weights_dir: str = "contrastive_weights",
    enable_downsample: bool = False,
    downsample_factor: int = 1,
    device: Optional[torch.device] = None,
    pretrained_path: Optional[Union[str, Path]] = None
) -> bool:
    """
    加载对比学习权重
    
    Args:
        model: 模型
        base_dir: 基础目录（通常是output_dir）
        backbone_name: backbone名称
        input_channels: 输入通道数
        base_channels: 基础通道数
        contrastive_weights_dir: 对比学习权重目录名
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        device: 设备
        pretrained_path: 指定的权重文件路径（可选），如果提供，会先尝试加载该路径
        
    Returns:
        是否成功加载权重
    """
    # 如果指定了路径，先尝试加载该路径的权重
    if pretrained_path:
        pretrained_path = Path(pretrained_path)
        if pretrained_path.exists():
            print(f"尝试加载指定路径的对比学习权重: {pretrained_path}")
            if _load_contrastive_weights_from_path(
                model, pretrained_path, backbone_name, input_channels, base_channels,
                enable_downsample, downsample_factor, device
            ):
                return True
            else:
                print(f"指定路径的权重文件不匹配，将尝试自动查找...")
        else:
            print(f"指定的权重文件路径不存在: {pretrained_path}，将尝试自动查找...")
    
    # 自动查找默认位置的权重文件
    weights_path = get_contrastive_weights_path(
        base_dir, backbone_name, input_channels, base_channels, 
        contrastive_weights_dir, enable_downsample, downsample_factor
    )
    
    if not weights_path.exists():
        return False
    
    return _load_contrastive_weights_from_path(
        model, weights_path, backbone_name, input_channels, base_channels,
        enable_downsample, downsample_factor, device
    )


def _load_contrastive_weights_from_path(
    model: nn.Module,
    weights_path: Path,
    backbone_name: str,
    input_channels: int,
    base_channels: int,
    enable_downsample: bool,
    downsample_factor: int,
    device: Optional[torch.device] = None
) -> bool:
    """
    从指定路径加载对比学习权重（内部函数）
    
    Args:
        model: 模型
        weights_path: 权重文件路径
        backbone_name: backbone名称
        input_channels: 输入通道数
        base_channels: 基础通道数
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        device: 设备
        
    Returns:
        是否成功加载权重
    """
    
    try:
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        
        # 验证权重是否匹配
        if checkpoint.get('backbone') != backbone_name:
            print(f"警告: 权重文件的backbone ({checkpoint.get('backbone')}) 与当前模型 ({backbone_name}) 不匹配")
            return False
        
        if checkpoint.get('input_channels') != input_channels:
            print(f"警告: 权重文件的input_channels ({checkpoint.get('input_channels')}) 与当前模型 ({input_channels}) 不匹配")
            return False
        
        if checkpoint.get('base_channels') != base_channels:
            print(f"警告: 权重文件的base_channels ({checkpoint.get('base_channels')}) 与当前模型 ({base_channels}) 不匹配")
            return False
        
        # 验证降采样配置是否匹配
        checkpoint_enable_downsample = checkpoint.get('enable_downsample', False)
        checkpoint_downsample_factor = checkpoint.get('downsample_factor', 1)
        
        if checkpoint_enable_downsample != enable_downsample:
            print(f"警告: 权重文件的降采样配置不匹配")
            print(f"  权重文件: enable_downsample={checkpoint_enable_downsample}, downsample_factor={checkpoint_downsample_factor}")
            print(f"  当前配置: enable_downsample={enable_downsample}, downsample_factor={downsample_factor}")
            return False
        
        if enable_downsample and checkpoint_downsample_factor != downsample_factor:
            print(f"警告: 权重文件的降采样倍率不匹配")
            print(f"  权重文件: downsample_factor={checkpoint_downsample_factor}")
            print(f"  当前配置: downsample_factor={downsample_factor}")
            return False
        
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"成功加载对比学习权重: {weights_path}")
        if enable_downsample:
            print(f"  降采样配置: enable_downsample={enable_downsample}, downsample_factor={downsample_factor}")
        return True
    except Exception as e:
        print(f"加载对比学习权重失败: {e}")
        return False


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    checkpoint_dir: str,
    is_best: bool = False
):
    """
    保存检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前epoch
        train_loss: 训练损失
        val_loss: 验证损失
        checkpoint_dir: 检查点保存目录
        is_best: 是否为最佳模型
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 检查磁盘空间（至少需要100MB）
    try:
        stat = shutil.disk_usage(checkpoint_dir)
        free_space_mb = stat.free / (1024 * 1024)
        if free_space_mb < 100:
            print(f"警告: 磁盘空间不足，剩余 {free_space_mb:.2f} MB")
    except Exception:
        pass  # 如果无法检查磁盘空间，继续执行
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
    }
    
    # 保存最新检查点
    checkpoint_path = checkpoint_dir / 'checkpoint_latest.pth'
    try:
        torch.save(checkpoint, checkpoint_path)
    except Exception as e:
        print(f"警告: 保存最新检查点失败: {e}")
        print(f"尝试保存到临时文件...")
        # 尝试保存到临时文件
        temp_path = checkpoint_dir / f'checkpoint_latest_temp_{epoch}.pth'
        try:
            torch.save(checkpoint, temp_path)
            print(f"已保存到临时文件: {temp_path}")
        except Exception as e2:
            print(f"错误: 无法保存检查点: {e2}")
            raise
    
    # 保存最佳模型（静默保存，不打印）
    if is_best:
        best_path = checkpoint_dir / 'checkpoint_best.pth'
        try:
            # 直接保存，torch.save可以覆盖现有文件
            # 如果文件被占用，先尝试保存到临时文件，然后原子性重命名
            temp_best_path = checkpoint_dir / f'checkpoint_best_temp_{epoch}.pth'
            
            # 先保存到临时文件
            torch.save(checkpoint, temp_best_path)
            
            # 尝试原子性替换：先删除旧文件（如果存在），然后重命名临时文件
            try:
                if best_path.exists():
                    best_path.unlink()
                temp_best_path.rename(best_path)
            except (PermissionError, OSError) as e:
                # 如果无法替换，保留临时文件，训练继续
                print(f"警告: 无法替换最佳模型文件（可能被其他程序占用）: {e}")
                print(f"最佳模型已保存到临时文件: {temp_best_path}")
                print(f"训练将继续，请稍后手动处理该文件")
        except Exception as e:
            print(f"警告: 保存最佳模型失败: {e}")
            print(f"尝试保存到临时文件...")
            # 尝试保存到临时文件
            temp_best_path = checkpoint_dir / f'checkpoint_best_temp_{epoch}.pth'
            try:
                torch.save(checkpoint, temp_best_path)
                print(f"已保存到临时文件: {temp_best_path}")
                print(f"请手动将 {temp_best_path} 重命名为 checkpoint_best.pth")
            except Exception as e2:
                print(f"错误: 无法保存最佳模型: {e2}")
                # 不抛出异常，继续训练

