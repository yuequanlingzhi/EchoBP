"""
学习率调度器工具模块：根据配置创建不同的学习率调度器
"""

import torch.optim as optim
from typing import Optional, Dict, Any
from torch.optim.lr_scheduler import _LRScheduler


def create_scheduler(
    optimizer: optim.Optimizer,
    scheduler_type: str,
    epochs: int,
    reduce_on_plateau_mode: str = "min",
    reduce_on_plateau_factor: float = 0.5,
    reduce_on_plateau_patience: int = 10,
    reduce_on_plateau_min_lr: float = 0.0001,
    cosine_t_max: Optional[int] = None,
    cosine_eta_min: float = 0.0001
) -> Optional[_LRScheduler]:
    """
    根据配置创建学习率调度器
    
    Args:
        optimizer: 优化器
        scheduler_type: 调度器类型，"reduce_on_plateau", "cosine", 或 "none"
        epochs: 总训练轮数（用于cosine调度器）
        reduce_on_plateau_mode: ReduceLROnPlateau的模式，"min" 或 "max"
        reduce_on_plateau_factor: ReduceLROnPlateau的衰减因子
        reduce_on_plateau_patience: ReduceLROnPlateau的patience
        reduce_on_plateau_min_lr: ReduceLROnPlateau的最小学习率
        cosine_t_max: CosineAnnealingLR的最大周期（如果为None，则使用epochs）
        cosine_eta_min: CosineAnnealingLR的最小学习率
    
    Returns:
        学习率调度器，如果scheduler_type="none"则返回None
    """
    scheduler_type = scheduler_type.lower().strip()
    
    if scheduler_type == "none" or scheduler_type == "":
        return None
    elif scheduler_type == "reduce_on_plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=reduce_on_plateau_mode,
            factor=reduce_on_plateau_factor,
            patience=reduce_on_plateau_patience,
            min_lr=reduce_on_plateau_min_lr
        )
        return scheduler
    elif scheduler_type == "cosine":
        t_max = cosine_t_max if cosine_t_max is not None else epochs
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=cosine_eta_min
        )
        return scheduler
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}. "
                         f"Supported types: 'reduce_on_plateau', 'cosine', 'none'")


def create_scheduler_from_config(
    optimizer: optim.Optimizer,
    scheduler_config: Dict[str, Any],
    epochs: int,
    phase: str = "default"
) -> Optional[_LRScheduler]:
    """
    从配置字典创建学习率调度器
    
    Args:
        optimizer: 优化器
        scheduler_config: 调度器配置字典
        epochs: 总训练轮数
        phase: 阶段名称，"default", "contrastive", 或 "downstream"
    
    Returns:
        学习率调度器，如果未启用则返回None
    """
    # 确定使用的调度器类型
    if phase == "contrastive":
        scheduler_type = scheduler_config.get('contrastive_scheduler_type', '')
        if scheduler_type == "":
            scheduler_type = scheduler_config.get('scheduler_type', 'reduce_on_plateau')
        cosine_t_max = scheduler_config.get('contrastive_cosine_t_max', epochs)
    elif phase == "downstream":
        scheduler_type = scheduler_config.get('downstream_scheduler_type', '')
        if scheduler_type == "":
            scheduler_type = scheduler_config.get('scheduler_type', 'reduce_on_plateau')
        cosine_t_max = scheduler_config.get('downstream_cosine_t_max', epochs)
    else:
        scheduler_type = scheduler_config.get('scheduler_type', 'reduce_on_plateau')
        cosine_t_max = scheduler_config.get('cosine_t_max', epochs)
    
    return create_scheduler(
        optimizer=optimizer,
        scheduler_type=scheduler_type,
        epochs=epochs,
        reduce_on_plateau_mode=scheduler_config.get('reduce_on_plateau_mode', 'min'),
        reduce_on_plateau_factor=scheduler_config.get('reduce_on_plateau_factor', 0.5),
        reduce_on_plateau_patience=scheduler_config.get('reduce_on_plateau_patience', 10),
        reduce_on_plateau_min_lr=scheduler_config.get('reduce_on_plateau_min_lr', 0.0001),
        cosine_t_max=cosine_t_max,
        cosine_eta_min=scheduler_config.get('cosine_eta_min', 0.0001)
    )


def step_scheduler(
    scheduler: Optional[_LRScheduler],
    metric: Optional[float] = None
):
    """
    更新学习率调度器
    
    Args:
        scheduler: 学习率调度器（可能为None）
        metric: 用于ReduceLROnPlateau的指标值（对于cosine调度器，此参数被忽略）
    """
    if scheduler is None:
        return
    
    if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
        # ReduceLROnPlateau需要传入指标值
        if metric is not None:
            scheduler.step(metric)
    else:
        # 其他调度器（如CosineAnnealingLR）不需要指标值
        scheduler.step()
