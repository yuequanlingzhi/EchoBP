"""
训练工具模块：包含训练相关的工具函数
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Union, Optional, Any
import numpy as np
import random
from tqdm import tqdm
from utils.losses import WeightedBloodPressureLoss, LDSLoss
from utils.data_augmentation import create_batch_augmentation


def normalize_bp(value: Union[torch.Tensor, np.ndarray], mean: float = 100.0, std: float = 50.0) -> Union[torch.Tensor, np.ndarray]:
    """
    归一化血压值
    
    Args:
        value: 血压值张量或数组（单位：mmHg）
        mean: 均值，默认50.0
        std: 标准差，默认8.0
        
    Returns:
        归一化后的血压值张量或数组
    """
    return (value - mean) / std


def denormalize_bp(value: Union[torch.Tensor, np.ndarray], mean: float = 100.0, std: float = 50.0) -> Union[torch.Tensor, np.ndarray]:
    """
    去归一化血压值（恢复真实值）
    
    Args:
        value: 归一化后的血压值张量或数组
        mean: 均值，默认50.0
        std: 标准差，默认8.0
        
    Returns:
        去归一化后的血压值张量或数组（单位：mmHg）
    """
    return value * std + mean


def add_label_noise(
    labels: torch.Tensor,
    noise_config: Optional[Dict] = None,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    对归一化后的标签添加随机噪声
    
    Args:
        labels: 归一化后的标签张量，形状为 (batch_size, 1) 或 (batch_size, 2)
        noise_config: 标签噪声配置字典，包含以下键：
            - enable: 是否启用标签加噪
            - noise_type: 噪声类型，"gaussian" 或 "uniform"
            - gaussian_std: 高斯噪声的标准差（仅对gaussian有效）
            - uniform_range: 均匀噪声的范围（仅对uniform有效）
            - noise_prob: 加噪概率（0.0-1.0），表示每个样本的标签被加噪的概率
        device: 设备（可选）
    
    Returns:
        加噪后的标签张量
    """
    if noise_config is None or not noise_config.get('enable', False):
        return labels
    
    if device is None:
        device = labels.device
    
    noise_type = noise_config.get('noise_type', 'gaussian')
    noise_prob = noise_config.get('noise_prob', 0.5)
    
    # 生成噪声
    if noise_type == "gaussian":
        gaussian_std = noise_config.get('gaussian_std', 0.01)
        noise = torch.randn_like(labels) * gaussian_std
    elif noise_type == "uniform":
        uniform_range = noise_config.get('uniform_range', 0.01)
        noise = torch.empty_like(labels).uniform_(-uniform_range, uniform_range)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
    
    # 对每个样本独立决定是否加噪
    # 生成一个mask，形状与labels相同，每个元素独立决定是否加噪
    mask = torch.rand_like(labels) < noise_prob
    
    # 只对mask为True的位置加噪
    labels = labels + noise * mask.float()
    
    return labels


def train_contrastive_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    contrastive_loss: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    use_triplet: bool = False,
    use_rnc: bool = False
) -> Dict[str, float]:
    """
    对比学习上游任务：训练一个epoch
    
    Args:
        model: 模型（需要包含encode方法）
        train_loader: 训练数据加载器（返回anchor, other, pair_label, anchor_label）
        contrastive_loss: 对比学习损失函数（NT-Xent、Triplet Loss或RNC Loss）
        optimizer: 优化器
        device: 设备
        epoch: 当前epoch编号
        use_triplet: 是否使用Triplet Loss（True）还是NT-Xent（False）
        use_rnc: 是否使用Rank-N-Contrast Loss（True）
        
    Returns:
        包含训练指标的字典
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch [{epoch}] Contrastive Training', leave=False, disable=True)
    for batch_idx, batch_data in enumerate(pbar):
        # 根据是否使用RNC，解包不同数量的数据
        if use_rnc:
            anchor_data, other_data, pair_labels, anchor_labels, other_labels = batch_data
            anchor_labels = anchor_labels.to(device)
            other_labels = other_labels.to(device)
        else:
            anchor_data, other_data, pair_labels, anchor_labels = batch_data[:4]
            # 如果数据集返回了other_labels但不需要，忽略它
            if len(batch_data) > 4:
                anchor_data, other_data, pair_labels, anchor_labels, _ = batch_data
        
        anchor_data = anchor_data.to(device)
        other_data = other_data.to(device)
        pair_labels = pair_labels.to(device)
        
        # 提取特征
        anchor_features = model.encode(anchor_data)  # (batch, feature_dim) 或 (batch, channels, length)
        other_features = model.encode(other_data)
        
        # 如果特征是多维的（如CNN），需要池化
        if len(anchor_features.shape) > 2:
            # 全局平均池化
            if anchor_features.dim() == 3:
                anchor_features = anchor_features.mean(dim=-1)  # (batch, channels)
                other_features = other_features.mean(dim=-1)
            elif anchor_features.dim() == 4:
                anchor_features = anchor_features.mean(dim=(-1, -2))  # (batch, channels)
                other_features = other_features.mean(dim=(-1, -2))
        
        # 计算损失
        if use_rnc:
            # Rank-N-Contrast Loss需要anchor和other的标签
            loss = contrastive_loss(anchor_features, other_features, anchor_labels, other_labels)
        elif use_triplet:
            # Triplet Loss需要分离positive和negative
            positive_mask = (pair_labels == 1)
            negative_mask = (pair_labels == 0)
            
            if positive_mask.sum() > 0 and negative_mask.sum() > 0:
                # 获取positive和negative的特征
                anchor_pos = anchor_features[positive_mask]
                positive = other_features[positive_mask]
                
                anchor_neg = anchor_features[negative_mask]
                negative = other_features[negative_mask]
                
                # 需要匹配batch size，这里简化处理：只使用positive和negative中较小的batch
                min_size = min(len(anchor_pos), len(anchor_neg))
                if min_size > 0:
                    anchor_pos = anchor_pos[:min_size]
                    positive = positive[:min_size]
                    anchor_neg = anchor_neg[:min_size]
                    negative = negative[:min_size]
                    
                    loss = contrastive_loss(anchor_pos, positive, negative)
                else:
                    continue
            else:
                continue
        else:
            # NT-Xent Loss
            loss = contrastive_loss(anchor_features, other_features)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    return {'loss': avg_loss}


def train_downstream_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    freeze_encoder: bool = True,
    sbp_mean: float = 100.0,
    sbp_std: float = 50.0,
    dbp_mean: float = 100.0,
    dbp_std: float = 50.0,
    batch_augmentation: Optional[Dict] = None,
    scheduler: Optional[Any] = None
) -> Dict[str, float]:
    """
    对比学习下游任务：训练一个epoch（冻结编码器，训练encode之后的所有结构）
    
    Args:
        model: 模型（需要实现get_post_encode_parameters方法）
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器（应该只包含encode之后的参数）
        device: 设备
        epoch: 当前epoch编号
        freeze_encoder: 是否冻结编码器（此参数保留以兼容，但实际冻结逻辑在创建optimizer时已处理）
        sbp_mean: SBP归一化的均值
        sbp_std: SBP归一化的标准差
        dbp_mean: DBP归一化的均值
        dbp_std: DBP归一化的标准差
        
    Returns:
        包含训练指标的字典
    """
    model.train()
    
    # 创建批次级别的数据增强
    batch_augs = None
    if batch_augmentation is not None:
        batch_augs = create_batch_augmentation(batch_augmentation)
    
    total_loss = 0.0
    total_sbp_loss = 0.0
    total_dbp_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch [{epoch}] Downstream Training', leave=False, disable=True)
    for batch_idx, (data, labels) in enumerate(pbar):
        data = data.to(device)
        labels = labels.to(device)
        
        # 应用批次级别的数据增强（Mixup/CutMix）
        lam = torch.ones(data.size(0), device=device)
        if batch_augs is not None:
            # 随机选择一种批次增强方法（如果同时启用Mixup和CutMix）
            aug_methods = []
            if 'mixup' in batch_augs:
                aug_methods.append('mixup')
            if 'cutmix' in batch_augs:
                aug_methods.append('cutmix')
            
            if len(aug_methods) > 0:
                # 随机选择一种方法
                selected_method = np.random.choice(aug_methods)
                if selected_method == 'mixup':
                    data, labels, lam = batch_augs['mixup'](data, labels)
                elif selected_method == 'cutmix':
                    data, labels, lam = batch_augs['cutmix'](data, labels)
        
        # 标签归一化
        sbp_true = normalize_bp(labels[:, 0:1], mean=sbp_mean, std=sbp_std)
        dbp_true = normalize_bp(labels[:, 1:2], mean=dbp_mean, std=dbp_std)
        
        # 对归一化后的标签添加噪声（如果启用）
        label_noise_config = batch_augmentation.get('label_noise', {}) if batch_augmentation else None
        if label_noise_config and label_noise_config.get('enable', False):
            sbp_true = add_label_noise(sbp_true, label_noise_config, device)
            dbp_true = add_label_noise(dbp_true, label_noise_config, device)
        
        optimizer.zero_grad()
        
        # 提取特征用于FDS更新（如果启用）
        features_for_fds = None
        if hasattr(model, 'use_fds') and model.use_fds:
            with torch.no_grad():
                features_for_fds = model.encode(data)
        
        # 前向传播（如果启用FDS，需要传入真实标签）
        if hasattr(model, 'use_fds') and model.use_fds and hasattr(model, 'forward'):
            # 获取真实标签（未归一化）用于FDS
            sbp_true_denorm = labels[:, 0]  # (batch_size,)
            dbp_true_denorm = labels[:, 1]  # (batch_size,)
            sbp_pred, dbp_pred = model(data, sbp_labels=sbp_true_denorm, dbp_labels=dbp_true_denorm)
        else:
            sbp_pred, dbp_pred = model(data)
        
        # 更新FDS统计量（如果启用）
        if hasattr(model, 'update_fds_statistics') and hasattr(model, 'should_update_fds'):
            if model.should_update_fds() and features_for_fds is not None:
                sbp_true_denorm = labels[:, 0]  # (batch_size,)
                dbp_true_denorm = labels[:, 1]  # (batch_size,)
                model.update_fds_statistics(features_for_fds, sbp_true_denorm, dbp_true_denorm)
        
        # 计算损失（使用归一化后的值）
        # 如果使用加权血压损失或LDS损失，需要同时传入SBP和DBP
        from utils.losses import BinContrastiveLDSLoss
        if isinstance(criterion, (WeightedBloodPressureLoss, LDSLoss)):
            loss = criterion(sbp_pred, sbp_true, dbp_pred, dbp_true)
            # 对于加权损失，需要单独计算SBP和DBP损失用于记录
            from torch.nn import MSELoss
            base_loss_fn = MSELoss()
            sbp_loss = base_loss_fn(sbp_pred, sbp_true)
            dbp_loss = base_loss_fn(dbp_pred, dbp_true)
        elif isinstance(criterion, BinContrastiveLDSLoss):
            # Bin-based损失需要encoder特征
            features = model.encode(data)  # (batch_size, encoder_dim)
            loss = criterion(features, sbp_pred, sbp_true, dbp_pred, dbp_true)
            # 对于bin-based损失，需要单独计算SBP和DBP损失用于记录
            from torch.nn import MSELoss
            base_loss_fn = MSELoss()
            sbp_loss = base_loss_fn(sbp_pred, sbp_true)
            dbp_loss = base_loss_fn(dbp_pred, dbp_true)
        else:
            # 标准损失函数
            sbp_loss = criterion(sbp_pred, sbp_true)
            dbp_loss = criterion(dbp_pred, dbp_true)
            loss = sbp_loss + dbp_loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_sbp_loss += sbp_loss.item()
        total_dbp_loss += dbp_loss.item()
        num_batches += 1
        
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'SBP': f'{sbp_loss.item():.4f}',
            'DBP': f'{dbp_loss.item():.4f}'
        })
    
    # 对于cosine scheduler，在每个epoch的训练之后更新（而不是验证之后）
    # 这样可以确保optimizer.step()在scheduler.step()之前被调用
    if scheduler is not None:
        from utils.scheduler_utils import step_scheduler
        # 对于cosine scheduler，传入None表示不需要metric值
        if not isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            step_scheduler(scheduler, None)
    
    # 在每个epoch结束后平滑FDS统计量（如果启用）
    if hasattr(model, 'smooth_fds_statistics'):
        model.smooth_fds_statistics()
    
    avg_loss = total_loss / num_batches
    avg_sbp_loss = total_sbp_loss / num_batches
    avg_dbp_loss = total_dbp_loss / num_batches
    
    return {
        'loss': avg_loss,
        'sbp_loss': avg_sbp_loss,
        'dbp_loss': avg_dbp_loss
    }


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    sbp_mean: float = 100.0,
    sbp_std: float = 50.0,
    dbp_mean: float = 100.0,
    dbp_std: float = 50.0,
    batch_augmentation: Optional[Dict] = None,
    scheduler: Optional[Any] = None
) -> Dict[str, float]:
    """
    训练一个epoch
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
        epoch: 当前epoch编号
        sbp_mean: SBP归一化的均值
        sbp_std: SBP归一化的标准差
        dbp_mean: DBP归一化的均值
        dbp_std: DBP归一化的标准差
        
    Returns:
        包含训练指标的字典
    """
    model.train()
    
    # 创建批次级别的数据增强
    batch_augs = None
    if batch_augmentation is not None:
        batch_augs = create_batch_augmentation(batch_augmentation)
    
    total_loss = 0.0
    total_sbp_loss = 0.0
    total_dbp_loss = 0.0
    num_batches = 0
    
    # 使用 tqdm 显示训练进度
    pbar = tqdm(train_loader, desc=f'Epoch [{epoch}] Training', leave=False, disable=True)
    for batch_idx, (data, labels) in enumerate(pbar):
        # 移动数据到设备
        data = data.to(device)  # (batch, 10, 800)
        labels = labels.to(device)  # (batch, 2)
        
        # 应用批次级别的数据增强（Mixup/CutMix）
        lam = torch.ones(data.size(0), device=device)
        if batch_augs is not None:
            # 随机选择一种批次增强方法（如果同时启用Mixup和CutMix）
            aug_methods = []
            if 'mixup' in batch_augs:
                aug_methods.append('mixup')
            if 'cutmix' in batch_augs:
                aug_methods.append('cutmix')
            
            if len(aug_methods) > 0:
                # 随机选择一种方法
                selected_method = np.random.choice(aug_methods)
                if selected_method == 'mixup':
                    data, labels, lam = batch_augs['mixup'](data, labels)
                elif selected_method == 'cutmix':
                    data, labels, lam = batch_augs['cutmix'](data, labels)
        
        # 分离SBP和DBP，并归一化
        sbp_true = normalize_bp(labels[:, 0:1], mean=sbp_mean, std=sbp_std)  # (batch, 1)
        dbp_true = normalize_bp(labels[:, 1:2], mean=dbp_mean, std=dbp_std)  # (batch, 1)
        
        # 对归一化后的标签添加噪声（如果启用）
        label_noise_config = batch_augmentation.get('label_noise', {}) if batch_augmentation else None
        if label_noise_config and label_noise_config.get('enable', False):
            sbp_true = add_label_noise(sbp_true, label_noise_config, device)
            dbp_true = add_label_noise(dbp_true, label_noise_config, device)
        
        # 前向传播
        optimizer.zero_grad()
        
        # 提取特征用于FDS更新（如果启用）
        features_for_fds = None
        if hasattr(model, 'use_fds') and model.use_fds:
            with torch.no_grad():
                features_for_fds = model.encode(data)
        
        # 前向传播（如果启用FDS，需要传入真实标签）
        if hasattr(model, 'use_fds') and model.use_fds and hasattr(model, 'forward'):
            # 获取真实标签（未归一化）用于FDS
            sbp_true_denorm = labels[:, 0]  # (batch_size,)
            dbp_true_denorm = labels[:, 1]  # (batch_size,)
            sbp_pred, dbp_pred = model(data, sbp_labels=sbp_true_denorm, dbp_labels=dbp_true_denorm)
        else:
            sbp_pred, dbp_pred = model(data)
        
        # 更新FDS统计量（如果启用）
        if hasattr(model, 'update_fds_statistics') and hasattr(model, 'should_update_fds'):
            if model.should_update_fds() and features_for_fds is not None:
                sbp_true_denorm = labels[:, 0]  # (batch_size,)
                dbp_true_denorm = labels[:, 1]  # (batch_size,)
                model.update_fds_statistics(features_for_fds, sbp_true_denorm, dbp_true_denorm)
        
        # 计算损失（使用归一化后的值）
        # 如果使用加权血压损失或LDS损失，需要同时传入SBP和DBP
        from utils.losses import WeightedBloodPressureLoss, LDSLoss, BinContrastiveLDSLoss
        if isinstance(criterion, (WeightedBloodPressureLoss, LDSLoss)):
            loss = criterion(sbp_pred, sbp_true, dbp_pred, dbp_true)
            # 对于加权损失，需要单独计算SBP和DBP损失用于记录
            from torch.nn import MSELoss
            base_loss_fn = MSELoss()
            sbp_loss = base_loss_fn(sbp_pred, sbp_true)
            dbp_loss = base_loss_fn(dbp_pred, dbp_true)
        elif isinstance(criterion, BinContrastiveLDSLoss):
            # Bin-based损失需要encoder特征
            features = model.encode(data)  # (batch_size, encoder_dim)
            loss = criterion(features, sbp_pred, sbp_true, dbp_pred, dbp_true)
            # 对于bin-based损失，需要单独计算SBP和DBP损失用于记录
            from torch.nn import MSELoss
            base_loss_fn = MSELoss()
            sbp_loss = base_loss_fn(sbp_pred, sbp_true)
            dbp_loss = base_loss_fn(dbp_pred, dbp_true)
        else:
            # 标准损失函数
            sbp_loss = criterion(sbp_pred, sbp_true)
            dbp_loss = criterion(dbp_pred, dbp_true)
            loss = sbp_loss + dbp_loss
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 累计损失
        total_loss += loss.item()
        total_sbp_loss += sbp_loss.item()
        total_dbp_loss += dbp_loss.item()
        num_batches += 1
        
        # 更新进度条显示
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'SBP': f'{sbp_loss.item():.4f}',
            'DBP': f'{dbp_loss.item():.4f}'
        })
    
    # 对于cosine scheduler，在每个epoch的训练之后更新（而不是验证之后）
    # 这样可以确保optimizer.step()在scheduler.step()之前被调用
    if scheduler is not None:
        from utils.scheduler_utils import step_scheduler
        # 对于cosine scheduler，传入None表示不需要metric值
        if not isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            step_scheduler(scheduler, None)
    
    avg_loss = total_loss / num_batches
    avg_sbp_loss = total_sbp_loss / num_batches
    avg_dbp_loss = total_dbp_loss / num_batches
    
    return {
        'loss': avg_loss,
        'sbp_loss': avg_sbp_loss,
        'dbp_loss': avg_dbp_loss
    }

