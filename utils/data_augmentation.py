"""
数据增强模块：实现多种数据增强方法
支持480x800的输入数据（可以看作图像）
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple
import random


class RandomNoise:
    """随机加噪数据增强"""
    
    def __init__(
        self,
        noise_type: str = "gaussian",
        gaussian_std: float = 0.05,
        uniform_range: float = 0.05,
        prob: float = 0.5
    ):
        """
        Args:
            noise_type: 噪声类型，"gaussian" 或 "uniform"
            gaussian_std: 高斯噪声的标准差（仅对gaussian有效）
            uniform_range: 均匀噪声的范围（仅对uniform有效）
            prob: 应用增强的概率
        """
        self.noise_type = noise_type
        self.gaussian_std = gaussian_std
        self.uniform_range = uniform_range
        self.prob = prob
    
    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """
        Args:
            data: 输入数据张量 (C, H) 或 (C, W)，例如 (480, 800)
        
        Returns:
            增强后的数据
        """
        if random.random() > self.prob:
            return data
        
        if self.noise_type == "gaussian":
            noise = torch.randn_like(data) * self.gaussian_std
        elif self.noise_type == "uniform":
            noise = torch.empty_like(data).uniform_(-self.uniform_range, self.uniform_range)
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")
        
        return data + noise


class RandomCrop:
    """随机剪裁数据增强"""
    
    def __init__(
        self,
        crop_ratio_min: float = 0.85,
        crop_ratio_max: float = 0.95,
        random_position: bool = True,
        prob: float = 0.5
    ):
        """
        Args:
            crop_ratio_min: 最小剪裁比例
            crop_ratio_max: 最大剪裁比例
            random_position: 是否随机选择剪裁位置
            prob: 应用增强的概率
        """
        self.crop_ratio_min = crop_ratio_min
        self.crop_ratio_max = crop_ratio_max
        self.random_position = random_position
        self.prob = prob
    
    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """
        Args:
            data: 输入数据张量 (C, H) 或 (C, W)，例如 (480, 800)
        
        Returns:
            增强后的数据（通过插值恢复到原始尺寸）
        """
        if random.random() > self.prob:
            return data
        
        C, W = data.shape
        
        # 随机选择剪裁比例
        crop_ratio = random.uniform(self.crop_ratio_min, self.crop_ratio_max)
        crop_width = int(W * crop_ratio)
        
        # 选择剪裁起始位置
        if self.random_position:
            max_start = W - crop_width
            start = random.randint(0, max_start) if max_start > 0 else 0
        else:
            # 从中心剪裁
            start = (W - crop_width) // 2
        
        # 剪裁
        cropped = data[:, start:start + crop_width]  # (C, crop_width)
        
        # 通过插值恢复到原始尺寸
        # F.interpolate需要4D输入 (batch, channels, height, width)
        # 对于1D数据，我们需要添加维度: (C, crop_width) -> (1, C, 1, crop_width)
        cropped = cropped.unsqueeze(0).unsqueeze(2)  # (1, C, 1, crop_width)
        cropped = F.interpolate(cropped, size=(1, W), mode='bilinear', align_corners=False)
        cropped = cropped.squeeze(2).squeeze(0)  # (C, W)
        
        return cropped


class Mixup:
    """Mixup数据增强（在批次级别应用）"""
    
    def __init__(self, alpha: float = 0.4, prob: float = 0.5):
        """
        Args:
            alpha: Beta分布的alpha参数，控制混合比例
            prob: 应用增强的概率
        """
        self.alpha = alpha
        self.prob = prob
    
    def __call__(self, batch_data: torch.Tensor, batch_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        在批次级别应用Mixup
        
        Args:
            batch_data: 批次数据 (B, C, W)，例如 (B, 480, 800)
            batch_labels: 批次标签 (B, 2)
        
        Returns:
            mixed_data: 混合后的数据
            mixed_labels: 混合后的标签
            lam: 混合比例
        """
        if random.random() > self.prob:
            # 不应用Mixup，返回原始数据
            lam = torch.ones(batch_data.size(0), device=batch_data.device)
            return batch_data, batch_labels, lam
        
        # 生成混合比例lambda（Beta分布）
        lam = np.random.beta(self.alpha, self.alpha)
        lam = max(lam, 1 - lam)  # 确保lambda >= 0.5
        
        # 随机打乱批次索引
        batch_size = batch_data.size(0)
        index = torch.randperm(batch_size, device=batch_data.device)
        
        # 混合数据和标签
        mixed_data = lam * batch_data + (1 - lam) * batch_data[index]
        mixed_labels = lam * batch_labels + (1 - lam) * batch_labels[index]
        
        # 创建lambda张量（每个样本的混合比例）
        lam_tensor = torch.full((batch_size,), lam, device=batch_data.device)
        
        return mixed_data, mixed_labels, lam_tensor


class CutMix:
    """CutMix数据增强（在批次级别应用）"""
    
    def __init__(self, alpha: float = 1.0, prob: float = 0.5):
        """
        Args:
            alpha: Beta分布的alpha参数，控制混合区域大小
            prob: 应用增强的概率
        """
        self.alpha = alpha
        self.prob = prob
    
    def __call__(self, batch_data: torch.Tensor, batch_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        在批次级别应用CutMix
        
        Args:
            batch_data: 批次数据 (B, C, W)，例如 (B, 480, 800)
            batch_labels: 批次标签 (B, 2)
        
        Returns:
            mixed_data: 混合后的数据
            mixed_labels: 混合后的标签
            lam: 混合比例（实际使用的区域比例）
        """
        if random.random() > self.prob:
            # 不应用CutMix，返回原始数据
            lam = torch.ones(batch_data.size(0), device=batch_data.device)
            return batch_data, batch_labels, lam
        
        batch_size, C, W = batch_data.shape
        
        # 生成混合比例lambda（Beta分布）
        lam = np.random.beta(self.alpha, self.alpha)
        
        # 计算剪裁区域的宽度
        cut_w = int(W * (1 - lam))
        
        # 随机打乱批次索引
        index = torch.randperm(batch_size, device=batch_data.device)
        
        # 为每个样本随机选择剪裁起始位置
        cut_x = torch.randint(0, W - cut_w + 1, (batch_size,), device=batch_data.device)
        
        # 创建混合后的数据
        mixed_data = batch_data.clone()
        lam_tensor = torch.zeros(batch_size, device=batch_data.device)
        
        for i in range(batch_size):
            # 计算实际使用的区域比例
            actual_lam = 1 - (cut_w / W)
            lam_tensor[i] = actual_lam
            
            # 在指定位置进行剪裁和混合
            mixed_data[i, :, cut_x[i]:cut_x[i] + cut_w] = batch_data[index[i], :, cut_x[i]:cut_x[i] + cut_w]
        
        # 混合标签（使用平均lambda）
        avg_lam = lam_tensor.mean().item()
        mixed_labels = avg_lam * batch_labels + (1 - avg_lam) * batch_labels[index]
        
        return mixed_data, mixed_labels, lam_tensor


class Compose:
    """组合多个数据增强方法（样本级别）"""
    
    def __init__(self, transforms: list):
        """
        Args:
            transforms: 数据增强方法列表
        """
        self.transforms = transforms
    
    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """
        Args:
            data: 输入数据张量
        
        Returns:
            增强后的数据
        """
        for transform in self.transforms:
            data = transform(data)
        return data


def create_augmentation_transform(aug_config: Dict) -> Optional[callable]:
    """
    根据配置创建数据增强transform
    
    Args:
        aug_config: 数据增强配置字典
    
    Returns:
        transform函数，如果未启用则返回None
    """
    # 检查是否启用数据增强
    if not aug_config.get('enable_augmentation', False):
        return None
    
    transforms = []
    
    # 随机加噪
    noise_config = aug_config.get('noise', {})
    if noise_config.get('enable', False):
        transforms.append(RandomNoise(
            noise_type=noise_config.get('noise_type', 'gaussian'),
            gaussian_std=noise_config.get('gaussian_std', 0.05),
            uniform_range=noise_config.get('uniform_range', 0.05),
            prob=noise_config.get('noise_prob', 0.5)
        ))
    
    # 随机剪裁
    crop_config = aug_config.get('crop', {})
    if crop_config.get('enable', False):
        transforms.append(RandomCrop(
            crop_ratio_min=crop_config.get('crop_ratio_min', 0.85),
            crop_ratio_max=crop_config.get('crop_ratio_max', 0.95),
            random_position=crop_config.get('random_position', True),
            prob=crop_config.get('crop_prob', 0.5)
        ))
    
    # 如果没有样本级别的增强，返回None
    if len(transforms) == 0:
        return None
    
    # 组合所有样本级别的增强
    return Compose(transforms)


def create_batch_augmentation(aug_config: Dict) -> Optional[Dict[str, callable]]:
    """
    根据配置创建批次级别的数据增强（Mixup和CutMix）
    
    Args:
        aug_config: 数据增强配置字典
    
    Returns:
        包含mixup和cutmix函数的字典，如果未启用则返回None
    """
    # 检查是否启用数据增强
    if not aug_config.get('enable_augmentation', False):
        return None
    
    batch_augs = {}
    
    # Mixup
    mixup_config = aug_config.get('mixup', {})
    if mixup_config.get('enable', False):
        batch_augs['mixup'] = Mixup(
            alpha=mixup_config.get('alpha', 0.4),
            prob=mixup_config.get('mixup_prob', 0.5)
        )
    
    # CutMix
    cutmix_config = aug_config.get('cutmix', {})
    if cutmix_config.get('enable', False):
        batch_augs['cutmix'] = CutMix(
            alpha=cutmix_config.get('alpha', 1.0),
            prob=cutmix_config.get('cutmix_prob', 0.5)
        )
    
    # 如果没有批次级别的增强，返回None
    if len(batch_augs) == 0:
        return None
    
    return batch_augs
