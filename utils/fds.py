"""
特征分布平滑（Feature Distribution Smoothing, FDS）

FDS通过在特征图层引入校准模块来解决尾部区域特征统计量有偏的问题。
它维护每个血压bin的特征均值和方差，并使用高斯核平滑这些统计量。
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.ndimage import gaussian_filter1d
from typing import Optional, Tuple, Dict
import math


class FeatureDistributionSmoothing(nn.Module):
    """
    特征分布平滑（FDS）模块
    
    在训练过程中维护每个血压bin的特征统计量（均值和方差），
    并使用高斯核平滑这些统计量，然后对特征进行校准。
    """
    
    def __init__(
        self,
        feature_dim: int,
        value_range: Tuple[float, float],
        num_bins: int = 100,
        sigma: float = 2.0,
        momentum: float = 0.9,
        start_update_epoch: int = 0,
        update_freq: int = 1,
        device: str = 'cpu'
    ):
        """
        初始化FDS模块
        
        Args:
            feature_dim: 特征维度（例如256）
            value_range: 血压值范围 (min, max)，例如(80.0, 180.0) for SBP
            num_bins: bin数量，默认100
            sigma: 高斯核的标准差（用于平滑统计量），默认2.0（对应2-3 mmHg）
            momentum: 滑动平均的动量系数，默认0.9
            start_update_epoch: 开始更新统计量的epoch，默认0
            update_freq: 更新频率（每N个epoch更新一次），默认1（每个epoch都更新）
            device: 设备（'cpu' 或 'cuda'）
        """
        super(FeatureDistributionSmoothing, self).__init__()
        
        self.feature_dim = feature_dim
        self.value_range = value_range
        self.num_bins = num_bins
        self.sigma = sigma
        self.momentum = momentum
        self.start_update_epoch = start_update_epoch
        self.update_freq = update_freq
        self.device = device
        
        min_val, max_val = value_range
        # 计算bin中心和bin边界
        bin_edges = np.linspace(min_val, max_val, num_bins + 1)
        self.bin_centers = torch.tensor(
            (bin_edges[:-1] + bin_edges[1:]) / 2.0,
            dtype=torch.float32,
            device=device
        )  # (num_bins,)
        
        # 注册缓冲区：每个bin的特征均值和方差（使用滑动平均）
        # 这些缓冲区在训练过程中会被更新，但不参与梯度计算
        self.register_buffer(
            'running_mean',
            torch.zeros(num_bins, feature_dim, device=device)
        )  # (num_bins, feature_dim)
        
        self.register_buffer(
            'running_var',
            torch.ones(num_bins, feature_dim, device=device)
        )  # (num_bins, feature_dim)
        
        # 每个bin的样本计数（用于计算滑动平均）
        self.register_buffer(
            'running_count',
            torch.zeros(num_bins, dtype=torch.float32, device=device)
        )  # (num_bins,)
        
        # 平滑后的统计量（在每个epoch更新后计算）
        self.register_buffer(
            'smoothed_mean',
            torch.zeros(num_bins, feature_dim, device=device)
        )  # (num_bins, feature_dim)
        
        self.register_buffer(
            'smoothed_var',
            torch.ones(num_bins, feature_dim, device=device)
        )  # (num_bins, feature_dim)
        
        # 当前epoch计数
        self.current_epoch = 0
        
        # 是否启用FDS（可以通过这个标志禁用）
        self.enabled = True
    
    def _get_bin_index(self, values: torch.Tensor) -> torch.Tensor:
        """
        根据血压值获取对应的bin索引
        
        Args:
            values: 血压值张量 (batch_size,)
        
        Returns:
            bin_indices: bin索引张量 (batch_size,)，范围[0, num_bins-1]
        """
        min_val, max_val = self.value_range
        # 限制在范围内
        values = torch.clamp(values, min_val, max_val)
        # 计算bin索引
        bin_indices = ((values - min_val) / (max_val - min_val) * self.num_bins).long()
        bin_indices = torch.clamp(bin_indices, 0, self.num_bins - 1)
        return bin_indices
    
    def update_statistics(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ):
        """
        更新每个bin的特征统计量（使用滑动平均）
        
        Args:
            features: 特征张量 (batch_size, feature_dim)
            labels: 标签张量 (batch_size,)，血压值（真实值，未归一化）
        """
        if not self.enabled:
            return
        
        # 获取每个样本对应的bin索引
        bin_indices = self._get_bin_index(labels)  # (batch_size,)
        
        # 对每个bin更新统计量
        for bin_idx in range(self.num_bins):
            # 找到属于当前bin的样本
            mask = (bin_indices == bin_idx)  # (batch_size,)
            if mask.sum() == 0:
                continue
            
            # 获取当前bin的特征
            bin_features = features[mask]  # (n_samples, feature_dim)
            
            # 计算当前batch的均值和方差
            batch_mean = bin_features.mean(dim=0)  # (feature_dim,)
            batch_var = bin_features.var(dim=0, unbiased=False)  # (feature_dim,)
            batch_count = mask.sum().float()
            
            # 更新滑动平均
            if self.running_count[bin_idx] == 0:
                # 第一次更新，直接赋值
                self.running_mean[bin_idx] = batch_mean
                self.running_var[bin_idx] = batch_var
                self.running_count[bin_idx] = batch_count
            else:
                # 使用动量更新
                total_count = self.running_count[bin_idx] + batch_count
                alpha = batch_count / total_count  # 当前batch的权重
                
                # 更新均值
                self.running_mean[bin_idx] = (
                    (1 - alpha) * self.running_mean[bin_idx] + alpha * batch_mean
                )
                
                # 更新方差（使用Welford's online algorithm的变体）
                # 这里简化处理，使用加权平均
                self.running_var[bin_idx] = (
                    (1 - alpha) * self.running_var[bin_idx] + alpha * batch_var
                )
                
                self.running_count[bin_idx] = total_count
    
    def smooth_statistics(self):
        """
        使用高斯核平滑统计量（在每个epoch结束后调用）
        """
        if not self.enabled:
            return
        
        # 将tensor转换为numpy进行平滑
        running_mean_np = self.running_mean.cpu().numpy()  # (num_bins, feature_dim)
        running_var_np = self.running_var.cpu().numpy()  # (num_bins, feature_dim)
        
        # 对每个特征维度分别进行平滑
        smoothed_mean_np = np.zeros_like(running_mean_np)
        smoothed_var_np = np.zeros_like(running_var_np)
        
        for dim in range(self.feature_dim):
            # 对均值进行高斯平滑
            smoothed_mean_np[:, dim] = gaussian_filter1d(
                running_mean_np[:, dim],
                sigma=self.sigma,
                mode='nearest'
            )
            
            # 对方差进行高斯平滑（注意：方差需要保持非负）
            smoothed_var_np[:, dim] = gaussian_filter1d(
                running_var_np[:, dim],
                sigma=self.sigma,
                mode='nearest'
            )
            # 确保方差非负
            smoothed_var_np[:, dim] = np.maximum(smoothed_var_np[:, dim], 1e-6)
        
        # 转换回tensor
        self.smoothed_mean.copy_(torch.from_numpy(smoothed_mean_np).to(self.device))
        self.smoothed_var.copy_(torch.from_numpy(smoothed_var_np).to(self.device))
    
    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播：对特征进行校准
        
        Args:
            features: 特征张量 (batch_size, feature_dim)
            labels: 标签张量 (batch_size,)，血压值（真实值，未归一化）
        
        Returns:
            calibrated_features: 校准后的特征张量 (batch_size, feature_dim)
        """
        if not self.enabled:
            return features
        
        # 获取每个样本对应的bin索引
        bin_indices = self._get_bin_index(labels)  # (batch_size,)
        
        # 对每个样本应用校准变换
        calibrated_features = []
        for i in range(features.size(0)):
            bin_idx = bin_indices[i].item()
            feat = features[i]  # (feature_dim,)
            
            # 获取当前bin的统计量
            mu_y = self.smoothed_mean[bin_idx]  # (feature_dim,)
            sigma_y = self.smoothed_var[bin_idx]  # (feature_dim,)
            
            # 获取原始bin的统计量（用于标准化）
            mu_orig = self.running_mean[bin_idx]  # (feature_dim,)
            sigma_orig = self.running_var[bin_idx]  # (feature_dim,)
            
            # 避免除零：添加小的epsilon
            epsilon = 1e-6
            sigma_orig_safe = torch.clamp(sigma_orig, min=epsilon)
            sigma_y_safe = torch.clamp(sigma_y, min=epsilon)
            
            # 特征变换：标准化 + 重缩放
            # z_calibrated = Σ_y^{1/2} * Σ_orig^{-1/2} * (z - μ_orig) + μ_y
            sigma_orig_inv_sqrt = 1.0 / torch.sqrt(sigma_orig_safe)
            sigma_y_sqrt = torch.sqrt(sigma_y_safe)
            
            calibrated_feat = (
                sigma_y_sqrt * sigma_orig_inv_sqrt * (feat - mu_orig) + mu_y
            )
            
            calibrated_features.append(calibrated_feat)
        
        calibrated_features = torch.stack(calibrated_features, dim=0)  # (batch_size, feature_dim)
        
        return calibrated_features
    
    def set_epoch(self, epoch: int):
        """
        设置当前epoch（用于控制何时开始更新统计量）
        
        Args:
            epoch: 当前epoch数
        """
        self.current_epoch = epoch
    
    def should_update(self) -> bool:
        """
        判断是否应该更新统计量
        
        Returns:
            True如果应该更新，False否则
        """
        if not self.enabled:
            return False
        
        if self.current_epoch < self.start_update_epoch:
            return False
        
        if (self.current_epoch - self.start_update_epoch) % self.update_freq != 0:
            return False
        
        return True
    
    def reset_statistics(self):
        """
        重置统计量（用于重新训练）
        """
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
        self.running_count.zero_()
        self.smoothed_mean.zero_()
        self.smoothed_var.fill_(1.0)
        self.current_epoch = 0


class FDSWrapper(nn.Module):
    """
    FDS包装器，用于同时处理SBP和DBP两个目标
    
    在训练过程中，需要分别更新SBP和DBP的统计量。
    """
    
    def __init__(
        self,
        feature_dim: int,
        sbp_range: Tuple[float, float],
        dbp_range: Tuple[float, float],
        num_bins: int = 100,
        sigma: float = 2.0,
        momentum: float = 0.9,
        start_update_epoch: int = 0,
        update_freq: int = 1,
        use_sbp: bool = True,
        use_dbp: bool = True,
        device: str = 'cpu'
    ):
        """
        初始化FDS包装器
        
        Args:
            feature_dim: 特征维度
            sbp_range: SBP值范围 (min, max)
            dbp_range: DBP值范围 (min, max)
            num_bins: bin数量
            sigma: 高斯核标准差
            momentum: 滑动平均动量
            start_update_epoch: 开始更新的epoch
            update_freq: 更新频率
            use_sbp: 是否对SBP使用FDS
            use_dbp: 是否对DBP使用FDS
            device: 设备
        """
        super(FDSWrapper, self).__init__()
        
        self.use_sbp = use_sbp
        self.use_dbp = use_dbp
        
        if use_sbp:
            self.fds_sbp = FeatureDistributionSmoothing(
                feature_dim=feature_dim,
                value_range=sbp_range,
                num_bins=num_bins,
                sigma=sigma,
                momentum=momentum,
                start_update_epoch=start_update_epoch,
                update_freq=update_freq,
                device=device
            )
        
        if use_dbp:
            self.fds_dbp = FeatureDistributionSmoothing(
                feature_dim=feature_dim,
                value_range=dbp_range,
                num_bins=num_bins,
                sigma=sigma,
                momentum=momentum,
                start_update_epoch=start_update_epoch,
                update_freq=update_freq,
                device=device
            )
    
    def update_statistics(
        self,
        features: torch.Tensor,
        sbp_labels: Optional[torch.Tensor] = None,
        dbp_labels: Optional[torch.Tensor] = None
    ):
        """
        更新统计量
        
        Args:
            features: 特征张量 (batch_size, feature_dim)
            sbp_labels: SBP标签 (batch_size,)，可选
            dbp_labels: DBP标签 (batch_size,)，可选
        """
        if self.use_sbp and sbp_labels is not None:
            self.fds_sbp.update_statistics(features, sbp_labels)
        
        if self.use_dbp and dbp_labels is not None:
            self.fds_dbp.update_statistics(features, dbp_labels)
    
    def smooth_statistics(self):
        """
        平滑统计量
        """
        if self.use_sbp:
            self.fds_sbp.smooth_statistics()
        if self.use_dbp:
            self.fds_dbp.smooth_statistics()
    
    def forward(
        self,
        features: torch.Tensor,
        sbp_labels: Optional[torch.Tensor] = None,
        dbp_labels: Optional[torch.Tensor] = None,
        use_sbp: bool = True
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            features: 特征张量 (batch_size, feature_dim)
            sbp_labels: SBP标签 (batch_size,)，可选
            dbp_labels: DBP标签 (batch_size,)，可选
            use_sbp: 是否使用SBP进行校准（True使用SBP，False使用DBP）
        
        Returns:
            calibrated_features: 校准后的特征 (batch_size, feature_dim)
        """
        # 默认使用SBP进行校准（因为SBP的回归均值问题更严重）
        if use_sbp and self.use_sbp and sbp_labels is not None:
            return self.fds_sbp(features, sbp_labels)
        elif not use_sbp and self.use_dbp and dbp_labels is not None:
            return self.fds_dbp(features, dbp_labels)
        else:
            # 如果没有标签或FDS未启用，直接返回原始特征
            return features
    
    def set_epoch(self, epoch: int):
        """
        设置当前epoch
        """
        if self.use_sbp:
            self.fds_sbp.set_epoch(epoch)
        if self.use_dbp:
            self.fds_dbp.set_epoch(epoch)
    
    def should_update(self) -> bool:
        """
        判断是否应该更新
        """
        if self.use_sbp and self.fds_sbp.should_update():
            return True
        if self.use_dbp and self.fds_dbp.should_update():
            return True
        return False
    
    def reset_statistics(self):
        """
        重置统计量
        """
        if self.use_sbp:
            self.fds_sbp.reset_statistics()
        if self.use_dbp:
            self.fds_dbp.reset_statistics()
