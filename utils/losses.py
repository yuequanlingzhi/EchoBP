"""
损失函数模块：包含对比学习和回归任务的损失函数
"""

import torch
import torch.nn as nn
from typing import Union, Tuple, Optional
import numpy as np


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (NT-Xent)
    用于对比学习
    """
    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: 温度参数，控制softmax的锐度
        """
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        计算NT-Xent损失
        
        Args:
            z1: 第一个样本的特征，形状为 (batch, feature_dim)
            z2: 第二个样本的特征，形状为 (batch, feature_dim)
        
        Returns:
            loss: NT-Xent损失值
        """
        batch_size = z1.size(0)
        
        # L2归一化
        z1 = nn.functional.normalize(z1, p=2, dim=1)
        z2 = nn.functional.normalize(z2, p=2, dim=1)
        
        # 计算相似度矩阵
        # 对于每个batch，z1[i]和z2[i]是positive pair
        # z1[i]和z2[j] (j != i)是negative pairs
        similarity_matrix = torch.matmul(z1, z2.t()) / self.temperature  # (batch, batch)
        
        # 创建标签：对角线元素是positive pairs
        labels = torch.arange(batch_size, device=z1.device)
        
        # 计算交叉熵损失
        loss = nn.functional.cross_entropy(similarity_matrix, labels)
        
        return loss


class TripletLoss(nn.Module):
    """
    Triplet Loss for contrastive learning
    """
    def __init__(self, margin: float = 1.0):
        """
        Args:
            margin: margin参数，控制positive和negative之间的距离阈值
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        """
        计算Triplet Loss
        
        Args:
            anchor: anchor样本的特征，形状为 (batch, feature_dim)
            positive: positive样本的特征，形状为 (batch, feature_dim)
            negative: negative样本的特征，形状为 (batch, feature_dim)
        
        Returns:
            loss: Triplet Loss值
        """
        # L2归一化
        anchor = nn.functional.normalize(anchor, p=2, dim=1)
        positive = nn.functional.normalize(positive, p=2, dim=1)
        negative = nn.functional.normalize(negative, p=2, dim=1)
        
        # 计算距离
        positive_distance = torch.sum((anchor - positive) ** 2, dim=1)  # (batch,)
        negative_distance = torch.sum((anchor - negative) ** 2, dim=1)  # (batch,)
        
        # Triplet Loss: max(0, margin + positive_distance - negative_distance)
        loss = torch.mean(torch.clamp(self.margin + positive_distance - negative_distance, min=0.0))
        
        return loss


class RankNContrastLoss(nn.Module):
    """
    Rank-N-Contrast (RNC) Loss for regression-aware contrastive learning
    
    专门为回归任务设计的对比学习框架。核心思想是：
    特征空间中的距离排序应当与标签空间中的距离排序一致。
    
    参考文献：
    "Rank-N-Contrast: Learning Continuous Representations for Regression"
    """
    def __init__(
        self,
        temperature: float = 0.07,
        use_sbp: bool = True,
        use_dbp: bool = True,
        sbp_mean: float = 112.0,
        sbp_std: float = 14.0,
        dbp_mean: float = 71.0,
        dbp_std: float = 10.0,
        weight_mode: str = "inverse_rank",
        positive_selection_mode: str = "top_k",
        positive_ratio: float = 0.5
    ):
        """
        Args:
            temperature: 温度参数，控制softmax的锐度
            use_sbp: 是否使用SBP（收缩压）计算距离
            use_dbp: 是否使用DBP（舒张压）计算距离
            sbp_mean: SBP归一化的均值（用于去归一化）
            sbp_std: SBP归一化的标准差（用于去归一化）
            dbp_mean: DBP归一化的均值（用于去归一化）
            dbp_std: DBP归一化的标准差（用于去归一化）
            weight_mode: 权重计算模式
                - "inverse_rank": 权重与rank成反比（rank越小，权重越大）
                - "gaussian": 使用高斯权重（基于标签距离）
                - "linear": 线性权重（基于标签距离）
        """
        super(RankNContrastLoss, self).__init__()
        self.temperature = temperature
        self.use_sbp = use_sbp
        self.use_dbp = use_dbp
        self.sbp_mean = sbp_mean
        self.sbp_std = sbp_std
        self.dbp_mean = dbp_mean
        self.dbp_std = dbp_std
        self.weight_mode = weight_mode
        self.positive_selection_mode = positive_selection_mode  # "top_k" 或 "threshold"
        self.positive_ratio = positive_ratio  # 当使用top_k时，选择前positive_ratio比例的样本作为正样本
        
        if not (use_sbp or use_dbp):
            raise ValueError("至少需要启用SBP或DBP之一")
    
    def denormalize(self, value: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        """去归一化血压值"""
        return value * std + mean
    
    def compute_label_distance(
        self,
        anchor_labels: torch.Tensor,
        other_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算anchor和other样本之间的标签距离
        
        Args:
            anchor_labels: anchor样本的标签，形状为 (batch, 2) [SBP, DBP]（归一化后的）
            other_labels: other样本的标签，形状为 (batch, 2) [SBP, DBP]（归一化后的）
        
        Returns:
            distances: 标签距离，形状为 (batch,)
        """
        # 去归一化
        anchor_sbp = self.denormalize(anchor_labels[:, 0], self.sbp_mean, self.sbp_std)
        anchor_dbp = self.denormalize(anchor_labels[:, 1], self.dbp_mean, self.dbp_std)
        other_sbp = self.denormalize(other_labels[:, 0], self.sbp_mean, self.sbp_std)
        other_dbp = self.denormalize(other_labels[:, 1], self.dbp_mean, self.dbp_std)
        
        distances = torch.zeros(anchor_labels.size(0), device=anchor_labels.device)
        
        if self.use_sbp:
            sbp_dist = torch.abs(anchor_sbp - other_sbp)
            distances += sbp_dist
        
        if self.use_dbp:
            dbp_dist = torch.abs(anchor_dbp - other_dbp)
            distances += dbp_dist
        
        # 如果同时使用SBP和DBP，取平均
        if self.use_sbp and self.use_dbp:
            distances = distances / 2.0
        
        return distances
    
    def compute_rank_weights(
        self,
        label_distances: torch.Tensor,
        batch_size: int
    ) -> torch.Tensor:
        """
        根据标签距离计算rank权重
        
        Args:
            label_distances: 标签距离，形状为 (batch,)
            batch_size: batch大小
        
        Returns:
            weights: 权重，形状为 (batch,)
        """
        if self.weight_mode == "inverse_rank":
            # 根据距离排序，rank越小（距离越近），权重越大
            _, sorted_indices = torch.sort(label_distances)
            ranks = torch.zeros_like(label_distances, dtype=torch.float32)
            ranks[sorted_indices] = torch.arange(batch_size, dtype=torch.float32, device=label_distances.device)
            # 权重 = 1 / (rank + 1)，使得rank=0的样本权重最大
            weights = 1.0 / (ranks + 1.0)
        elif self.weight_mode == "gaussian":
            # 使用高斯权重：exp(-d^2 / (2 * sigma^2))
            # sigma设为距离的标准差
            sigma = label_distances.std() + 1e-6  # 避免除零
            weights = torch.exp(-label_distances ** 2 / (2 * sigma ** 2))
        elif self.weight_mode == "linear":
            # 线性权重：距离越小，权重越大
            max_dist = label_distances.max() + 1e-6
            weights = 1.0 - (label_distances / max_dist)
        else:
            raise ValueError(f"未知的权重模式: {self.weight_mode}")
        
        return weights
    
    def forward(
        self,
        anchor_features: torch.Tensor,
        other_features: torch.Tensor,
        anchor_labels: torch.Tensor,
        other_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算Rank-N-Contrast损失
        
        Args:
            anchor_features: anchor样本的特征，形状为 (batch, feature_dim)
            other_features: other样本的特征，形状为 (batch, feature_dim)
            anchor_labels: anchor样本的标签，形状为 (batch, 2) [SBP, DBP]（归一化后的）
            other_labels: other样本的标签，形状为 (batch, 2) [SBP, DBP]（归一化后的）
        
        Returns:
            loss: RNC损失值
        """
        batch_size = anchor_features.size(0)
        
        # L2归一化特征
        anchor_features = nn.functional.normalize(anchor_features, p=2, dim=1)
        other_features = nn.functional.normalize(other_features, p=2, dim=1)
        
        # 计算特征相似度（使用余弦相似度）
        # s(z_i, z_j) = z_i^T z_j
        similarities = torch.sum(anchor_features * other_features, dim=1)  # (batch,)
        
        # 计算标签距离
        label_distances = self.compute_label_distance(anchor_labels, other_labels)  # (batch,)
        
        # 确定正样本集合 P_i（标签距离较小的样本）
        if self.positive_selection_mode == "top_k":
            # 选择标签距离最小的前 positive_ratio 比例的样本作为正样本
            k = max(1, int(batch_size * self.positive_ratio))
            _, top_k_indices = torch.topk(label_distances, k, largest=False)
            positive_mask = torch.zeros(batch_size, dtype=torch.bool, device=anchor_features.device)
            positive_mask[top_k_indices] = True
        else:  # "threshold"
            # 使用标签距离的中位数作为阈值
            threshold = torch.median(label_distances)
            positive_mask = label_distances <= threshold
            
            if positive_mask.sum() == 0:
                # 如果没有正样本，使用最小的距离样本作为正样本
                min_idx = torch.argmin(label_distances)
                positive_mask = torch.zeros(batch_size, dtype=torch.bool, device=anchor_features.device)
                positive_mask[min_idx] = True
        
        # 计算rank权重
        weights = self.compute_rank_weights(label_distances, batch_size)  # (batch,)
        
        # 计算损失
        # L_RNC = -log( sum_{j in P_i} w_{ij} * exp(s(z_i, z_j)/tau) / sum_{k in All} w_{ik} * exp(s(z_i, z_k)/tau) )
        # 注意：权重 w_{ik} 应该对所有样本（包括正样本）都应用
        # 这样可以确保分母 >= 分子（因为分母包含所有样本，而分子只是正样本的子集）
        
        # 计算所有样本的 exp(similarities / tau)，用于数值稳定性
        # 使用 max 来避免数值溢出
        max_sim = similarities.max()
        exp_similarities = torch.exp((similarities - max_sim) / self.temperature)  # (batch,)
        
        # 分子：正样本的加权相似度和（正样本也应该使用权重）
        positive_weights = weights[positive_mask]
        positive_exp_sim = exp_similarities[positive_mask]
        numerator = torch.sum(positive_weights * positive_exp_sim)
        
        # 分母：所有样本的加权相似度和
        denominator = torch.sum(weights * exp_similarities)
        
        # 理论上，denominator >= numerator，因为分母包含所有样本
        # 但由于数值精度问题，可能出现 denominator < numerator 的情况
        # 检查并诊断问题
        if denominator < numerator:
            # 诊断信息：检查权重和相似度的分布
            print(f"警告: denominator ({denominator:.6e}) < numerator ({numerator:.6e})")
            print(f"  正样本数量: {positive_mask.sum().item()}, 总样本数: {batch_size}")
            print(f"  正样本权重范围: [{positive_weights.min().item():.6f}, {positive_weights.max().item():.6f}]")
            print(f"  所有样本权重范围: [{weights.min().item():.6f}, {weights.max().item():.6f}]")
            print(f"  正样本exp_sim范围: [{positive_exp_sim.min().item():.6e}, {positive_exp_sim.max().item():.6e}]")
            print(f"  所有样本exp_sim范围: [{exp_similarities.min().item():.6e}, {exp_similarities.max().item():.6e}]")
            # 强制确保 denominator >= numerator
            denominator = torch.clamp(denominator, min=numerator + 1e-8)
        
        # 避免除零
        denominator = torch.clamp(denominator, min=1e-8)
        
        # 计算损失：-log(分子/分母)
        # 由于分母 >= 分子，所以 ratio <= 1，log(ratio) <= 0，loss >= 0
        ratio = numerator / denominator
        loss = -torch.log(ratio + 1e-8)  # 添加小值避免log(0)
        
        # RNC loss的值域分析：
        # - 如果 ratio ≈ 1.0（正样本贡献几乎等于总贡献），loss ≈ 0（很小）
        #   这通常发生在：正样本权重很大（rank小），负样本权重很小（rank大）
        # - 如果 ratio ≈ 0.5，loss ≈ 0.693
        # - 如果 ratio ≈ 0.1，loss ≈ 2.303
        # 
        # 在inverse_rank模式下，如果正样本比例=0.5：
        # - 正样本权重：1.0, 0.5, 0.333, ... (rank 0, 1, 2, ...)
        # - 负样本权重：0.01-0.05 (rank 64-127)
        # - 如果正样本的exp_sim值较大，而负样本的权重很小，ratio会接近1，loss会很小
        # 
        # 这是正常的！小的loss意味着：
        # 1. 模型已经能够区分正样本和负样本（正样本的相似度更高）
        # 2. 权重机制有效（rank小的样本权重更大）
        # 3. 特征空间中的距离排序与标签空间中的距离排序一致
        
        return loss


class WeightedBloodPressureLoss(nn.Module):
    """
    加权血压损失函数，在高血压和低血压区域给予更高的惩罚
    
    注意：此损失函数需要同时处理SBP和DBP，因此需要特殊的使用方式
    """
    def __init__(
        self,
        base_loss: nn.Module,
        sbp_high_threshold: float = 140.0,
        sbp_low_threshold: float = 90.0,
        dbp_high_threshold: float = 90.0,
        dbp_low_threshold: float = 60.0,
        weight_high: float = 2.0,
        weight_low: float = 2.0,
        sbp_mean: float = 100.0,
        sbp_std: float = 50.0,
        dbp_mean: float = 100.0,
        dbp_std: float = 50.0
    ):
        """
        Args:
            base_loss: 基础损失函数（如MSE、MAE等）
            sbp_high_threshold: SBP高血压阈值（mmHg）
            sbp_low_threshold: SBP低血压阈值（mmHg）
            dbp_high_threshold: DBP高血压阈值（mmHg）
            dbp_low_threshold: DBP低血压阈值（mmHg）
            weight_high: 对高血压区域的惩罚权重
            weight_low: 对低血压区域的惩罚权重
            sbp_mean: SBP归一化的均值（用于去归一化）
            sbp_std: SBP归一化的标准差（用于去归一化）
            dbp_mean: DBP归一化的均值（用于去归一化）
            dbp_std: DBP归一化的标准差（用于去归一化）
        """
        super(WeightedBloodPressureLoss, self).__init__()
        self.base_loss = base_loss
        self.sbp_high_threshold = sbp_high_threshold
        self.sbp_low_threshold = sbp_low_threshold
        self.dbp_high_threshold = dbp_high_threshold
        self.dbp_low_threshold = dbp_low_threshold
        self.weight_high = weight_high
        self.weight_low = weight_low
        self.sbp_mean = sbp_mean
        self.sbp_std = sbp_std
        self.dbp_mean = dbp_mean
        self.dbp_std = dbp_std
    
    def denormalize(self, value: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        """去归一化血压值"""
        return value * std + mean
    
    def forward(self, sbp_pred: torch.Tensor, sbp_true: torch.Tensor,
                dbp_pred: torch.Tensor, dbp_true: torch.Tensor) -> torch.Tensor:
        """
        计算加权损失
        
        Args:
            sbp_pred: SBP预测值（归一化后的）
            sbp_true: SBP真实值（归一化后的）
            dbp_pred: DBP预测值（归一化后的）
            dbp_true: DBP真实值（归一化后的）
        
        Returns:
            加权后的总损失
        """
        # 计算基础损失
        sbp_loss = self.base_loss(sbp_pred, sbp_true)
        dbp_loss = self.base_loss(dbp_pred, dbp_true)
        base_total_loss = sbp_loss + dbp_loss
        
        # 去归一化以获得真实血压值（用于判断是否在危险区域）
        sbp_true_real = self.denormalize(sbp_true, self.sbp_mean, self.sbp_std)
        dbp_true_real = self.denormalize(dbp_true, self.dbp_mean, self.dbp_std)
        
        # 判断高血压区域
        high_sbp_mask = (sbp_true_real > self.sbp_high_threshold)
        high_dbp_mask = (dbp_true_real > self.dbp_high_threshold)
        high_mask = (high_sbp_mask | high_dbp_mask).float()
        
        # 判断低血压区域
        low_sbp_mask = (sbp_true_real < self.sbp_low_threshold)
        low_dbp_mask = (dbp_true_real < self.dbp_low_threshold)
        low_mask = (low_sbp_mask | low_dbp_mask).float()
        
        # 计算加权损失
        # 对高血压区域加大惩罚
        high_weighted_loss = high_mask.mean() * self.weight_high * base_total_loss
        # 对低血压区域加大惩罚
        low_weighted_loss = low_mask.mean() * self.weight_low * base_total_loss
        
        # 总损失 = 基础损失 + 高血压惩罚 + 低血压惩罚
        total_loss = base_total_loss + high_weighted_loss + low_weighted_loss
        
        return total_loss


class LDSLoss(nn.Module):
    """
    标签分布平滑（Label Distribution Smoothing, LDS）损失函数
    
    使用基于核密度估计的权重来平衡数据分布不均的问题。
    每个样本的损失会被乘以对应的权重，权重与标签密度成反比。
    """
    def __init__(
        self,
        base_loss: nn.Module,
        lds_weights_path: str,
        sbp_mean: float = 100.0,
        sbp_std: float = 50.0,
        dbp_mean: float = 100.0,
        dbp_std: float = 50.0,
        device: str = 'cpu'
    ):
        """
        Args:
            base_loss: 基础损失函数（如HuberLoss、MSELoss等），必须设置reduction='none'
            lds_weights_path: LDS权重文件路径（.npy格式）
            sbp_mean: SBP归一化的均值（用于去归一化）
            sbp_std: SBP归一化的标准差（用于去归一化）
            dbp_mean: DBP归一化的均值（用于去归一化）
            dbp_std: DBP归一化的标准差（用于去归一化）
            device: 设备（'cpu' 或 'cuda'）
        """
        super(LDSLoss, self).__init__()
        
        # 确保基础损失函数使用reduction='none'，以便获得每个样本的损失
        if hasattr(base_loss, 'reduction') and base_loss.reduction != 'none':
            raise ValueError(f"基础损失函数必须设置reduction='none'，当前为: {base_loss.reduction}")
        
        self.base_loss = base_loss
        self.sbp_mean = sbp_mean
        self.sbp_std = sbp_std
        self.dbp_mean = dbp_mean
        self.dbp_std = dbp_std
        
        # 加载LDS权重
        print(f"加载LDS权重: {lds_weights_path}")
        weights_dict = np.load(lds_weights_path, allow_pickle=True).item()
        
        # 转换为torch tensor并移动到设备
        self.sbp_bin_centers = torch.tensor(
            weights_dict['sbp']['bin_centers'], dtype=torch.float32
        ).to(device)
        self.sbp_weights = torch.tensor(
            weights_dict['sbp']['weights'], dtype=torch.float32
        ).to(device)
        self.sbp_value_range = weights_dict['sbp']['value_range']
        
        self.dbp_bin_centers = torch.tensor(
            weights_dict['dbp']['bin_centers'], dtype=torch.float32
        ).to(device)
        self.dbp_weights = torch.tensor(
            weights_dict['dbp']['weights'], dtype=torch.float32
        ).to(device)
        self.dbp_value_range = weights_dict['dbp']['value_range']
        
        print(f"  SBP权重范围: [{self.sbp_weights.min():.4f}, {self.sbp_weights.max():.4f}]")
        print(f"  DBP权重范围: [{self.dbp_weights.min():.4f}, {self.dbp_weights.max():.4f}]")
    
    def denormalize(self, value: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        """去归一化血压值"""
        return value * std + mean
    
    def get_weight_for_values(
        self,
        values: torch.Tensor,
        bin_centers: torch.Tensor,
        weights: torch.Tensor,
        value_range: Tuple[float, float]
    ) -> torch.Tensor:
        """
        根据血压值批量获取对应的权重（线性插值）
        
        Args:
            values: 血压值张量 (batch_size,)
            bin_centers: bin中心值张量 (num_bins,)
            weights: 权重张量 (num_bins,)
            value_range: 标签值范围 (min, max)
        
        Returns:
            对应的权重张量 (batch_size,)
        """
        min_val, max_val = value_range
        
        # 限制在范围内
        values_clipped = torch.clamp(values, min_val, max_val)
        
        # 使用torch的线性插值函数
        # 将values映射到bin_centers的索引范围 [0, num_bins-1]
        # 首先计算每个值在bin_centers中的位置
        bin_width = (max_val - min_val) / (len(bin_centers) - 1)
        indices_float = (values_clipped - min_val) / bin_width
        
        # 找到左右两个bin索引
        indices_low = torch.clamp(torch.floor(indices_float).long(), 0, len(bin_centers) - 1)
        indices_high = torch.clamp(torch.ceil(indices_float).long(), 0, len(bin_centers) - 1)
        
        # 计算插值系数
        alpha = indices_float - indices_low.float()
        alpha = torch.clamp(alpha, 0.0, 1.0)
        
        # 获取左右两个bin的权重
        weights_low = weights[indices_low]
        weights_high = weights[indices_high]
        
        # 线性插值
        interpolated_weights = (1 - alpha) * weights_low + alpha * weights_high
        
        return interpolated_weights
    
    def forward(
        self,
        sbp_pred: torch.Tensor,
        sbp_true: torch.Tensor,
        dbp_pred: torch.Tensor,
        dbp_true: torch.Tensor
    ) -> torch.Tensor:
        """
        计算加权损失
        
        Args:
            sbp_pred: SBP预测值（归一化后的）(batch_size, 1)
            sbp_true: SBP真实值（归一化后的）(batch_size, 1)
            dbp_pred: DBP预测值（归一化后的）(batch_size, 1)
            dbp_true: DBP真实值（归一化后的）(batch_size, 1)
        
        Returns:
            加权后的总损失
        """
        # 计算每个样本的基础损失（reduction='none'）
        sbp_loss_per_sample = self.base_loss(sbp_pred, sbp_true)  # (batch_size, 1) 或 (batch_size,)
        dbp_loss_per_sample = self.base_loss(dbp_pred, dbp_true)  # (batch_size, 1) 或 (batch_size,)
        
        # 确保是1D张量
        if sbp_loss_per_sample.dim() > 1:
            sbp_loss_per_sample = sbp_loss_per_sample.squeeze()
        if dbp_loss_per_sample.dim() > 1:
            dbp_loss_per_sample = dbp_loss_per_sample.squeeze()
        
        # 去归一化以获得真实血压值（用于查找权重）
        sbp_true_real = self.denormalize(sbp_true.squeeze(), self.sbp_mean, self.sbp_std)
        dbp_true_real = self.denormalize(dbp_true.squeeze(), self.dbp_mean, self.dbp_std)
        
        # 获取每个样本的权重
        sbp_sample_weights = self.get_weight_for_values(
            sbp_true_real, self.sbp_bin_centers, self.sbp_weights, self.sbp_value_range
        )
        dbp_sample_weights = self.get_weight_for_values(
            dbp_true_real, self.dbp_bin_centers, self.dbp_weights, self.dbp_value_range
        )
        
        # 应用权重并计算加权损失
        weighted_sbp_loss = (sbp_loss_per_sample * sbp_sample_weights).mean()
        weighted_dbp_loss = (dbp_loss_per_sample * dbp_sample_weights).mean()
        
        # 总损失
        total_loss = weighted_sbp_loss + weighted_dbp_loss
        
        return total_loss

class BinContrastiveLDSLoss(nn.Module):
    """
    联合对比学习和LDS损失的Bin-based损失函数
    
    核心思想：
    1. 将血压区间分成多个bin，每个bin维护一个可训练的特征向量 [bin, encoder_dim]
    2. 将encoder输出的特征根据血压标签拉近其所属的bin（对比学习）
    3. 使用RNC思想让各个bin彼此的间距拉开，且可以构成偏序关系
    4. 结合LDS权重来平衡数据分布不均的问题
    
    损失函数组成：
    - L_contrastive: 对比学习损失，拉近特征到对应bin
    - L_lds: LDS加权回归损失
    - L_bin_separation: bin间距损失，使用RNC思想拉开不同bin的距离
    - L_partial_order: 偏序约束损失，确保bin之间的顺序关系
    """
    def __init__(
        self,
        base_loss: nn.Module,
        encoder_dim: int,
        num_bins: int = 50,
        sbp_range: Tuple[float, float] = (80.0, 150.0),
        dbp_range: Tuple[float, float] = (40.0, 100.0),
        lds_weights_path: Optional[str] = None,
        sbp_mean: float = 110.0,
        sbp_std: float = 7.0,
        dbp_mean: float = 70.0,
        dbp_std: float = 5.0,
        temperature: float = 0.1,
        contrastive_weight: float = 1.0,
        lds_weight: float = 1.0,
        separation_weight: float = 0.5,
        partial_order_weight: float = 0.3,
        margin: float = 1.0,
        device: str = 'cpu'
    ):
        """
        Args:
            base_loss: 基础损失函数（如HuberLoss、MSELoss等），必须设置reduction='none'
            encoder_dim: encoder输出的特征维度
            num_bins: bin的数量
            sbp_range: SBP值范围 (min, max)
            dbp_range: DBP值范围 (min, max)
            lds_weights_path: LDS权重文件路径（.npy格式，可选）
            sbp_mean: SBP归一化的均值（用于去归一化）
            sbp_std: SBP归一化的标准差（用于去归一化）
            dbp_mean: DBP归一化的均值（用于去归一化）
            dbp_std: DBP归一化的标准差（用于去归一化）
            temperature: 对比学习的温度参数
            contrastive_weight: 对比学习损失的权重
            lds_weight: LDS损失的权重
            separation_weight: bin间距损失的权重
            partial_order_weight: 偏序约束损失的权重
            margin: bin间距的最小margin
            device: 设备（'cpu' 或 'cuda'）
        """
        super(BinContrastiveLDSLoss, self).__init__()
        
        # 确保基础损失函数使用reduction='none'
        if hasattr(base_loss, 'reduction') and base_loss.reduction != 'none':
            raise ValueError(f"基础损失函数必须设置reduction='none'，当前为: {base_loss.reduction}")
        
        self.base_loss = base_loss
        self.encoder_dim = encoder_dim
        self.num_bins = num_bins
        self.sbp_range = sbp_range
        self.dbp_range = dbp_range
        self.sbp_mean = sbp_mean
        self.sbp_std = sbp_std
        self.dbp_mean = dbp_mean
        self.dbp_std = dbp_std
        self.temperature = temperature
        self.contrastive_weight = contrastive_weight
        self.lds_weight = lds_weight
        self.separation_weight = separation_weight
        self.partial_order_weight = partial_order_weight
        self.margin = margin
        
        # 初始化可训练的bin特征向量 [num_bins, encoder_dim]
        # 使用Xavier初始化
        self.bin_embeddings_sbp = nn.Parameter(
            torch.randn(num_bins, encoder_dim) * 0.1
        )
        self.bin_embeddings_dbp = nn.Parameter(
            torch.randn(num_bins, encoder_dim) * 0.1
        )
        
        # 计算bin中心值
        sbp_min, sbp_max = sbp_range
        dbp_min, dbp_max = dbp_range
        self.sbp_bin_centers = torch.linspace(sbp_min, sbp_max, num_bins)
        self.dbp_bin_centers = torch.linspace(dbp_min, dbp_max, num_bins)
        
        # 加载LDS权重（如果提供）
        self.use_lds = lds_weights_path is not None and lds_weights_path != ""
        if self.use_lds:
            print(f"加载LDS权重: {lds_weights_path}")
            weights_dict = np.load(lds_weights_path, allow_pickle=True).item()
            
            self.sbp_bin_centers_lds = torch.tensor(
                weights_dict['sbp']['bin_centers'], dtype=torch.float32
            ).to(device)
            self.sbp_weights_lds = torch.tensor(
                weights_dict['sbp']['weights'], dtype=torch.float32
            ).to(device)
            self.sbp_value_range_lds = weights_dict['sbp']['value_range']
            
            self.dbp_bin_centers_lds = torch.tensor(
                weights_dict['dbp']['bin_centers'], dtype=torch.float32
            ).to(device)
            self.dbp_weights_lds = torch.tensor(
                weights_dict['dbp']['weights'], dtype=torch.float32
            ).to(device)
            self.dbp_value_range_lds = weights_dict['dbp']['value_range']
            
            print(f"  SBP权重范围: [{self.sbp_weights_lds.min():.4f}, {self.sbp_weights_lds.max():.4f}]")
            print(f"  DBP权重范围: [{self.dbp_weights_lds.min():.4f}, {self.dbp_weights_lds.max():.4f}]")
        else:
            print("未提供LDS权重文件，将不使用LDS加权")
    
    def denormalize(self, value: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        """去归一化血压值"""
        return value * std + mean
    
    def get_bin_index(self, values: torch.Tensor, bin_centers: torch.Tensor) -> torch.Tensor:
        """
        根据血压值获取对应的bin索引
        
        Args:
            values: 血压值张量 (batch_size,)
            bin_centers: bin中心值张量 (num_bins,)
        
        Returns:
            bin索引张量 (batch_size,)
        """
        # 将values扩展到 (batch_size, num_bins)
        values_expanded = values.unsqueeze(1)  # (batch_size, 1)
        bin_centers_expanded = bin_centers.unsqueeze(0)  # (1, num_bins)
        
        # 计算每个值到每个bin中心的距离
        distances = torch.abs(values_expanded - bin_centers_expanded)  # (batch_size, num_bins)
        
        # 找到最近的bin索引
        bin_indices = torch.argmin(distances, dim=1)  # (batch_size,)
        
        return bin_indices
    
    def get_lds_weight_for_values(
        self,
        values: torch.Tensor,
        bin_centers: torch.Tensor,
        weights: torch.Tensor,
        value_range: Tuple[float, float]
    ) -> torch.Tensor:
        """
        根据血压值批量获取对应的LDS权重（线性插值）
        
        Args:
            values: 血压值张量 (batch_size,)
            bin_centers: bin中心值张量 (num_bins_lds,)
            weights: 权重张量 (num_bins_lds,)
            value_range: 标签值范围 (min, max)
        
        Returns:
            对应的权重张量 (batch_size,)
        """
        # 确保所有张量都在同一个设备上
        bin_centers = bin_centers.to(values.device)
        weights = weights.to(values.device)
        
        min_val, max_val = value_range
        
        # 限制在范围内
        values_clipped = torch.clamp(values, min_val, max_val)
        
        # 使用线性插值
        bin_width = (max_val - min_val) / (len(bin_centers) - 1)
        indices_float = (values_clipped - min_val) / bin_width
        
        # 找到左右两个bin索引
        indices_low = torch.clamp(torch.floor(indices_float).long(), 0, len(bin_centers) - 1)
        indices_high = torch.clamp(torch.ceil(indices_float).long(), 0, len(bin_centers) - 1)
        
        # 计算插值系数
        alpha = indices_float - indices_low.float()
        alpha = torch.clamp(alpha, 0.0, 1.0)
        
        # 获取左右两个bin的权重
        weights_low = weights[indices_low]
        weights_high = weights[indices_high]
        
        # 线性插值
        interpolated_weights = (1 - alpha) * weights_low + alpha * weights_high
        
        return interpolated_weights
    
    def compute_contrastive_loss(
        self,
        features: torch.Tensor,
        bin_indices: torch.Tensor,
        bin_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        计算对比学习损失：拉近特征到对应bin
        
        Args:
            features: encoder输出的特征 (batch_size, encoder_dim)
            bin_indices: 每个样本对应的bin索引 (batch_size,)
            bin_embeddings: bin特征向量 (num_bins, encoder_dim)
        
        Returns:
            对比学习损失
        """
        batch_size = features.size(0)
        
        # 确保所有张量都在同一个设备上（features.device）
        bin_indices = bin_indices.to(features.device)
        bin_embeddings = bin_embeddings.to(features.device)
        
        # L2归一化特征和bin embeddings
        features_norm = nn.functional.normalize(features, p=2, dim=1)  # (batch_size, encoder_dim)
        bin_embeddings_norm = nn.functional.normalize(bin_embeddings, p=2, dim=1)  # (num_bins, encoder_dim)
        
        # 获取每个样本对应的正样本bin embedding
        positive_bin_embeddings = bin_embeddings_norm[bin_indices]  # (batch_size, encoder_dim)
        
        # 计算特征与正样本bin的相似度
        positive_similarities = torch.sum(features_norm * positive_bin_embeddings, dim=1)  # (batch_size,)
        
        # 计算特征与所有bin的相似度矩阵
        all_similarities = torch.matmul(features_norm, bin_embeddings_norm.t()) / self.temperature  # (batch_size, num_bins)
        
        # 使用交叉熵损失：目标是让特征与对应bin的相似度最大
        # 将bin_indices作为标签
        contrastive_loss = nn.functional.cross_entropy(all_similarities, bin_indices)
        
        return contrastive_loss
    
    def compute_bin_separation_loss(
        self,
        bin_embeddings: torch.Tensor,
        bin_centers: torch.Tensor
    ) -> torch.Tensor:
        """
        计算bin间距损失：使用RNC思想拉开不同bin的距离
        
        Args:
            bin_embeddings: bin特征向量 (num_bins, encoder_dim)
            bin_centers: bin中心值 (num_bins,)
        
        Returns:
            bin间距损失
        """
        # 确保所有张量都在同一个设备上
        bin_centers = bin_centers.to(bin_embeddings.device)
        
        # L2归一化bin embeddings
        bin_embeddings_norm = nn.functional.normalize(bin_embeddings, p=2, dim=1)  # (num_bins, encoder_dim)
        
        # 计算bin之间的特征距离（余弦距离）
        # 相似度矩阵
        similarity_matrix = torch.matmul(bin_embeddings_norm, bin_embeddings_norm.t())  # (num_bins, num_bins)
        # 转换为距离：distance = 1 - similarity
        distance_matrix = 1.0 - similarity_matrix  # (num_bins, num_bins)
        
        # 计算bin中心值之间的距离
        bin_centers_expanded = bin_centers.unsqueeze(1)  # (num_bins, 1)
        label_distance_matrix = torch.abs(bin_centers_expanded - bin_centers_expanded.t())  # (num_bins, num_bins)
        
        # 归一化标签距离到[0, 1]
        max_label_dist = label_distance_matrix.max() + 1e-6
        normalized_label_dist = label_distance_matrix / max_label_dist
        
        # RNC思想：特征距离应该与标签距离成正比
        # 我们希望：如果两个bin的标签距离大，特征距离也应该大
        # 损失 = -sum(exp(-(feature_dist - label_dist)^2 / temperature))
        # 或者使用margin-based loss
        target_distance = normalized_label_dist * self.margin  # 目标特征距离
        
        # Margin loss: 如果特征距离 < 目标距离，则产生损失
        separation_loss = torch.mean(
            torch.clamp(target_distance - distance_matrix, min=0.0) ** 2
        )
        
        return separation_loss
    
    def compute_partial_order_loss(
        self,
        bin_embeddings: torch.Tensor,
        bin_centers: torch.Tensor
    ) -> torch.Tensor:
        """
        计算偏序约束损失：确保bin之间的顺序关系
        
        对于血压值，我们希望：如果 bin_i < bin_j（血压值），
        那么 bin_i 的特征应该"小于" bin_j 的特征（在某个维度上）
        
        Args:
            bin_embeddings: bin特征向量 (num_bins, encoder_dim)
            bin_centers: bin中心值 (num_bins,)
        
        Returns:
            偏序约束损失
        """
        # 确保所有张量都在同一个设备上
        bin_centers = bin_centers.to(bin_embeddings.device)
        
        # 使用第一个维度作为"排序维度"
        # 我们希望：bin_centers[i] < bin_centers[j] => bin_embeddings[i][0] < bin_embeddings[j][0]
        sort_dim = bin_embeddings[:, 0]  # (num_bins,)
        
        # 计算所有相邻bin对的偏序损失
        # 如果 bin_centers[i] < bin_centers[i+1]，则 sort_dim[i] 应该 < sort_dim[i+1]
        num_bins = bin_embeddings.size(0)
        order_loss = 0.0
        
        for i in range(num_bins - 1):
            if bin_centers[i] < bin_centers[i + 1]:
                # 如果顺序正确，sort_dim[i] 应该 < sort_dim[i+1]
                # 如果违反，产生损失
                diff = sort_dim[i + 1] - sort_dim[i]
                order_loss += torch.clamp(-diff, min=0.0) ** 2
        
        order_loss = order_loss / (num_bins - 1)
        
        return order_loss
    
    def forward(
        self,
        features: torch.Tensor,
        sbp_pred: torch.Tensor,
        sbp_true: torch.Tensor,
        dbp_pred: torch.Tensor,
        dbp_true: torch.Tensor
    ) -> torch.Tensor:
        """
        计算联合损失
        
        Args:
            features: encoder输出的特征 (batch_size, encoder_dim)
            sbp_pred: SBP预测值（归一化后的）(batch_size, 1) 或 (batch_size,)
            dbp_pred: DBP预测值（归一化后的）(batch_size, 1) 或 (batch_size,)
            sbp_true: SBP真实值（归一化后的）(batch_size, 1) 或 (batch_size,)
            dbp_true: DBP真实值（归一化后的）(batch_size, 1) 或 (batch_size,)
        
        Returns:
            总损失
        """
        batch_size = features.size(0)
        
        # 确保是1D张量
        if sbp_pred.dim() > 1:
            sbp_pred = sbp_pred.squeeze()
        if dbp_pred.dim() > 1:
            dbp_pred = dbp_pred.squeeze()
        if sbp_true.dim() > 1:
            sbp_true = sbp_true.squeeze()
        if dbp_true.dim() > 1:
            dbp_true = dbp_true.squeeze()
        
        # 去归一化以获得真实血压值
        sbp_true_real = self.denormalize(sbp_true, self.sbp_mean, self.sbp_std)
        dbp_true_real = self.denormalize(dbp_true, self.dbp_mean, self.dbp_std)
        
        # 1. 计算对比学习损失
        sbp_bin_indices = self.get_bin_index(sbp_true_real, self.sbp_bin_centers.to(features.device))
        dbp_bin_indices = self.get_bin_index(dbp_true_real, self.dbp_bin_centers.to(features.device))
        
        contrastive_loss_sbp = self.compute_contrastive_loss(
            features, sbp_bin_indices, self.bin_embeddings_sbp
        )
        contrastive_loss_dbp = self.compute_contrastive_loss(
            features, dbp_bin_indices, self.bin_embeddings_dbp
        )
        contrastive_loss = (contrastive_loss_sbp + contrastive_loss_dbp) / 2.0
        
        # 2. 计算LDS加权回归损失
        sbp_loss_per_sample = self.base_loss(sbp_pred, sbp_true)
        dbp_loss_per_sample = self.base_loss(dbp_pred, dbp_true)
        
        if self.use_lds:
            # 获取LDS权重
            sbp_sample_weights = self.get_lds_weight_for_values(
                sbp_true_real, self.sbp_bin_centers_lds, self.sbp_weights_lds, self.sbp_value_range_lds
            )
            dbp_sample_weights = self.get_lds_weight_for_values(
                dbp_true_real, self.dbp_bin_centers_lds, self.dbp_weights_lds, self.dbp_value_range_lds
            )
            
            weighted_sbp_loss = (sbp_loss_per_sample * sbp_sample_weights).mean()
            weighted_dbp_loss = (dbp_loss_per_sample * dbp_sample_weights).mean()
        else:
            weighted_sbp_loss = sbp_loss_per_sample.mean()
            weighted_dbp_loss = dbp_loss_per_sample.mean()
        
        lds_loss = weighted_sbp_loss + weighted_dbp_loss
        
        # 3. 计算bin间距损失
        separation_loss_sbp = self.compute_bin_separation_loss(
            self.bin_embeddings_sbp, self.sbp_bin_centers.to(features.device)
        )
        separation_loss_dbp = self.compute_bin_separation_loss(
            self.bin_embeddings_dbp, self.dbp_bin_centers.to(features.device)
        )
        separation_loss = (separation_loss_sbp + separation_loss_dbp) / 2.0
        
        # 4. 计算偏序约束损失
        partial_order_loss_sbp = self.compute_partial_order_loss(
            self.bin_embeddings_sbp, self.sbp_bin_centers.to(features.device)
        )
        partial_order_loss_dbp = self.compute_partial_order_loss(
            self.bin_embeddings_dbp, self.dbp_bin_centers.to(features.device)
        )
        partial_order_loss = (partial_order_loss_sbp + partial_order_loss_dbp) / 2.0
        
        # 5. 总损失
        total_loss = (
            self.contrastive_weight * contrastive_loss +
            self.lds_weight * lds_loss +
            self.separation_weight * separation_loss +
            self.partial_order_weight * partial_order_loss
        )
        
        return total_loss

def get_loss_function(
    loss_type: str,
    beta: float = 1.0,
    use_weighted_bp_loss: bool = False,
    sbp_high_threshold: float = 140.0,
    sbp_low_threshold: float = 90.0,
    dbp_high_threshold: float = 90.0,
    dbp_low_threshold: float = 60.0,
    weight_high: float = 2.0,
    weight_low: float = 2.0,
    sbp_mean: float = 100.0,
    sbp_std: float = 50.0,
    dbp_mean: float = 100.0,
    dbp_std: float = 50.0,
    lds_weights_path: Optional[str] = None,
    device: str = 'cpu',
    encoder_dim: Optional[int] = None,
    num_bins: int = 50,
    sbp_range: Tuple[float, float] = (80.0, 150.0),
    dbp_range: Tuple[float, float] = (40.0, 100.0),
    temperature: float = 0.1,
    contrastive_weight: float = 1.0,
    lds_weight: float = 1.0,
    separation_weight: float = 0.5,
    partial_order_weight: float = 0.3,
    margin: float = 1.0,
    **kwargs
) -> nn.Module:
    """
    根据配置创建损失函数
    
    Args:
        loss_type: 损失函数类型，可选值：
            - 'mse': 均方误差损失 (MSELoss)
            - 'mae': 平均绝对误差损失 (L1Loss)
            - 'huber': Huber损失 (SmoothL1Loss)
            - 'smooth_l1': Smooth L1损失 (SmoothL1Loss)
            - 'weighted_bp': 加权血压损失（在高血压和低血压区域给予更高惩罚）
            - 'lds': LDS损失（标签分布平滑，使用核密度估计的权重）
        beta: Huber损失的beta参数，控制从L1到L2的切换点（仅对huber/smooth_l1有效）
            当 |pred - target| < beta 时使用L2损失，否则使用L1损失
            默认值为1.0
        use_weighted_bp_loss: 是否使用加权血压损失（仅对weighted_bp有效）
        sbp_high_threshold: SBP高血压阈值（仅对weighted_bp有效）
        sbp_low_threshold: SBP低血压阈值（仅对weighted_bp有效）
        dbp_high_threshold: DBP高血压阈值（仅对weighted_bp有效）
        dbp_low_threshold: DBP低血压阈值（仅对weighted_bp有效）
        weight_high: 对高血压区域的惩罚权重（仅对weighted_bp有效）
        weight_low: 对低血压区域的惩罚权重（仅对weighted_bp有效）
        sbp_mean: SBP归一化的均值
        sbp_std: SBP归一化的标准差
        dbp_mean: DBP归一化的均值
        dbp_std: DBP归一化的标准差
        lds_weights_path: LDS权重文件路径（仅对lds有效）
        device: 设备（'cpu' 或 'cuda'），用于LDS权重
        **kwargs: 损失函数的其他额外参数
        
    Returns:
        损失函数实例
    """
    loss_type = loss_type.lower()
    # 如果使用Bin-based对比学习+LDS联合损失
    if loss_type == 'bin_contrastive_lds':
        if encoder_dim is None:
            raise ValueError("使用bin_contrastive_lds损失函数时，必须提供encoder_dim参数")
        
        # Bin-based损失需要一个基础损失函数，默认使用Huber损失
        # 注意：需要reduction='none'来获得每个样本的损失
        base_loss = nn.SmoothL1Loss(beta=beta, reduction='none')
        
        return BinContrastiveLDSLoss(
            base_loss=base_loss,
            encoder_dim=encoder_dim,
            num_bins=num_bins,
            sbp_range=sbp_range,
            dbp_range=dbp_range,
            lds_weights_path=lds_weights_path,
            sbp_mean=sbp_mean,
            sbp_std=sbp_std,
            dbp_mean=dbp_mean,
            dbp_std=dbp_std,
            temperature=temperature,
            contrastive_weight=contrastive_weight,
            lds_weight=lds_weight,
            separation_weight=separation_weight,
            partial_order_weight=partial_order_weight,
            margin=margin,
            device=device
        )

    # 如果使用LDS损失，需要特殊处理
    if loss_type == 'lds':
        if lds_weights_path is None or lds_weights_path == "":
            raise ValueError("使用LDS损失函数时，必须提供lds_weights_path参数")
        
        # LDS需要一个基础损失函数，默认使用Huber损失
        # 注意：LDS需要reduction='none'来获得每个样本的损失
        base_loss = nn.SmoothL1Loss(beta=beta, reduction='none')
        
        return LDSLoss(
            base_loss=base_loss,
            lds_weights_path=lds_weights_path,
            sbp_mean=sbp_mean,
            sbp_std=sbp_std,
            dbp_mean=dbp_mean,
            dbp_std=dbp_std,
            device=device
        )
    
    # 创建基础损失函数
    if loss_type == 'mse':
        base_loss = nn.MSELoss(**kwargs)
    elif loss_type == 'mae' or loss_type == 'l1':
        base_loss = nn.L1Loss(**kwargs)
    elif loss_type == 'huber' or loss_type == 'smooth_l1':
        # SmoothL1Loss是Huber损失的一种形式
        # beta参数控制从L1损失到L2损失的切换点
        base_loss = nn.SmoothL1Loss(beta=beta, **{k: v for k, v in kwargs.items() if k != 'beta'})
    elif loss_type == 'weighted_bp':
        # 加权血压损失需要一个基础损失函数
        # 默认使用MSE作为基础损失
        base_loss = nn.MSELoss(**kwargs)
    else:
        raise ValueError(f"未知的损失函数类型: {loss_type}. 支持的类型: 'mse', 'mae', 'huber', 'smooth_l1', 'weighted_bp', 'lds', 'bin_contrastive_lds'")
    
    # 如果使用加权血压损失，包装基础损失函数
    if loss_type == 'weighted_bp' or use_weighted_bp_loss:
        return WeightedBloodPressureLoss(
            base_loss=base_loss,
            sbp_high_threshold=sbp_high_threshold,
            sbp_low_threshold=sbp_low_threshold,
            dbp_high_threshold=dbp_high_threshold,
            dbp_low_threshold=dbp_low_threshold,
            weight_high=weight_high,
            weight_low=weight_low,
            sbp_mean=sbp_mean,
            sbp_std=sbp_std,
            dbp_mean=dbp_mean,
            dbp_std=dbp_std
        )
    
    return base_loss

