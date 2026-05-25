"""
RFBP模型，用于从PPG时序信号预测血压（SBP和DBP）
输入: (batch, channel, points_len) 的PPG时序信号
输出: SBP和DBP两个血压预测值
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# ----------------------- 模型定义 -----------------------
def compute_first_derivative(x):
    """计算一阶差分"""
    diff = x[:, :, 1:] - x[:, :, :-1]
    diff = torch.cat([diff, diff[:, :, -1].unsqueeze(-1)], dim=-1)
    return diff


class Conv1dBN(nn.Module):
    """1D卷积 + BatchNorm + ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(Conv1dBN, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class MLP(nn.Module):
    """多层感知机"""
    def __init__(self, in_features, out_features, hidden_features):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, out_features)
        )

    def forward(self, x):
        return self.model(x)


class MultiScaleFeatureExtractor(nn.Module):
    """多尺度特征提取器"""
    def __init__(self, input_channels=1):
        super(MultiScaleFeatureExtractor, self).__init__()
        # 输入是原始信号+差分信号，所以是2倍通道数
        self.conv1 = Conv1dBN(2 * input_channels, 256, kernel_size=5, padding=2)
        self.conv2 = Conv1dBN(2 * input_channels, 256, kernel_size=9, padding=4)
        self.conv3 = Conv1dBN(2 * input_channels, 256, kernel_size=13, padding=6)
        self.conv4 = Conv1dBN(2 * input_channels, 256, kernel_size=17, padding=8)

    def forward(self, x):
        x_diff = compute_first_derivative(x)
        x_combined = torch.cat([x, x_diff], dim=1)
        return torch.cat([
            self.conv1(x_combined),
            self.conv2(x_combined),
            self.conv3(x_combined),
            self.conv4(x_combined)
        ], dim=1)


class AttentionAugmentedResidualBlock(nn.Module):
    """注意力增强残差块"""
    def __init__(self, in_channels, out_channels):
        super(AttentionAugmentedResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.mlp = MLP(out_channels, out_channels, out_channels // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        max_pool = F.adaptive_max_pool1d(x, 1).transpose(1, 2)
        avg_pool = F.adaptive_avg_pool1d(x, 1).transpose(1, 2)
        attention = self.sigmoid(self.mlp(max_pool) + self.mlp(avg_pool)).transpose(1, 2)
        return x * attention + residual


class RFBPBloodPressure(nn.Module):
    """
    RFBP血压预测模型
    
    架构：
    - 多尺度特征提取器（MultiScaleFeatureExtractor）
    - 注意力增强残差块序列
    - 两个独立的全连接层分别预测SBP和DBP
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        dropout: float = 0.0,
        fc_hidden_size: int = 128,
        num_residual_blocks: int = 8,
        feature_channels: list = [32, 64, 64, 128, 128, 256, 256, 512, 512]
    ):
        """
        初始化RFBP模型
        
        Args:
            input_channels: 输入通道数
            dropout: Dropout概率
            fc_hidden_size: 全连接层隐藏层大小
            num_residual_blocks: 残差块数量
            feature_channels: 每个残差块的通道数列表（长度应该等于num_residual_blocks+1，第一个是MFE的输出通道数）
        """
        super(RFBPBloodPressure, self).__init__()
        
        self.input_channels = input_channels
        self.dropout = dropout
        self.fc_hidden_size = fc_hidden_size
        
        # 多尺度特征提取器
        self.mfe = MultiScaleFeatureExtractor(input_channels=input_channels)
        # MFE输出通道数为32（4个卷积各8通道）
        mfe_output_channels = 32
        
        # 构建残差块序列
        if feature_channels is None or len(feature_channels) != num_residual_blocks + 1:
            # 如果提供的通道数列表长度不对，使用默认配置
            feature_channels = [mfe_output_channels, 64, 64, 128, 128, 256, 256, 512, 512]
            if num_residual_blocks != 8:
                # 根据num_residual_blocks调整
                feature_channels = [mfe_output_channels] + [64] * min(2, num_residual_blocks) + \
                                  [128] * min(2, max(0, num_residual_blocks - 2)) + \
                                  [256] * min(2, max(0, num_residual_blocks - 4)) + \
                                  [512] * max(0, num_residual_blocks - 6)
                feature_channels = feature_channels[:num_residual_blocks + 1]
        
        res_blocks = []
        for i in range(num_residual_blocks):
            in_ch = feature_channels[i] if i < len(feature_channels) else feature_channels[-1]
            out_ch = feature_channels[i + 1] if i + 1 < len(feature_channels) else feature_channels[-1]
            res_blocks.append(AttentionAugmentedResidualBlock(in_ch, out_ch))
        
        self.res_blocks = nn.Sequential(*res_blocks)
        
        # 最终特征维度
        self.feature_dim = feature_channels[-1] if feature_channels else 512
        
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout)
        
        # 全连接层 - SBP预测
        self.fc_sbp = nn.Sequential(
            nn.Linear(self.feature_dim, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个SBP值
        )
        
        # 全连接层 - DBP预测
        self.fc_dbp = nn.Sequential(
            nn.Linear(self.feature_dim, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个DBP值
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, input_channels, length)
        
        Returns:
            (sbp, dbp): SBP和DBP预测值，每个形状为 (batch, 1)
        """
        # 使用encode方法提取特征（已经包含全局平均池化）
        x = self.encode(x)  # (batch, feature_dim)
        
        # Dropout
        x = self.dropout_layer(x)
        
        # 通过两个全连接层分别预测SBP和DBP
        # FC层直接输出归一化的值（例如1.2表示120mmHg），计算误差时需要乘以100恢复真实值
        sbp = self.fc_sbp(x)  # (batch, 1) 输出归一化值，如1.2表示120mmHg
        dbp = self.fc_dbp(x)  # (batch, 1) 输出归一化值，如0.8表示80mmHg
        
        return sbp, dbp
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码器：提取全连接层之前的特征（包含全局平均池化）
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
        
        Returns:
            features: 特征张量，形状为 (batch, feature_dim) - 已进行全局平均池化
        """
        # 多尺度特征提取
        x = self.mfe(x)  # (batch, 32, length)
        
        # 残差块序列
        x = self.res_blocks(x)  # (batch, feature_dim, length)
        
        # 全局平均池化
        x = F.adaptive_avg_pool1d(x, 1)  # (batch, feature_dim, 1)
        x = torch.flatten(x, 1)  # (batch, feature_dim)
        
        return x
    
    def get_post_encode_parameters(self):
        """
        获取encoder之后需要训练的参数（包括dropout、FC层等）
        
        Returns:
            参数迭代器，包含所有encoder之后需要训练的参数
        """
        post_encode_params = []
        # Dropout层（通常没有参数，但为了完整性包含）
        if hasattr(self, 'dropout_layer') and hasattr(self.dropout_layer, 'parameters'):
            post_encode_params.extend(self.dropout_layer.parameters())
        # FC层
        if hasattr(self, 'fc_sbp'):
            post_encode_params.extend(self.fc_sbp.parameters())
        if hasattr(self, 'fc_dbp'):
            post_encode_params.extend(self.fc_dbp.parameters())
        
        return post_encode_params
    
    def get_model_info(self) -> dict:
        """
        获取模型信息
        
        Returns:
            包含模型参数的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'input_channels': self.input_channels,
            'dropout': self.dropout,
            'fc_hidden_size': self.fc_hidden_size,
            'num_residual_blocks': len(self.res_blocks),
            'feature_dim': self.feature_dim,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        }


def get_device(device: Optional[str] = None) -> torch.device:
    """
    获取设备对象
    
    Args:
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        设备对象
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA不可用，将使用CPU")
        device = 'cpu'
    
    return torch.device(device)


def create_model(
    input_channels: int = 1,
    dropout: float = 0.0,
    fc_hidden_size: int = 128,
    num_residual_blocks: int = 8,
    feature_channels: list = None,
    device: Optional[str] = None
) -> RFBPBloodPressure:
    """
    创建模型的便捷函数
    
    Args:
        input_channels: 输入通道数
        dropout: Dropout概率
        fc_hidden_size: 全连接层隐藏层大小
        num_residual_blocks: 残差块数量
        feature_channels: 每个残差块的通道数列表（可选，默认使用[32, 64, 64, 128, 128, 256, 256, 512, 512]）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    model = RFBPBloodPressure(
        input_channels=input_channels,
        dropout=dropout,
        fc_hidden_size=fc_hidden_size,
        num_residual_blocks=num_residual_blocks,
        feature_channels=feature_channels
    )
    
    # 将模型移动到指定设备
    device_obj = get_device(device)
    model = model.to(device_obj)
    
    return model


def load_config(config: dict, device: Optional[str] = None) -> RFBPBloodPressure:
    """
    从配置字典加载模型
    
    Args:
        config: 配置字典，应包含以下键：
            - input_channels: 输入通道数
            - dropout: Dropout概率
            - fc_hidden_size: 全连接层隐藏层大小
            - num_residual_blocks: 残差块数量（可选，默认为8）
            - feature_channels: 每个残差块的通道数列表（可选，默认使用[32, 64, 64, 128, 128, 256, 256, 512, 512]）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    return create_model(
        input_channels=config['input_channels'],
        dropout=config['dropout'],
        fc_hidden_size=config['fc_hidden_size'],
        num_residual_blocks=config.get('num_residual_blocks', 8),
        feature_channels=config.get('feature_channels', None),
        device=device
    )


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试RFBP血压预测模型")
    print("=" * 60)
    
    # 设备设置（None表示自动检测，也可以手动指定 'cpu' 或 'cuda'）
    device = None  # 自动检测设备
    
    device_obj = get_device(device)
    print(f"\n使用设备: {device_obj}")
    if device_obj.type == 'cuda':
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")
    
    batch_size = 32
    channels = 10
    points_len = 800
    
    # 创建模型（会自动移动到指定设备）
    model = create_model(
        input_channels=channels,
        dropout=0.0,
        fc_hidden_size=128,
        num_residual_blocks=8,
        device=device
    )
    
    # 创建随机输入: (batch, channel, points_len)
    x = torch.randn(batch_size, channels, points_len, device=device_obj)
    print(f"\n输入形状: {x.shape}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        sbp, dbp = model(x)
    
    print(f"SBP输出形状: {sbp.shape}")
    print(f"DBP输出形状: {dbp.shape}")
    
    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
