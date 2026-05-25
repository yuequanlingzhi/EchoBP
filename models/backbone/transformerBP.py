"""
Transformer模型，用于从PPG时序信号预测血压（SBP和DBP）
输入: (batch, channel, points_len) 的PPG时序信号
输出: SBP和DBP两个血压预测值
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import math
import time


class PerformerAttention(nn.Module):
    """
    Performer注意力机制，使用线性注意力替代标准注意力
    基于论文: "Rethinking Attention with Performers" (ICLR 2021)
    使用随机特征（Random Features）来近似标准注意力，复杂度从O(n²)降低到O(n)
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        feature_dim: int = 256,
        dropout: float = 0.1
    ):
        """
        初始化Performer注意力
        
        Args:
            d_model: 模型维度
            nhead: 注意力头数
            feature_dim: 随机特征维度（建议值为d_model的1-2倍）
            dropout: Dropout概率
        """
        super(PerformerAttention, self).__init__()
        assert d_model % nhead == 0, "d_model必须是nhead的倍数"
        
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.feature_dim = feature_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Q, K, V投影层
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # 随机特征矩阵（可学习的）
        # 使用正交初始化来生成随机特征
        self.register_buffer('random_matrix', self._generate_random_matrix())
    
    def _generate_random_matrix(self):
        """生成随机特征矩阵"""
        # 使用正交初始化
        # 创建一个随机矩阵并归一化
        matrix = torch.randn(self.head_dim, self.feature_dim)
        # 使用SVD分解得到正交矩阵（更稳定的方法）
        try:
            # 尝试使用torch.linalg.svd（PyTorch 1.9+）
            u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
            return (u @ vh).T  # (feature_dim, head_dim)
        except AttributeError:
            # 降级方案：使用归一化的随机矩阵
            matrix = matrix / torch.norm(matrix, dim=0, keepdim=True)
            return matrix.T  # (feature_dim, head_dim)
    
    def _random_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        将输入映射到随机特征空间
        
        Args:
            x: 输入张量，形状为 (batch, nhead, seq_len, head_dim)
        
        Returns:
            随机特征，形状为 (batch, nhead, seq_len, feature_dim)
        """
        # 使用ReLU激活的随机特征
        # φ(x) = exp(-||x||²/2) * h(√(2/d) * Wx)
        # 其中h是ReLU，W是随机矩阵
        # random_matrix的形状是 (feature_dim, head_dim)
        x_normalized = x * math.sqrt(2.0 / self.head_dim)  # (batch, nhead, seq_len, head_dim)
        # 使用einsum进行批量矩阵乘法: bnhd, fd -> bnhf
        projected = torch.einsum('bnhd,fd->bnhf', x_normalized, self.random_matrix)  # (batch, nhead, seq_len, feature_dim)
        # 使用ReLU作为h函数
        return nn.functional.relu(projected)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            query: 查询张量，形状为 (batch, seq_len, d_model)
            key: 键张量，形状为 (batch, seq_len, d_model)
            value: 值张量，形状为 (batch, seq_len, d_model)
            mask: 可选的掩码张量
        
        Returns:
            输出张量，形状为 (batch, seq_len, d_model)
        """
        batch_size, seq_len, _ = query.shape
        
        # 投影到Q, K, V
        Q = self.q_proj(query)  # (batch, seq_len, d_model)
        K = self.k_proj(key)    # (batch, seq_len, d_model)
        V = self.v_proj(value)   # (batch, seq_len, d_model)
        
        # 重塑为多头形式
        Q = Q.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)  # (batch, nhead, seq_len, head_dim)
        K = K.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)  # (batch, nhead, seq_len, head_dim)
        V = V.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)  # (batch, nhead, seq_len, head_dim)
        
        # 计算随机特征
        Q_features = self._random_features(Q)  # (batch, nhead, seq_len, feature_dim)
        K_features = self._random_features(K)  # (batch, nhead, seq_len, feature_dim)
        
        # 线性注意力计算
        # 标准注意力: QK^T V
        # Performer: Q' (K'^T V)，其中Q'和K'是随机特征
        K_features_T = K_features.transpose(-2, -1)  # (batch, nhead, feature_dim, seq_len)
        KV = torch.matmul(K_features_T, V)  # (batch, nhead, feature_dim, head_dim)
        
        # 归一化项
        K_sum = K_features.sum(dim=-2, keepdim=True)  # (batch, nhead, 1, feature_dim)
        
        # 计算输出
        QKV = torch.matmul(Q_features, KV)  # (batch, nhead, seq_len, head_dim)
        QK_sum = torch.matmul(Q_features, K_sum.transpose(-2, -1))  # (batch, nhead, seq_len, 1)
        
        # 归一化
        output = QKV / (QK_sum + 1e-8)  # (batch, nhead, seq_len, head_dim)
        
        # 重塑并投影
        output = output.transpose(1, 2).contiguous()  # (batch, seq_len, nhead, head_dim)
        output = output.view(batch_size, seq_len, self.d_model)  # (batch, seq_len, d_model)
        
        output = self.out_proj(output)
        output = self.dropout(output)
        
        return output


class PerformerEncoderLayer(nn.Module):
    """
    Performer编码器层
    使用Performer注意力替代标准Transformer注意力
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = 'relu',
        performer_feature_dim: int = 256
    ):
        """
        初始化Performer编码器层
        
        Args:
            d_model: 模型维度
            nhead: 注意力头数
            dim_feedforward: 前馈网络维度
            dropout: Dropout概率
            activation: 激活函数，'relu' 或 'gelu'
            performer_feature_dim: Performer的随机特征维度
        """
        super(PerformerEncoderLayer, self).__init__()
        
        # Performer注意力
        self.self_attn = PerformerAttention(
            d_model=d_model,
            nhead=nhead,
            feature_dim=performer_feature_dim,
            dropout=dropout
        )
        
        # 前馈网络
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        # 激活函数
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"不支持的激活函数: {activation}")
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            src: 输入张量，形状为 (batch, seq_len, d_model)
            src_mask: 可选的掩码张量
        
        Returns:
            输出张量，形状为 (batch, seq_len, d_model)
        """
        # 自注意力 + 残差连接
        src2 = self.self_attn(src, src, src, src_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        # 前馈网络 + 残差连接
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        
        return src


class PerformerEncoder(nn.Module):
    """
    Performer编码器
    多层Performer编码器层的堆叠
    """
    
    def __init__(
        self,
        encoder_layer: PerformerEncoderLayer,
        num_layers: int
    ):
        """
        初始化Performer编码器
        
        Args:
            encoder_layer: Performer编码器层
            num_layers: 层数
        """
        super(PerformerEncoder, self).__init__()
        self.layers = nn.ModuleList([encoder_layer for _ in range(num_layers)])
    
    def forward(self, src: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            src: 输入张量，形状为 (batch, seq_len, d_model)
            mask: 可选的掩码张量
        
        Returns:
            输出张量，形状为 (batch, seq_len, d_model)
        """
        output = src
        for layer in self.layers:
            output = layer(output, mask)
        return output


class InitialChannelSelection(nn.Module):
    """
    初始通道选择模块
    
    支持三种方法：
    1. 1x1卷积：直接通过1x1卷积将input_channels映射到output_channels
    2. 通道注意力：先应用通道注意力机制，然后通过1x1卷积映射到output_channels
    3. 双流差分压缩：原始信号和差分信号分别提取特征后融合，高效保留变化率信息
    """
    
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        method: str = "1x1_conv",
        reduction: int = 16
    ):
        """
        初始化通道选择模块
        
        Args:
            input_channels: 输入通道数
            output_channels: 输出通道数
            method: 选择方法，"1x1_conv"、"channel_attention" 或 "differential_fusion"
            reduction: 通道注意力的降维比例（仅在method="channel_attention"时有效）
        """
        super(InitialChannelSelection, self).__init__()
        
        self.method = method
        
        if method == "1x1_conv":
            # 方法1：直接使用1x1卷积
            self.selection = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    output_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm1d(output_channels),
                nn.ReLU(inplace=True)
            )
        elif method == "channel_attention":
            # 方法2：通道注意力 + 1x1卷积
            # 通道注意力部分（保持空间维度）
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),  # (batch, input_channels, 1)
                nn.Flatten(),  # (batch, input_channels)
                nn.Linear(input_channels, input_channels // reduction, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(input_channels // reduction, input_channels, bias=False),
                nn.Sigmoid()
            )
            # 1x1卷积映射到output_channels
            self.conv = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    output_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm1d(output_channels),
                nn.ReLU(inplace=True)
            )
        elif method == "differential_fusion":
            # 方法3：双流差分压缩（Dual-Stream Differential Compression）
            # 不直接拼接成2*input_channels通道，而是分两路特征提取后融合
            # 优势：既保留了差分提供的高频变化率信息，又没有增加后续主干网络的负担
            
            # 确保output_channels是偶数，以便平均分配
            assert output_channels % 2 == 0, f"output_channels ({output_channels}) 必须是偶数，以便分配给原始信号和差分信号各一半"
            
            half_channels = output_channels // 2
            
            # 原始信号分支：input_channels -> output_channels/2
            self.raw_conv = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    half_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm1d(half_channels),
                nn.ReLU(inplace=True)
            )
            
            # 差分信号分支：input_channels -> output_channels/2
            self.diff_conv = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    half_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm1d(half_channels),
                nn.ReLU(inplace=True)
            )
        else:
            raise ValueError(f"Unknown method: {method}. Must be '1x1_conv', 'channel_attention', or 'differential_fusion'")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, input_channels, length)
        
        Returns:
            输出张量，形状为 (batch, output_channels, length)
        """
        if self.method == "1x1_conv":
            return self.selection(x)
        elif self.method == "channel_attention":
            b, c, l = x.size()
            # 计算通道注意力权重
            attention_weights = self.channel_attention(x)  # (batch, input_channels)
            attention_weights = attention_weights.view(b, c, 1)  # (batch, input_channels, 1)
            # 应用注意力权重
            x = x * attention_weights  # (batch, input_channels, length)
            # 通过1x1卷积映射到output_channels
            x = self.conv(x)  # (batch, output_channels, length)
            return x
        else:  # differential_fusion
            # 1. 计算一阶差分
            # torch.diff 计算相邻元素的差值，输出长度会减1
            # 使用 prepend 参数在开头添加第一个元素，保持长度一致
            diff = torch.diff(x, dim=-1, prepend=x[..., 0:1])  # (batch, input_channels, length)
            
            # 2. 分别提取原始信号和差分信号的特征
            x_raw_feat = self.raw_conv(x)      # (batch, output_channels/2, length)
            x_diff_feat = self.diff_conv(diff)  # (batch, output_channels/2, length)
            
            # 3. 拼接融合
            x_fused = torch.cat([x_raw_feat, x_diff_feat], dim=1)  # (batch, output_channels, length)
            
            return x_fused


class TransformerBloodPressure(nn.Module):
    """
    Transformer模型，用于血压预测
    
    架构：
    - 输入层：PPG时序信号特征序列
    - 位置编码：为序列添加位置信息
    - Transformer Encoder：多层Transformer编码器
    - 输出层：两个全连接层分别输出SBP和DBP
    """
    
    def __init__(
        self,
        input_channels: int = 10,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        fc_hidden_size: int = 128,
        activation: str = 'relu',
        use_initial_channel_selection: bool = False,
        initial_channel_selection_method: str = "1x1_conv",
        initial_channel_selection_reduction: int = 16,
        use_performer: bool = False,
        performer_feature_dim: int = 256
    ):
        """
        初始化模型
        
        Args:
            input_channels: 输入通道数（PPG信号的特征维度）
            d_model: Transformer模型维度
            nhead: 多头注意力的头数
            num_layers: Transformer编码器层数
            dim_feedforward: 前馈网络维度
            dropout: Dropout概率
            fc_hidden_size: 全连接层隐藏层大小
            activation: 激活函数，'relu' 或 'gelu'
            use_initial_channel_selection: 是否在最开始使用通道选择（True）或保持原架构（False）
            initial_channel_selection_method: 通道选择方法，"1x1_conv" 或 "channel_attention"
            initial_channel_selection_reduction: 通道注意力的降维比例（仅在method="channel_attention"时有效）
            use_performer: 是否使用Performer架构替换Transformer架构
            performer_feature_dim: Performer的随机特征维度（仅在use_performer=true时有效）
        """
        super(TransformerBloodPressure, self).__init__()
        
        self.input_channels = input_channels
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.fc_hidden_size = fc_hidden_size
        self.use_initial_channel_selection = use_initial_channel_selection
        self.initial_channel_selection_method = initial_channel_selection_method
        self.initial_channel_selection_reduction = initial_channel_selection_reduction
        self.use_performer = use_performer
        self.performer_feature_dim = performer_feature_dim
        
        # 可选的初始通道选择模块：将input_channels映射到d_model
        if use_initial_channel_selection:
            self.initial_channel_selection = InitialChannelSelection(
                input_channels=input_channels,
                output_channels=d_model,
                method=initial_channel_selection_method,
                reduction=initial_channel_selection_reduction
            )
            # 如果使用通道选择，input_projection的输入通道数应该是d_model
            projection_input_channels = d_model
        else:
            self.initial_channel_selection = nn.Identity()
            # 如果不使用通道选择，input_projection的输入通道数是input_channels
            projection_input_channels = input_channels
        
        # 输入投影层：将输入通道数投影到d_model
        self.input_projection = nn.Linear(projection_input_channels, d_model)
        
        # 位置编码（可学习的）
        self.pos_encoder = nn.Parameter(torch.randn(1, 1000, d_model))  # 支持最大1000个时间步
        
        # 根据配置选择使用Transformer或Performer编码器
        if use_performer:
            # Performer编码器
            performer_layer = PerformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                performer_feature_dim=performer_feature_dim
            )
            self.transformer_encoder = PerformerEncoder(
                encoder_layer=performer_layer,
                num_layers=num_layers
            )
        else:
            # 标准Transformer编码器
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                batch_first=True
            )
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers
            )
        
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout)
        
        # 全连接层 - SBP预测
        self.fc_sbp = nn.Sequential(
            nn.Linear(d_model, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个SBP值
        )
        
        # 全连接层 - DBP预测
        self.fc_dbp = nn.Sequential(
            nn.Linear(d_model, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_size, 1)  # 输出单个DBP值
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码器：提取全连接层之前的特征（包含全局平均池化）
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
               会自动转换为 (batch, points_len, channel) 格式
        
        Returns:
            features: 特征张量，形状为 (batch, d_model) - 已进行全局平均池化
        """
        # 可选的初始通道选择模块：将input_channels映射到d_model
        x = self.initial_channel_selection(x)  # (batch, d_model, points_len) 或 (batch, input_channels, points_len)
        
        # 输入形状转换: (batch, channel, points_len) -> (batch, points_len, channel)
        x = x.transpose(1, 2)  # (batch, channel, points_len) -> (batch, points_len, channel)
        batch_size, seq_len, _ = x.shape
        
        # 输入投影
        x = self.input_projection(x)  # (batch, points_len, d_model)
        
        # 添加位置编码
        if seq_len <= self.pos_encoder.size(1):
            pos_encoding = self.pos_encoder[:, :seq_len, :]
        else:
            # 如果序列长度超过预设，使用插值
            pos_encoding = nn.functional.interpolate(
                self.pos_encoder.transpose(1, 2),
                size=seq_len,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
        
        x = x + pos_encoding
        
        # Transformer编码
        x = self.transformer_encoder(x)  # (batch, points_len, d_model)
        
        # 全局平均池化：对序列长度维度求平均
        x = x.mean(dim=1)  # (batch, d_model)
        
        return x
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
               会自动转换为 (batch, points_len, channel) 格式
        
        Returns:
            sbp: 收缩压预测值，形状为 (batch, 1)
            dbp: 舒张压预测值，形状为 (batch, 1)
        """
        # 使用encode方法提取特征（已经包含全局平均池化）
        x = self.encode(x)  # (batch, d_model)
        
        # Dropout
        x = self.dropout_layer(x)
        
        # 通过两个全连接层分别预测SBP和DBP
        # FC层直接输出归一化的值（例如1.2表示120mmHg），计算误差时需要乘以100恢复真实值
        sbp = self.fc_sbp(x)  # (batch, 1) 输出归一化值，如1.2表示120mmHg
        dbp = self.fc_dbp(x)  # (batch, 1) 输出归一化值，如0.8表示80mmHg
        
        return sbp, dbp
    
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
            'd_model': self.d_model,
            'nhead': self.nhead,
            'num_layers': self.num_layers,
            'dim_feedforward': self.dim_feedforward,
            'dropout': self.dropout,
            'fc_hidden_size': self.fc_hidden_size,
            'use_initial_channel_selection': self.use_initial_channel_selection,
            'initial_channel_selection_method': self.initial_channel_selection_method,
            'initial_channel_selection_reduction': self.initial_channel_selection_reduction,
            'use_performer': self.use_performer,
            'performer_feature_dim': self.performer_feature_dim,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        }


def get_device(device: Optional[str] = None) -> torch.device:
    """
    获取计算设备（CPU或CUDA）
    
    Args:
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        torch.device对象
    """
    if device is None:
        # 自动检测：如果有CUDA可用则使用CUDA，否则使用CPU
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA不可用，将使用CPU")
        device = 'cpu'
    
    return torch.device(device)


def create_model(
    input_channels: int = 10,
    d_model: int = 256,
    nhead: int = 8,
    num_layers: int = 4,
    dim_feedforward: int = 1024,
    dropout: float = 0.1,
    fc_hidden_size: int = 128,
    activation: str = 'relu',
    use_initial_channel_selection: bool = False,
    initial_channel_selection_method: str = "1x1_conv",
    initial_channel_selection_reduction: int = 16,
    use_performer: bool = False,
    performer_feature_dim: int = 256,
    device: Optional[str] = None
) -> TransformerBloodPressure:
    """
    创建模型的便捷函数
    
    Args:
        input_channels: 输入通道数
        d_model: Transformer模型维度
        nhead: 多头注意力的头数
        num_layers: Transformer编码器层数
        dim_feedforward: 前馈网络维度
        dropout: Dropout概率
        fc_hidden_size: 全连接层隐藏层大小
        activation: 激活函数，'relu' 或 'gelu'
        use_initial_channel_selection: 是否在最开始使用通道选择
        initial_channel_selection_method: 通道选择方法，"1x1_conv" 或 "channel_attention"
        initial_channel_selection_reduction: 通道注意力的降维比例（仅在method="channel_attention"时有效）
        use_performer: 是否使用Performer架构替换Transformer架构
        performer_feature_dim: Performer的随机特征维度（仅在use_performer=true时有效）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    model = TransformerBloodPressure(
        input_channels=input_channels,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        fc_hidden_size=fc_hidden_size,
        activation=activation,
        use_initial_channel_selection=use_initial_channel_selection,
        initial_channel_selection_method=initial_channel_selection_method,
        initial_channel_selection_reduction=initial_channel_selection_reduction,
        use_performer=use_performer,
        performer_feature_dim=performer_feature_dim
    )
    
    # 将模型移动到指定设备
    device_obj = get_device(device)
    model = model.to(device_obj)
    
    return model


def load_config(config: dict, device: Optional[str] = None) -> TransformerBloodPressure:
    """
    从配置字典加载模型
    
    Args:
        config: 配置字典，应包含以下键：
            - input_channels: 输入通道数
            - d_model: Transformer模型维度
            - nhead: 多头注意力的头数
            - num_layers: Transformer编码器层数
            - dim_feedforward: 前馈网络维度
            - dropout: Dropout概率
            - fc_hidden_size: 全连接层隐藏层大小
            - activation: 激活函数（可选，默认为'relu'）
            - use_initial_channel_selection: 是否在最开始使用通道选择（可选，默认为False）
            - initial_channel_selection_method: 通道选择方法（可选，默认为"1x1_conv"），"1x1_conv" 或 "channel_attention"
            - initial_channel_selection_reduction: 通道注意力的降维比例（可选，默认为16，仅在method="channel_attention"时有效）
            - use_performer: 是否使用Performer架构替换Transformer架构（可选，默认为False）
            - performer_feature_dim: Performer的随机特征维度（可选，默认为256，仅在use_performer=true时有效）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    return create_model(
        input_channels=config['input_channels'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dim_feedforward=config['dim_feedforward'],
        dropout=config['dropout'],
        fc_hidden_size=config['fc_hidden_size'],
        activation=config.get('activation', 'relu'),
        use_initial_channel_selection=config.get('use_initial_channel_selection', False),
        initial_channel_selection_method=config.get('initial_channel_selection_method', '1x1_conv'),
        initial_channel_selection_reduction=config.get('initial_channel_selection_reduction', 16),
        use_performer=config.get('use_performer', False),
        performer_feature_dim=config.get('performer_feature_dim', 256),
        device=device
    )


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试Transformer血压预测模型")
    print("=" * 60)
    
    # 设备设置（None表示自动检测，也可以手动指定 'cpu' 或 'cuda'）
    device = None  # 自动检测设备
    # device = 'cpu'  # 强制使用CPU
    # device = 'cuda'  # 强制使用CUDA（如果可用）
    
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
        d_model=256,
        nhead=8,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        fc_hidden_size=128,
        activation='relu',
        device=device
    )

    # 创建随机输入: (batch, channel, points_len)
    # 注意：输入数据也需要移动到相同的设备
    x = torch.randn(batch_size, channels, points_len, device=device_obj)
    print(f"\n输入形状: {x.shape}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        # 预热（GPU首次运行可能较慢）
        _ = model(x)
        
        time_start = time.time()
        test_batch_size = 100
        for _ in range(test_batch_size):
            sbp, dbp = model(x)
        time_end = time.time()
        avg_time = (time_end - time_start) / test_batch_size
        print(f"\n推理时间: {avg_time*1000:.2f}毫秒/batch ({avg_time:.4f}秒/batch)")
    
    print(f"SBP输出形状: {sbp.shape}")
    print(f"DBP输出形状: {dbp.shape}")
    
    # 打印模型信息
    model_info = model.get_model_info()
    print(f"\n模型参数数量: {model_info['total_parameters']:,}")

