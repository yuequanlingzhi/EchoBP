"""
AEBP (Accurate and Efficient BP) 模型，用于从PPG时序信号预测血压（SBP和DBP）
基于论文中的架构，使用Depthwise Separable Convolution和Residual Blocks
输入: (batch, channel, points_len) 的PPG时序信号
输出: SBP和DBP两个血压预测值
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import time


class DepthwiseSeparableConv1d(nn.Module):
    """
    深度可分离卷积（Depthwise Separable Convolution）
    
    将标准卷积分解为两个步骤：
    1. Depthwise Convolution: 对每个输入通道独立进行卷积
    2. Pointwise Convolution: 使用1x1卷积进行通道融合
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = False,
        apply_relu: bool = True
    ):
        """
        初始化深度可分离卷积
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长
            padding: 填充（如果为None，则自动计算以保持空间维度）
            bias: 是否使用偏置
            apply_relu: 是否在最后应用ReLU（False用于ResNet块的第二次卷积）
        """
        super(DepthwiseSeparableConv1d, self).__init__()
        
        # 自动计算padding以保持空间维度
        if padding is None:
            padding = kernel_size // 2
        
        # Depthwise Convolution: 每个输入通道独立卷积
        # groups=in_channels 表示每个输入通道独立卷积
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,  # 关键：groups=in_channels实现depthwise
            bias=bias
        )
        self.bn_depthwise = nn.BatchNorm1d(in_channels)
        
        # Pointwise Convolution: 1x1卷积进行通道融合
        self.pointwise = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias
        )
        self.bn_pointwise = nn.BatchNorm1d(out_channels)
        
        self.relu = nn.ReLU(inplace=True) if apply_relu else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, in_channels, length)
        
        Returns:
            输出张量，形状为 (batch, out_channels, length)
        """
        # Depthwise Convolution
        x = self.depthwise(x)
        x = self.bn_depthwise(x)
        x = self.relu(x)
        
        # Pointwise Convolution
        x = self.pointwise(x)
        x = self.bn_pointwise(x)
        x = self.relu(x)
        
        return x


class ChannelAttention1D(nn.Module):
    """
    1D通道注意力模块（Channel Attention Module）
    
    基于SE（Squeeze-and-Excitation）模块的思想：
    1. 全局平均池化（Squeeze）
    2. 两个全连接层学习通道间依赖关系（Excitation）
    3. 使用Sigmoid生成通道权重
    4. 将权重应用到原始特征上
    5. 最后进行全局平均池化得到特征向量
    """
    
    def __init__(
        self,
        channels: int,
        reduction: int = 16
    ):
        """
        初始化通道注意力模块
        
        Args:
            channels: 输入通道数
            reduction: 降维比例（用于减少全连接层的参数量）
        """
        super(ChannelAttention1D, self).__init__()
        
        self.channels = channels
        self.reduction = reduction
        
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # 两个全连接层：降维 -> 升维
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, channels, length)
        
        Returns:
            输出张量，形状为 (batch, channels)
        """
        b, c, l = x.size()
        
        # Squeeze: 全局平均池化
        y = self.avgpool(x)  # (batch, channels, 1)
        y = y.view(b, c)  # (batch, channels)
        
        # Excitation: 学习通道权重
        y = self.fc(y)  # (batch, channels)
        y = y.view(b, c, 1)  # (batch, channels, 1)
        
        # 将权重应用到原始特征
        x = x * y  # (batch, channels, length)
        
        # 最后进行全局平均池化得到特征向量
        x = self.avgpool(x)  # (batch, channels, 1)
        x = x.view(b, c)  # (batch, channels)
        
        return x


class InitialChannelSelection(nn.Module):
    """
    初始通道选择模块
    
    支持两种方法：
    1. 1x1卷积：直接通过1x1卷积将input_channels映射到base_channels
    2. 通道注意力：先应用通道注意力机制，然后通过1x1卷积映射到base_channels
    """
    
    def __init__(
        self,
        input_channels: int,
        base_channels: int,
        method: str = "1x1_conv",
        reduction: int = 16
    ):
        """
        初始化通道选择模块
        
        Args:
            input_channels: 输入通道数
            base_channels: 输出通道数（base_channels）
            method: 选择方法，"1x1_conv" 或 "channel_attention"
            reduction: 通道注意力的降维比例（仅在method="channel_attention"时有效）
        """
        super(InitialChannelSelection, self).__init__()
        
        self.method = method
        
        if method == "1x1_conv":
            # 方法1：直接使用1x1卷积
            self.selection = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    base_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm1d(base_channels),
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
            # 1x1卷积映射到base_channels
            self.conv = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    base_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm1d(base_channels),
                nn.ReLU(inplace=True)
            )
        else:
            raise ValueError(f"Unknown method: {method}. Must be '1x1_conv' or 'channel_attention'")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, input_channels, length)
        
        Returns:
            输出张量，形状为 (batch, base_channels, length)
        """
        if self.method == "1x1_conv":
            return self.selection(x)
        else:  # channel_attention
            b, c, l = x.size()
            # 计算通道注意力权重
            attention_weights = self.channel_attention(x)  # (batch, input_channels)
            attention_weights = attention_weights.view(b, c, 1)  # (batch, input_channels, 1)
            # 应用注意力权重
            x = x * attention_weights  # (batch, input_channels, length)
            # 通过1x1卷积映射到base_channels
            x = self.conv(x)  # (batch, base_channels, length)
            return x


class ResidualBlock1D(nn.Module):
    """
    1D残差块（Residual Block）
    
    架构（基于论文）：
    - 主路径：两次Depthwise Separable Convolution + BN + ReLU
    - Shortcut连接：直接连接输入到输出
    - 加法操作：主路径输出 + Shortcut
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_dsconv: bool = True
    ):
        """
        初始化残差块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长（只在第一个DSConv中使用）
            use_dsconv: 是否使用深度可分离卷积（True）或标准卷积（False）
        """
        super(ResidualBlock1D, self).__init__()
        
        self.use_dsconv = use_dsconv
        
        # 主路径：两次DSConv（或标准卷积）
        if use_dsconv:
            # 第一次DSConv（可能包含stride下采样，包含ReLU）
            self.conv1 = DepthwiseSeparableConv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                apply_relu=True
            )
            # 第二次DSConv（stride=1，保持空间维度，不包含最后的ReLU，因为残差连接后会加ReLU）
            self.conv2 = DepthwiseSeparableConv1d(
                out_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=1,
                apply_relu=False
            )
        else:
            # 使用标准卷积
            padding = kernel_size // 2
            # 第一次卷积（可能包含stride下采样）
            self.conv1 = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    bias=False
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True)
            )
            # 第二次卷积（stride=1，保持空间维度）
            self.conv2 = nn.Sequential(
                nn.Conv1d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding,
                    bias=False
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True)
            )
        
        # Shortcut连接
        # 如果输入输出通道数或空间维度不同，需要调整shortcut
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, in_channels, length)
        
        Returns:
            输出张量，形状为 (batch, out_channels, length)
        """
        identity = self.shortcut(x)
        
        # 主路径：两次DSConv（或标准卷积）
        out = self.conv1(x)
        out = self.conv2(out)
        
        # 残差连接
        out = out + identity
        out = self.relu(out)
        
        return out


class AEBPBloodPressure(nn.Module):
    """
    AEBP (Accurate and Efficient BP) 模型，用于血压预测
    
    架构（基于论文）：
    - 输入层：PPG时序信号
    - 初始卷积层：将输入通道数扩展到64
    - 3个Residual Block（使用Depthwise Separable Convolution）
    - 全局平均池化或通道注意力机制（可选）
    - 两个全连接层分别输出SBP和DBP
    """
    
    def __init__(
        self,
        input_channels: int = 10,
        base_channels: int = 64,
        num_residual_blocks: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.0,
        fc_hidden_size: int = 128,
        use_dsconv: bool = True,
        use_channel_attention: bool = False,
        attention_reduction: int = 16,
        use_initial_channel_selection: bool = False,
        initial_channel_selection_method: str = "1x1_conv",
        initial_channel_selection_reduction: int = 16
    ):
        """
        初始化模型
        
        Args:
            input_channels: 输入通道数（PPG信号的特征维度）
            base_channels: 基础通道数（初始卷积层和Residual Block的输出通道数）
            num_residual_blocks: Residual Block的数量（论文中使用3个）
            kernel_size: 卷积核大小
            dropout: Dropout概率
            fc_hidden_size: 全连接层隐藏层大小
            use_dsconv: 是否使用深度可分离卷积（True）或标准卷积（False）
            use_channel_attention: 是否使用通道注意力机制替代全局平均池化（True）或使用全局平均池化（False）
            attention_reduction: 通道注意力的降维比例（仅在use_channel_attention=True时有效）
            use_initial_channel_selection: 是否在最开始使用通道选择（True）或保持原架构（False）
            initial_channel_selection_method: 通道选择方法，"1x1_conv" 或 "channel_attention"
            initial_channel_selection_reduction: 通道注意力的降维比例（仅在method="channel_attention"时有效）
        """
        super(AEBPBloodPressure, self).__init__()
        
        self.input_channels = input_channels
        self.base_channels = base_channels
        self.num_residual_blocks = num_residual_blocks
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.fc_hidden_size = fc_hidden_size
        self.use_dsconv = use_dsconv
        self.use_channel_attention = use_channel_attention
        self.attention_reduction = attention_reduction
        self.use_initial_channel_selection = use_initial_channel_selection
        self.initial_channel_selection_method = initial_channel_selection_method
        self.initial_channel_selection_reduction = initial_channel_selection_reduction
        
        # 可选的初始通道选择模块：将input_channels映射到base_channels
        if use_initial_channel_selection:
            self.initial_channel_selection = InitialChannelSelection(
                input_channels=input_channels,
                base_channels=base_channels,
                method=initial_channel_selection_method,
                reduction=initial_channel_selection_reduction
            )
            # 如果使用通道选择，initial_conv的输入通道数应该是base_channels
            initial_conv_input_channels = base_channels
        else:
            self.initial_channel_selection = nn.Identity()
            # 如果不使用通道选择，initial_conv的输入通道数是input_channels
            initial_conv_input_channels = input_channels
        
        # 初始卷积层：将输入通道数扩展到base_channels
        # 论文中：1×1000 → 64×1000（stride=1）
        self.initial_conv = nn.Sequential(
            nn.Conv1d(
                initial_conv_input_channels,
                base_channels,
                kernel_size=7,
                stride=1,
                padding=3,
                bias=False
            ),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # Residual Blocks
        # 论文中使用3个Residual Block，每个block内部进行下采样
        self.residual_blocks = nn.ModuleList()
        for i in range(num_residual_blocks):
            # 第一个block使用stride=1，后续block可以使用stride=2进行下采样
            # 论文中：64×1000 → ... → 1×250 或 1×110
            # 这里我们让每个block保持stride=1，通过后续的pooling或conv进行下采样
            stride = 2 if i > 0 else 1  # 第一个block保持尺寸，后续block下采样
            self.residual_blocks.append(
                ResidualBlock1D(
                    base_channels,
                    base_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    use_dsconv=use_dsconv
                )
            )
        
        # 全局平均池化或通道注意力
        if use_channel_attention:
            self.pooling = ChannelAttention1D(
                channels=base_channels,
                reduction=attention_reduction
            )
        else:
            self.pooling = nn.AdaptiveAvgPool1d(1)
        
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # 全连接层 - SBP预测
        self.fc_sbp = nn.Sequential(
            nn.Linear(base_channels, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(fc_hidden_size, 1)  # 输出单个SBP值
        )
        
        # 全连接层 - DBP预测
        self.fc_dbp = nn.Sequential(
            nn.Linear(base_channels, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(fc_hidden_size, 1)  # 输出单个DBP值
        )
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码器：提取全连接层之前的特征（包含池化或通道注意力）
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
        
        Returns:
            features: 特征张量，形状为 (batch, base_channels) - 已进行池化
        """
        # 可选的初始通道选择模块
        x = self.initial_channel_selection(x)  # (batch, base_channels, points_len) 或 (batch, input_channels, points_len)
        
        # 初始卷积层
        x = self.initial_conv(x)  # (batch, base_channels, points_len)
        
        # Residual Blocks
        for residual_block in self.residual_blocks:
            x = residual_block(x)
        
        # 全局平均池化或通道注意力
        if self.use_channel_attention:
            # 通道注意力模块内部已经进行了全局平均池化，直接返回 (batch, base_channels)
            x = self.pooling(x)  # (batch, base_channels)
        else:
            # 全局平均池化
            x = self.pooling(x)  # (batch, base_channels, 1)
            x = x.view(x.size(0), -1)  # (batch, base_channels)
        
        return x
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
        
        Returns:
            sbp: 收缩压预测值，形状为 (batch, 1)
            dbp: 舒张压预测值，形状为 (batch, 1)
        """
        # 使用encode方法提取特征（已经包含池化）
        x = self.encode(x)  # (batch, base_channels)
        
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
        注意：池化和通道注意力现在在encoder中，属于encoder的一部分，不应该被训练
        
        Returns:
            参数迭代器，包含所有encoder之后需要训练的参数（仅包括dropout和FC层）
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
            'base_channels': self.base_channels,
            'num_residual_blocks': self.num_residual_blocks,
            'kernel_size': self.kernel_size,
            'dropout': self.dropout,
            'fc_hidden_size': self.fc_hidden_size,
            'use_dsconv': self.use_dsconv,
            'use_channel_attention': self.use_channel_attention,
            'attention_reduction': self.attention_reduction,
            'use_initial_channel_selection': self.use_initial_channel_selection,
            'initial_channel_selection_method': self.initial_channel_selection_method,
            'initial_channel_selection_reduction': self.initial_channel_selection_reduction,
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
    base_channels: int = 64,
    num_residual_blocks: int = 3,
    kernel_size: int = 3,
    dropout: float = 0.0,
    fc_hidden_size: int = 128,
    use_dsconv: bool = True,
    use_channel_attention: bool = False,
    attention_reduction: int = 16,
    use_initial_channel_selection: bool = False,
    initial_channel_selection_method: str = "1x1_conv",
    initial_channel_selection_reduction: int = 16,
    device: Optional[str] = None
) -> AEBPBloodPressure:
    """
    创建模型的便捷函数
    
    Args:
        input_channels: 输入通道数
        base_channels: 基础通道数
        num_residual_blocks: Residual Block的数量
        kernel_size: 卷积核大小
        dropout: Dropout概率
        fc_hidden_size: 全连接层隐藏层大小
        use_dsconv: 是否使用深度可分离卷积
        use_channel_attention: 是否使用通道注意力机制替代全局平均池化
        attention_reduction: 通道注意力的降维比例（仅在use_channel_attention=True时有效）
        use_initial_channel_selection: 是否在最开始使用通道选择
        initial_channel_selection_method: 通道选择方法，"1x1_conv" 或 "channel_attention"
        initial_channel_selection_reduction: 通道注意力的降维比例（仅在method="channel_attention"时有效）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    model = AEBPBloodPressure(
        input_channels=input_channels,
        base_channels=base_channels,
        num_residual_blocks=num_residual_blocks,
        kernel_size=kernel_size,
        dropout=dropout,
        fc_hidden_size=fc_hidden_size,
        use_dsconv=use_dsconv,
        use_channel_attention=use_channel_attention,
        attention_reduction=attention_reduction,
        use_initial_channel_selection=use_initial_channel_selection,
        initial_channel_selection_method=initial_channel_selection_method,
        initial_channel_selection_reduction=initial_channel_selection_reduction
    )
    
    # 将模型移动到指定设备
    device_obj = get_device(device)
    model = model.to(device_obj)
    
    return model


def load_config(config: dict, device: Optional[str] = None) -> AEBPBloodPressure:
    """
    从配置字典加载模型
    
    Args:
        config: 配置字典，应包含以下键：
            - input_channels: 输入通道数
            - base_channels: 基础通道数（可选，默认为64）
            - num_residual_blocks: Residual Block的数量（可选，默认为3）
            - kernel_size: 卷积核大小（可选，默认为3）
            - dropout: Dropout概率
            - fc_hidden_size: 全连接层隐藏层大小
            - use_dsconv: 是否使用深度可分离卷积（可选，默认为True）
            - use_channel_attention: 是否使用通道注意力机制（可选，默认为False）
            - attention_reduction: 通道注意力的降维比例（可选，默认为16）
            - use_initial_channel_selection: 是否在最开始使用通道选择（可选，默认为False）
            - initial_channel_selection_method: 通道选择方法（可选，默认为"1x1_conv"），"1x1_conv" 或 "channel_attention"
            - initial_channel_selection_reduction: 通道注意力的降维比例（可选，默认为16，仅在method="channel_attention"时有效）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    return create_model(
        input_channels=config['input_channels'],
        base_channels=config.get('base_channels', 64),
        num_residual_blocks=config.get('num_residual_blocks', 3),
        kernel_size=config.get('kernel_size', 3),
        dropout=config['dropout'],
        fc_hidden_size=config['fc_hidden_size'],
        use_dsconv=config.get('use_dsconv', True),
        use_channel_attention=config.get('use_channel_attention', False),
        attention_reduction=config.get('attention_reduction', 16),
        use_initial_channel_selection=config.get('use_initial_channel_selection', False),
        initial_channel_selection_method=config.get('initial_channel_selection_method', '1x1_conv'),
        initial_channel_selection_reduction=config.get('initial_channel_selection_reduction', 16),
        device=device
    )


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试AEBP血压预测模型")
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
        base_channels=64,
        num_residual_blocks=3,
        kernel_size=3,
        dropout=0.0,
        fc_hidden_size=128,
        use_dsconv=True,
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
    print(f"\n模型配置:")
    print(f"  - 输入通道数: {model_info['input_channels']}")
    print(f"  - 基础通道数: {model_info['base_channels']}")
    print(f"  - Residual Block数量: {model_info['num_residual_blocks']}")
    print(f"  - 卷积核大小: {model_info['kernel_size']}")
    print(f"  - 使用深度可分离卷积: {model_info['use_dsconv']}")
    print(f"  - Dropout: {model_info['dropout']}")
    print(f"  - 特征维度: {model_info['base_channels']}")

