"""
1D ResNet模型，用于从PPG时序信号预测血压（SBP和DBP）
输入: (batch, channel, points_len) 的PPG时序信号
输出: SBP和DBP两个血压预测值
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import time


class DifferentialFusionChannelSelection(nn.Module):
    """
    双流差分压缩通道选择模块
    
    将原始信号和差分信号分别提取特征后融合，高效保留变化率信息
    """
    
    def __init__(
        self,
        input_channels: int,
        output_channels: int
    ):
        """
        初始化双流差分压缩模块
        
        Args:
            input_channels: 输入通道数
            output_channels: 输出通道数（必须是偶数）
        """
        super(DifferentialFusionChannelSelection, self).__init__()
        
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, input_channels, length)
        
        Returns:
            输出张量，形状为 (batch, output_channels, length)
        """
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


class BasicBlock1D(nn.Module):
    """
    1D ResNet基础块
    
    架构：
    - 两个1D卷积层
    - 残差连接
    - 可选的降采样
    """
    
    expansion = 1
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        """
        初始化基础块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长
            downsample: 降采样层（用于残差连接）
        """
        super(BasicBlock1D, self).__init__()
        
        # 计算padding以保持空间维度
        padding = kernel_size // 2
        
        # 第一个卷积层
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 第二个卷积层
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # 降采样层（用于残差连接）
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, in_channels, length)
        
        Returns:
            输出张量，形状为 (batch, out_channels, length)
        """
        identity = x
        
        # 第一个卷积块
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # 第二个卷积块
        out = self.conv2(out)
        out = self.bn2(out)
        
        # 残差连接
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class Bottleneck1D(nn.Module):
    """
    1D ResNet瓶颈块（用于更深的网络）
    
    架构：
    - 1x1卷积（降维）
    - 3x3卷积（特征提取）
    - 1x1卷积（升维）
    - 残差连接
    """
    
    expansion = 4
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        """
        初始化瓶颈块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数（实际输出为out_channels * expansion）
            kernel_size: 卷积核大小
            stride: 步长
            downsample: 降采样层（用于残差连接）
        """
        super(Bottleneck1D, self).__init__()
        
        # 计算padding以保持空间维度
        padding = kernel_size // 2
        
        # 1x1卷积（降维）
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        # 3x3卷积（特征提取）
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # 1x1卷积（升维）
        self.conv3 = nn.Conv1d(
            out_channels,
            out_channels * self.expansion,
            kernel_size=1,
            bias=False
        )
        self.bn3 = nn.BatchNorm1d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, in_channels, length)
        
        Returns:
            输出张量，形状为 (batch, out_channels * expansion, length)
        """
        identity = x
        
        # 第一个卷积块（降维）
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # 第二个卷积块（特征提取）
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        # 第三个卷积块（升维）
        out = self.conv3(out)
        out = self.bn3(out)
        
        # 残差连接
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class ResNet1DBloodPressure(nn.Module):
    """
    1D ResNet模型，用于血压预测
    
    架构：
    - 初始卷积层
    - 多个ResNet块层
    - 全局平均池化
    - 两个全连接层分别输出SBP和DBP
    """
    
    def __init__(
        self,
        input_channels: int = 10,
        block: type = BasicBlock1D,
        layers: list = [2, 2, 2, 2],
        base_channels: int = 64,
        dropout: float = 0.5,
        fc_hidden_size: int = 128,
        initial_stride: int = 1,
        use_maxpool: bool = True,
        use_differential_fusion: bool = False,
        differential_fusion_channels: int = 256
    ):
        """
        初始化模型
        
        Args:
            input_channels: 输入通道数（PPG信号的特征维度）
            block: ResNet块类型（BasicBlock1D 或 Bottleneck1D）
            layers: 每个阶段的块数量列表，例如 [2, 2, 2, 2] 表示4个阶段，每个阶段2个块
            base_channels: 基础通道数（第一层的通道数）
            dropout: Dropout概率
            fc_hidden_size: 全连接层隐藏层大小
            initial_stride: 初始卷积层的stride，1或2（1可以保留更多空间信息，适合长序列）
            use_maxpool: 是否使用maxpool（False可以保留更多空间信息）
            use_differential_fusion: 是否使用双流差分压缩（True）或直接输入（False）
            differential_fusion_channels: 双流差分压缩的输出通道数（默认256）
        """
        super(ResNet1DBloodPressure, self).__init__()
        
        self.input_channels = input_channels
        self.block = block
        self.layers = layers
        self.base_channels = base_channels
        self.dropout = dropout
        self.fc_hidden_size = fc_hidden_size
        self.initial_stride = initial_stride
        self.use_maxpool = use_maxpool
        self.use_differential_fusion = use_differential_fusion
        self.differential_fusion_channels = differential_fusion_channels
        
        # 双流差分压缩通道选择（如果启用）
        if use_differential_fusion:
            self.differential_fusion = DifferentialFusionChannelSelection(
                input_channels=input_channels,
                output_channels=differential_fusion_channels
            )
            # 初始卷积层的输入通道数改为differential_fusion_channels
            conv1_input_channels = differential_fusion_channels
        else:
            self.differential_fusion = nn.Identity()
            conv1_input_channels = input_channels
        
        # 初始卷积层
        # 对于800长度的信号，使用stride=1可以保留更多信息
        self.conv1 = nn.Conv1d(
            conv1_input_channels,
            base_channels,
            kernel_size=7,
            stride=initial_stride,
            padding=3,
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # MaxPool是可选的，对于长序列可以跳过以保留更多信息
        if use_maxpool:
            self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        else:
            self.maxpool = None
        
        # ResNet层
        self.layer1 = self._make_layer(block, base_channels, layers[0], in_channels=base_channels)
        self.layer2 = self._make_layer(block, base_channels * 2, layers[1], stride=2, 
                                      in_channels=base_channels * block.expansion)
        self.layer3 = self._make_layer(block, base_channels * 4, layers[2], stride=2,
                                      in_channels=base_channels * 2 * block.expansion)
        self.layer4 = self._make_layer(block, base_channels * 8, layers[3], stride=2,
                                      in_channels=base_channels * 4 * block.expansion)
        
        # 如果layers有5个元素，添加layer5
        if len(layers) >= 5 and layers[4] > 0:
            self.layer5 = self._make_layer(block, base_channels * 16, layers[4], stride=2,
                                          in_channels=base_channels * 8 * block.expansion)
            self.feature_dim = base_channels * 16 * block.expansion
        else:
            self.layer5 = None
            self.feature_dim = base_channels * 8 * block.expansion
        
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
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
        
        # 权重初始化
        self._initialize_weights()
    
    def _make_layer(
        self,
        block: type,
        out_channels: int,
        blocks: int,
        stride: int = 1,
        in_channels: Optional[int] = None
    ) -> nn.Sequential:
        """
        创建ResNet层
        
        Args:
            block: ResNet块类型
            out_channels: 输出通道数
            blocks: 块数量
            stride: 第一个块的步长
            in_channels: 输入通道数（如果为None，则自动计算）
        
        Returns:
            ResNet层
        """
        # 确定输入通道数
        if in_channels is None:
            # 根据当前已创建的层来确定输入通道数
            if not hasattr(self, 'layer1'):
                # 第一层：输入是base_channels（来自conv1的输出）
                in_channels = self.base_channels
            elif not hasattr(self, 'layer2'):
                # 第二层：输入是layer1的输出
                in_channels = self.base_channels * block.expansion
            elif not hasattr(self, 'layer3'):
                # 第三层：输入是layer2的输出
                in_channels = self.base_channels * 2 * block.expansion
            else:
                # 第四层：输入是layer3的输出
                in_channels = self.base_channels * 4 * block.expansion
        
        downsample = None
        
        # 如果需要降采样或通道数不匹配，创建降采样层
        if stride != 1 or in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm1d(out_channels * block.expansion)
            )
        
        layers = []
        
        # 第一个块（可能需要降采样）
        layers.append(block(in_channels, out_channels, stride=stride, downsample=downsample))
        
        # 后续块（不需要降采样）
        for _ in range(1, blocks):
            layers.append(block(out_channels * block.expansion, out_channels))
        
        return nn.Sequential(*layers)
    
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
                nn.init.constant_(m.bias, 0)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码器：提取全连接层之前的特征（包含全局平均池化）
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
        
        Returns:
            features: 特征张量，形状为 (batch, feature_dim) - 已进行全局平均池化
        """
        # 双流差分压缩（如果启用）
        x = self.differential_fusion(x)  # (batch, differential_fusion_channels, points_len) 或 (batch, input_channels, points_len)
        
        # 初始卷积层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        # MaxPool（可选）
        if self.maxpool is not None:
            x = self.maxpool(x)
        
        # ResNet层
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # 如果定义了layer5，使用它
        if self.layer5 is not None:
            x = self.layer5(x)
        
        # 全局平均池化
        x = self.avgpool(x)  # (batch, feature_dim, 1)
        x = x.view(x.size(0), -1)  # (batch, feature_dim)
        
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
        # 使用encode方法提取特征（已经包含全局平均池化）
        x = self.encode(x)  # (batch, feature_dim)
        
        # Dropout
        x = self.dropout_layer(x)
        
        # 通过两个全连接层分别预测SBP和DBP
        # FC层直接输出归一化的值（例如1.2表示120mmHg），计算误差时需要乘以100恢复真实值
        sbp = self.fc_sbp(x)  # (batch, 1) 输出归一化值，如1.2表示120mmHg
        dbp = self.fc_dbp(x)  # (batch, 1) 输出归一化值，如0.8表示80mmHg
        
        return sbp, dbp
    
    def calculate_receptive_field(self, input_length: int = 800) -> dict:
        """
        计算模型的感受野和特征图尺寸变化
        
        Args:
            input_length: 输入信号长度
        
        Returns:
            包含各层特征图长度和感受野信息的字典
        """
        current_length = input_length
        receptive_field = 7  # conv1的kernel_size
        stride_product = 1
        
        info = {
            'input_length': input_length,
            'layers': []
        }
        
        # conv1
        kernel_size = 7
        stride = self.initial_stride
        padding = 3
        current_length = (current_length + 2 * padding - kernel_size) // stride + 1
        stride_product *= stride
        info['layers'].append({
            'name': 'conv1',
            'length': current_length,
            'receptive_field': receptive_field,
            'stride_product': stride_product
        })
        
        # maxpool (if used)
        if self.use_maxpool:
            kernel_size = 3
            stride = 2
            padding = 1
            current_length = (current_length + 2 * padding - kernel_size) // stride + 1
            receptive_field += (kernel_size - 1) * stride_product
            stride_product *= stride
            info['layers'].append({
                'name': 'maxpool',
                'length': current_length,
                'receptive_field': receptive_field,
                'stride_product': stride_product
            })
        
        # ResNet layers
        layer_names = ['layer1', 'layer2', 'layer3', 'layer4']
        if self.layer5 is not None:
            layer_names.append('layer5')
        
        for i, layer_name in enumerate(layer_names):
            layer_stride = 2 if i > 0 else 1  # layer1的stride是1，其他是2
            num_blocks = self.layers[i]
            kernel_size = 3  # BasicBlock中的卷积核大小
            
            # 每个block有2个卷积层（BasicBlock）或3个（Bottleneck）
            num_convs_per_block = 2 if self.block == BasicBlock1D else 3
            
            # 计算该层的感受野增长
            for block_idx in range(num_blocks):
                for conv_idx in range(num_convs_per_block):
                    receptive_field += (kernel_size - 1) * stride_product
            
            # 如果stride=2，更新长度和stride_product
            if layer_stride == 2:
                current_length = current_length // 2
                stride_product *= 2
            
            info['layers'].append({
                'name': layer_name,
                'length': current_length,
                'receptive_field': receptive_field,
                'stride_product': stride_product,
                'num_blocks': num_blocks
            })
        
        info['final_length'] = current_length
        info['final_receptive_field'] = receptive_field
        info['coverage_ratio'] = receptive_field / input_length
        
        return info
    
    def get_post_encode_parameters(self):
        """
        获取encoder之后需要训练的参数（包括dropout、FC层等）
        注意：全局平均池化现在在encoder中，但池化层没有可训练参数
        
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
        
        # 计算感受野信息（假设输入长度为800）
        rf_info = self.calculate_receptive_field(800)
        
        return {
            'input_channels': self.input_channels,
            'block_type': self.block.__name__,
            'layers': self.layers,
            'base_channels': self.base_channels,
            'dropout': self.dropout,
            'fc_hidden_size': self.fc_hidden_size,
            'feature_dim': self.feature_dim,
            'initial_stride': self.initial_stride,
            'use_maxpool': self.use_maxpool,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'receptive_field_info': rf_info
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
    block_type: str = 'basic',
    layers: list = [2, 2, 2, 2],
    base_channels: int = 64,
    dropout: float = 0.5,
    fc_hidden_size: int = 128,
    initial_stride: int = 1,
    use_maxpool: bool = False,
    use_differential_fusion: bool = False,
    differential_fusion_channels: int = 256,
    device: Optional[str] = None
) -> ResNet1DBloodPressure:
    """
    创建模型的便捷函数
    
    Args:
        input_channels: 输入通道数
        block_type: 块类型，'basic' 或 'bottleneck'
        layers: 每个阶段的块数量列表，例如 [2, 2, 2, 2] 或 [2, 2, 2, 2, 2]（5层）
        base_channels: 基础通道数
        dropout: Dropout概率
        fc_hidden_size: 全连接层隐藏层大小
        initial_stride: 初始卷积层的stride，1或2（1适合长序列，保留更多信息）
        use_maxpool: 是否使用maxpool（False适合长序列）
        use_differential_fusion: 是否使用双流差分压缩（True）或直接输入（False）
        differential_fusion_channels: 双流差分压缩的输出通道数（默认256）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    # 选择块类型
    if block_type.lower() == 'basic':
        block = BasicBlock1D
    elif block_type.lower() == 'bottleneck':
        block = Bottleneck1D
    else:
        raise ValueError(f"未知的块类型: {block_type}. 支持的类型: 'basic', 'bottleneck'")
    
    model = ResNet1DBloodPressure(
        input_channels=input_channels,
        block=block,
        layers=layers,
        base_channels=base_channels,
        dropout=dropout,
        fc_hidden_size=fc_hidden_size,
        initial_stride=initial_stride,
        use_maxpool=use_maxpool,
        use_differential_fusion=use_differential_fusion,
        differential_fusion_channels=differential_fusion_channels
    )
    
    # 将模型移动到指定设备
    device_obj = get_device(device)
    model = model.to(device_obj)
    
    return model


def load_config(config: dict, device: Optional[str] = None) -> ResNet1DBloodPressure:
    """
    从配置字典加载模型
    
    Args:
        config: 配置字典，应包含以下键：
            - input_channels: 输入通道数
            - block_type: 块类型（可选，默认为'basic'）
            - layers: 每个阶段的块数量列表（可选，默认为[2, 2, 2, 2]）
            - base_channels: 基础通道数（可选，默认为64）
            - dropout: Dropout概率
            - fc_hidden_size: 全连接层隐藏层大小
            - initial_stride: 初始卷积层的stride（可选，默认为1，适合800长度信号）
            - use_maxpool: 是否使用maxpool（可选，默认为False，适合长序列）
            - use_differential_fusion: 是否使用双流差分压缩（可选，默认为False）
            - differential_fusion_channels: 双流差分压缩的输出通道数（可选，默认为256）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    return create_model(
        input_channels=config['input_channels'],
        block_type=config.get('block_type', 'basic'),
        layers=config.get('layers', [2, 2, 2, 2]),
        base_channels=config.get('base_channels', 64),
        dropout=config['dropout'],
        fc_hidden_size=config['fc_hidden_size'],
        initial_stride=config.get('initial_stride', 1),
        use_maxpool=config.get('use_maxpool', False),
        use_differential_fusion=config.get('use_differential_fusion', False),
        differential_fusion_channels=config.get('differential_fusion_channels', 256),
        device=device
    )


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试1D ResNet血压预测模型")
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
    # 对于800长度的信号，使用initial_stride=1和use_maxpool=False可以保留更多信息
    model = create_model(
        input_channels=channels,
        block_type='basic',
        layers=[2, 2, 2, 2],
        base_channels=64,
        dropout=0.5,
        fc_hidden_size=128,
        initial_stride=1,
        use_maxpool=False,
        device=device
    )
    
    # 计算并打印感受野信息
    print("\n" + "=" * 60)
    print("感受野分析（输入长度=800）")
    print("=" * 60)
    rf_info = model.calculate_receptive_field(800)
    print(f"最终特征图长度: {rf_info['final_length']}")
    print(f"最终感受野大小: {rf_info['final_receptive_field']}")
    print(f"感受野覆盖率: {rf_info['coverage_ratio']*100:.2f}%")
    print("\n各层详细信息:")
    for layer_info in rf_info['layers']:
        print(f"  {layer_info['name']:12s}: 长度={layer_info['length']:4d}, "
              f"感受野={layer_info['receptive_field']:4d}, "
              f"stride累积={layer_info['stride_product']}")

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
    print(f"  - 块类型: {model_info['block_type']}")
    print(f"  - 层配置: {model_info['layers']}")
    print(f"  - 初始stride: {model_info['initial_stride']}")
    print(f"  - 使用maxpool: {model_info['use_maxpool']}")
    print(f"  - 特征维度: {model_info['feature_dim']}")

