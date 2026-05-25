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
import math
import sys
from pathlib import Path
from .utils.fft_conv import FFTConv1d, DepthwiseSeparableFFTConv1d

# 添加项目根目录到sys.path，以便导入FDS模块
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from utils.fds import FDSWrapper
except ImportError:
    # 如果导入失败，FDSWrapper将在需要时设为None
    FDSWrapper = None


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
    
    支持三种方法：
    1. 1x1卷积：直接通过1x1卷积将input_channels映射到base_channels
    2. 通道注意力：先应用通道注意力机制，然后通过1x1卷积映射到base_channels
    3. 双流差分压缩：原始信号和差分信号分别提取特征后融合，高效保留变化率信息
    """
    
    def __init__(
        self,
        input_channels: int,
        base_channels: int,
        method: str = "1x1_conv",
        reduction: int = 16,
        use_fft: bool = False
    ):
        """
        初始化通道选择模块
        
        Args:
            input_channels: 输入通道数
            base_channels: 输出通道数（base_channels）
            method: 选择方法，"1x1_conv"、"channel_attention" 或 "differential_fusion"
            reduction: 通道注意力的降维比例（仅在method="channel_attention"时有效）
            use_fft: 是否使用FFT卷积（对于1x1卷积，FFT没有优势，但可以统一接口）
        """
        super(InitialChannelSelection, self).__init__()
        
        self.method = method
        
        if method == "1x1_conv":
            # 方法1：直接使用1x1卷积
            # 对于1x1卷积，FFT没有优势，所以总是使用标准卷积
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
            # 1x1卷积映射到base_channels（对于1x1卷积，总是使用标准卷积）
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
        elif method == "differential_fusion":
            # 方法3：双流差分压缩（Dual-Stream Differential Compression）
            # 不直接拼接成2*input_channels通道，而是分两路特征提取后融合
            # 优势：既保留了差分提供的高频变化率信息，又没有增加后续主干网络的负担
            
            # 确保base_channels是偶数，以便平均分配
            assert base_channels % 2 == 0, f"base_channels ({base_channels}) 必须是偶数，以便分配给原始信号和差分信号各一半"
            
            half_channels = base_channels // 2
            
            # 原始信号分支：input_channels -> base_channels/2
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
            
            # 差分信号分支：input_channels -> base_channels/2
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
            输出张量，形状为 (batch, base_channels, length)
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
            # 通过1x1卷积映射到base_channels
            x = self.conv(x)  # (batch, base_channels, length)
            return x
        else:  # differential_fusion
            # 1. 计算一阶差分
            # torch.diff 计算相邻元素的差值，输出长度会减1
            # 使用 prepend 参数在开头添加第一个元素，保持长度一致
            diff = torch.diff(x, dim=-1, prepend=x[..., 0:1])  # (batch, input_channels, length)
            
            # 2. 分别提取原始信号和差分信号的特征
            x_raw_feat = self.raw_conv(x)      # (batch, base_channels/2, length)
            x_diff_feat = self.diff_conv(diff)  # (batch, base_channels/2, length)
            
            # 3. 拼接融合
            x_fused = torch.cat([x_raw_feat, x_diff_feat], dim=1)  # (batch, base_channels, length)
            
            return x_fused


def _get_from_args(args: dict, key: str, default):
    """
    从参数字典中获取值，如果不存在则返回默认值
    
    Args:
        args: 参数字典
        key: 键名
        default: 默认值
    
    Returns:
        参数值或默认值
    """
    return args.get(key, default)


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
        use_dsconv: bool = True,
        args: Optional[dict] = None,
        **kwargs
    ):
        """
        初始化残差块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长（只在第一个DSConv中使用）
            use_dsconv: 是否使用深度可分离卷积（True）或标准卷积（False）
            args: 参数字典，包含以下可选键：
                - use_fft: 是否使用FFT卷积（True）或标准卷积（False），默认False
                - signal_length: 输入信号长度（用于计算fft_bins），默认800
                - use_linear_conv: 是否使用线性卷积（避免循环卷积边界效应），默认True
                - use_anti_aliasing: 是否使用抗混叠（避免下采样混叠），默认True
                - anti_aliasing_decay_factor: 抗混叠衰减因子，默认10.0
                - anti_aliasing_method: 抗混叠方法，"default"（固定衰减）或 "fft_attention"（频域注意力），默认"default"
                - zero_high_freq_after_attention: 是否在fft_attention之后衰减高频（默认False）
                - high_freq_scale_factor: 高频衰减因子（默认0.01，超过奈奎斯特频率的高频部分会乘以这个因子）
            **kwargs: 额外的关键字参数（会被合并到args中）
        """
        super(ResidualBlock1D, self).__init__()
        
        # 合并args和kwargs
        if args is None:
            args = {}
        args = {**args, **kwargs}
        
        # 从字典中提取参数
        use_fft = _get_from_args(args, 'use_fft', False)
        signal_length = _get_from_args(args, 'signal_length', 800)
        use_linear_conv = _get_from_args(args, 'use_linear_conv', True)
        use_anti_aliasing = _get_from_args(args, 'use_anti_aliasing', True)
        anti_aliasing_decay_factor = _get_from_args(args, 'anti_aliasing_decay_factor', 10.0)
        anti_aliasing_method = _get_from_args(args, 'anti_aliasing_method', 'default')
        zero_high_freq_after_attention = _get_from_args(args, 'zero_high_freq_after_attention', False)
        high_freq_scale_factor = _get_from_args(args, 'high_freq_scale_factor', 0.01)
        
        self.use_dsconv = use_dsconv
        self.use_fft = use_fft
        
        # 计算第一次卷积后的信号长度（考虑stride下采样）
        padding = kernel_size // 2
        output_length_after_conv1 = (signal_length + 2 * padding - kernel_size) // stride + 1
        
        # 主路径：两次DSConv（或标准卷积）
        if use_dsconv:
            if use_fft:
                # 使用FFT版本的深度可分离卷积
                # 构建参数字典
                fft_args = {
                    'signal_length': signal_length,
                    'use_linear_conv': use_linear_conv,
                    'use_anti_aliasing': use_anti_aliasing,
                    'anti_aliasing_decay_factor': anti_aliasing_decay_factor,
                    'anti_aliasing_method': anti_aliasing_method,
                    'zero_high_freq_after_attention': zero_high_freq_after_attention,
                    'high_freq_scale_factor': high_freq_scale_factor
                }
                # 第一次DSConv（可能包含stride下采样，包含ReLU）
                self.conv1 = DepthwiseSeparableFFTConv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    apply_relu=True,
                    args=fft_args
                )
                # 第二次DSConv（stride=1，保持空间维度，不包含最后的ReLU，因为残差连接后会加ReLU）
                fft_args_conv2 = fft_args.copy()
                fft_args_conv2['signal_length'] = output_length_after_conv1
                self.conv2 = DepthwiseSeparableFFTConv1d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    apply_relu=False,
                    args=fft_args_conv2
                )
            else:
                # 使用标准深度可分离卷积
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
            if use_fft:
                # 使用FFT卷积
                padding = kernel_size // 2
                # 构建参数字典
                fft_args = {
                    'signal_length': signal_length,
                    'use_linear_conv': use_linear_conv,
                    'use_anti_aliasing': use_anti_aliasing,
                    'anti_aliasing_decay_factor': anti_aliasing_decay_factor,
                    'anti_aliasing_method': anti_aliasing_method,
                    'zero_high_freq_after_attention': zero_high_freq_after_attention,
                    'high_freq_scale_factor': high_freq_scale_factor
                }
                # 第一次FFT卷积（可能包含stride下采样）
                self.conv1 = nn.Sequential(
                    FFTConv1d(
                        in_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                        bias=False,
                        args=fft_args
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True)
                )
                # 第二次FFT卷积（stride=1，保持空间维度）
                fft_args_conv2 = fft_args.copy()
                fft_args_conv2['signal_length'] = output_length_after_conv1
                self.conv2 = nn.Sequential(
                    FFTConv1d(
                        out_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=padding,
                        bias=False,
                        args=fft_args_conv2
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True)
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


def unwrap_phase(phase: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    相位unwrap函数，消除相位跳变
    
    参考numpy.unwrap的实现逻辑：
    1. 计算相邻元素的差值
    2. 当差值超过π时，添加或减去2π来消除跳变
    3. 累积修正值并应用到原始相位上
    
    Args:
        phase: 相位张量，形状为 (..., length)
        dim: 要unwrap的维度（默认-1，即最后一个维度）
    
    Returns:
        unwrapped_phase: unwrap后的相位张量
    """
    # 计算相邻元素的差值
    diff = torch.diff(phase, dim=dim)
    
    # 计算需要添加的2π倍数来消除跳变
    # 当差值超过π时，减去2π；当差值小于-π时，加上2π
    diff_corrected = diff - 2 * math.pi * torch.round(diff / (2 * math.pi))
    
    # 累积修正值
    cumsum_corrected = torch.cumsum(diff_corrected, dim=dim)
    
    # 在开头添加0，保持形状一致
    shape = list(phase.shape)
    shape[dim] = 1
    cumsum_corrected = torch.cat([
        torch.zeros(shape, dtype=phase.dtype, device=phase.device),
        cumsum_corrected
    ], dim=dim)
    
    # 应用修正：原始相位 + 累积修正值
    unwrapped = phase + cumsum_corrected
    
    return unwrapped


class PhasePTTEncoder(nn.Module):
    """
    相位差图（Phase Transit Time）编码器
    
    处理流程：
    1. 对输入时序信号进行FFT获得频谱
    2. 提取相位（angle）并可选进行unwrap
    3. 在通道维度上计算相位差，得到相位差图 (479, 401)
    4. 根据freq_range截取频率范围，得到 (479, freq_bins) 的相位差图
    5. 在479通道维度上，每10个通道取平均，变成 (48, freq_bins)
    6. 使用1D卷积网络提取特征，最终输出128维特征
    """
    
    def __init__(
        self, 
        in_channels=480, 
        signal_length=800, 
        out_dim=128, 
        use_unwrap=False,
        sample_rate=100.0,
        freq_range=(0.0, 10.0),
        channel_downsample_factor=10
    ):
        """
        初始化相位差图编码器
        
        Args:
            in_channels: 输入通道数
            signal_length: 输入信号长度
            out_dim: 输出特征维度
            use_unwrap: 是否使用相位unwrap（如果相位差在 -pi 到 pi 之间波动剧烈则建议加上）
            sample_rate: 信号采样率（Hz，默认100Hz）
            freq_range: 关注的频率范围（Hz，默认(0, 10)），只保留该范围内的频率bin
            channel_downsample_factor: 通道降采样因子，每N个通道取平均（默认10）
        """
        super().__init__()
        self.signal_length = signal_length
        self.use_unwrap = use_unwrap
        self.sample_rate = sample_rate
        self.freq_range = freq_range
        self.channel_downsample_factor = channel_downsample_factor
        
        # FFT后的频点数 (signal_length // 2 + 1)
        self.freq_bins_full = signal_length // 2 + 1
        
        # 计算频率分辨率
        freq_resolution = sample_rate / signal_length
        
        # 计算需要保留的频率bin范围
        # rfft只返回正频率，所以freq_range[0]应该>=0
        freq_low = max(0.0, freq_range[0])
        freq_high = min(sample_rate / 2, freq_range[1])  # 奈奎斯特频率
        
        # 计算对应的bin索引（向上取整以确保包含边界）
        self.freq_bin_start = int(freq_low / freq_resolution)
        self.freq_bin_end = int(freq_high / freq_resolution) + 1  # +1 因为切片是左闭右开
        
        # 实际保留的频率bin数量
        self.freq_bins = self.freq_bin_end - self.freq_bin_start
        
        # 确保不超过实际频率bin数量
        self.freq_bin_end = min(self.freq_bin_end, self.freq_bins_full)
        self.freq_bins = self.freq_bin_end - self.freq_bin_start
        
        # 计算通道降采样后的通道数
        # 相位差图有 (in_channels-1) 个通道，每channel_downsample_factor个通道取平均
        phase_diff_channels = in_channels - 1
        self.downsampled_channels = phase_diff_channels // channel_downsample_factor
        
        # 1D卷积网络：处理 (downsampled_channels, freq_bins) 的相位差图
        # 输入形状: (B, downsampled_channels, freq_bins)
        # 例如: (B, 48, 28) -> (B, 64, 14) -> (B, out_dim, 7) -> (B, out_dim)
        self.net = nn.Sequential(
            # 第一层: (B, downsampled_channels, freq_bins) -> (B, 64, freq_bins//2)
            nn.Conv1d(
                self.downsampled_channels, 
                64, 
                kernel_size=3, 
                stride=2, 
                padding=1
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            # 第二层: (B, 64, freq_bins//2) -> (B, out_dim, freq_bins//4)
            nn.Conv1d(
                64, 
                out_dim, 
                kernel_size=3, 
                stride=2, 
                padding=1
            ),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            
            # 全局平均池化: (B, out_dim, freq_bins//4) -> (B, out_dim)
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (B, in_channels, signal_length)
        
        Returns:
            ptt_feat: 相位差特征，形状为 (B, out_dim)
        """
        # 1. 频域转换
        spec = torch.fft.rfft(x, n=self.signal_length, dim=-1)
        phase = torch.angle(spec)  # (B, in_channels, freq_bins_full)
        
        # 2. Unwrap (可选，若相位差在 -pi 到 pi 之间波动剧烈则建议加上)
        if self.use_unwrap:
            # 对每个通道的相位进行unwrap
            phase_unwrapped = []
            for i in range(phase.shape[1]):
                phase_unwrapped.append(unwrap_phase(phase[:, i, :], dim=-1))
            phase = torch.stack(phase_unwrapped, dim=1)
        
        # 3. 通道间相位差 (B, in_channels-1, freq_bins_full)
        phase_diff = phase[:, 1:, :] - phase[:, :-1, :]
        # 修正周期性跳变，将相位差限制在 [-pi, pi] 范围内
        phase_diff = (phase_diff + math.pi) % (2 * math.pi) - math.pi
        
        # 4. 根据freq_range截取频率范围，得到 (B, in_channels-1, freq_bins)
        phase_diff = phase_diff[:, :, self.freq_bin_start:self.freq_bin_end]  # (B, 479, freq_bins)
        
        # 5. 在通道维度上降采样：每channel_downsample_factor个通道取平均
        # (B, 479, freq_bins) -> (B, 48, freq_bins)
        B, C, F = phase_diff.shape
        # 确保通道数可以被channel_downsample_factor整除
        C_downsampled = (C // self.channel_downsample_factor) * self.channel_downsample_factor
        phase_diff = phase_diff[:, :C_downsampled, :]  # 截取到可整除的长度
        
        # Reshape: (B, C_downsampled, F) -> (B, C_downsampled//factor, factor, F)
        phase_diff = phase_diff.view(
            B, 
            C_downsampled // self.channel_downsample_factor, 
            self.channel_downsample_factor, 
            F
        )
        # 在factor维度上取平均: (B, C_downsampled//factor, F)
        phase_diff = phase_diff.mean(dim=2)  # (B, 48, freq_bins)
        
        # 6. 使用1D卷积网络提取特征
        ptt_feat = self.net(phase_diff)  # (B, 128)
        
        return ptt_feat


class FiLMLayer(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) 融合层
    
    根据条件特征（PTT特征）生成gamma和beta参数，对主干特征进行线性调制
    """
    
    def __init__(self, feature_dim: int, conditioning_dim: int):
        """
        初始化FiLM层
        
        Args:
            feature_dim: 主干特征维度
            conditioning_dim: 条件特征维度（PTT特征维度）
        """
        super().__init__()
        # 根据 PTT 特征生成 gamma 和 beta
        self.gamma_fc = nn.Linear(conditioning_dim, feature_dim)
        self.beta_fc = nn.Linear(conditioning_dim, feature_dim)
    
    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 主干特征 (B, feature_dim)
            condition: PTT特征 (B, conditioning_dim)
        
        Returns:
            调制后的特征 (B, feature_dim)
        """
        gamma = self.gamma_fc(condition)
        beta = self.beta_fc(condition)
        
        # 执行线性调制
        return gamma * x + beta


class AEBPBloodPressure(nn.Module):
    """
    AEBP (Accurate and Efficient BP) 模型，用于血压预测
    
    架构（基于论文）：
    - 输入层：PPG时序信号
    - 初始卷积层：将输入通道数扩展到64
    - 3个Residual Block（使用Depthwise Separable Convolution）
    - 全局平均池化或通道注意力机制（可选）
    - 两个全连接层分别输出SBP和DBP
    
    可选功能：
    - PTT相位差图处理：通过FFT提取相位差特征，与主干特征通过FiLM融合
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
        args: Optional[dict] = None,
        **kwargs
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
            args: 参数字典，包含以下可选键：
                - use_channel_attention: 是否使用通道注意力机制替代全局平均池化，默认False
                - attention_reduction: 通道注意力的降维比例，默认16
                - use_initial_channel_selection: 是否在最开始使用通道选择，默认False
                - initial_channel_selection_method: 通道选择方法，"1x1_conv" 或 "channel_attention"，默认"1x1_conv"
                - initial_channel_selection_reduction: 通道注意力的降维比例，默认16
                - use_fft: 是否使用FFT卷积替换标准卷积，默认False
                - signal_length: 输入信号长度（用于计算fft_bins），默认800
                - use_linear_conv: 是否使用线性卷积，默认True
                - use_anti_aliasing: 是否使用抗混叠，默认True
                - anti_aliasing_decay_factor: 抗混叠衰减因子，默认10.0
                - anti_aliasing_method: 抗混叠方法，"default" 或 "fft_attention"，默认"default"
                - zero_high_freq_after_attention: 是否在fft_attention之后衰减高频，默认False
                - high_freq_scale_factor: 高频衰减因子，默认0.01
                - use_ptt: 是否使用PTT相位差图处理，默认False
                - ptt_out_dim: PTT特征输出维度，默认128
                - ptt_use_unwrap: 是否对相位进行unwrap，默认False
                - ptt_sample_rate: 信号采样率（Hz），默认100.0
                - ptt_freq_range: 关注的频率范围（Hz），默认(0.0, 10.0)
                - ptt_channel_downsample_factor: 通道降采样因子，默认10
                - use_channel_doubling: 是否在第二和第三层Residual Block中启用通道数翻倍，默认False
            **kwargs: 额外的关键字参数（会被合并到args中）
        """
        super(AEBPBloodPressure, self).__init__()
        
        # 合并args和kwargs
        if args is None:
            args = {}
        args = {**args, **kwargs}
        
        # 从字典中提取参数
        use_channel_attention = _get_from_args(args, 'use_channel_attention', False)
        attention_reduction = _get_from_args(args, 'attention_reduction', 16)
        use_initial_channel_selection = _get_from_args(args, 'use_initial_channel_selection', False)
        initial_channel_selection_method = _get_from_args(args, 'initial_channel_selection_method', '1x1_conv')
        initial_channel_selection_reduction = _get_from_args(args, 'initial_channel_selection_reduction', 16)
        use_fft = _get_from_args(args, 'use_fft', False)
        signal_length = _get_from_args(args, 'signal_length', 800)
        use_linear_conv = _get_from_args(args, 'use_linear_conv', True)
        use_anti_aliasing = _get_from_args(args, 'use_anti_aliasing', True)
        anti_aliasing_decay_factor = _get_from_args(args, 'anti_aliasing_decay_factor', 10.0)
        anti_aliasing_method = _get_from_args(args, 'anti_aliasing_method', 'default')
        zero_high_freq_after_attention = _get_from_args(args, 'zero_high_freq_after_attention', False)
        high_freq_scale_factor = _get_from_args(args, 'high_freq_scale_factor', 0.01)
        use_ptt = _get_from_args(args, 'use_ptt', False)
        ptt_out_dim = _get_from_args(args, 'ptt_out_dim', 128)
        ptt_use_unwrap = _get_from_args(args, 'ptt_use_unwrap', False)
        ptt_sample_rate = _get_from_args(args, 'ptt_sample_rate', 100.0)
        ptt_freq_range = _get_from_args(args, 'ptt_freq_range', (0.0, 10.0))
        ptt_channel_downsample_factor = _get_from_args(args, 'ptt_channel_downsample_factor', 10)
        use_channel_doubling = _get_from_args(args, 'use_channel_doubling', False)
        
        # FDS相关参数
        use_fds = _get_from_args(args, 'use_fds', False)
        fds_sbp_range = _get_from_args(args, 'fds_sbp_range', (80.0, 180.0))
        fds_dbp_range = _get_from_args(args, 'fds_dbp_range', (40.0, 120.0))
        fds_num_bins = _get_from_args(args, 'fds_num_bins', 100)
        fds_sigma = _get_from_args(args, 'fds_sigma', 2.0)
        fds_momentum = _get_from_args(args, 'fds_momentum', 0.9)
        fds_start_update_epoch = _get_from_args(args, 'fds_start_update_epoch', 0)
        fds_update_freq = _get_from_args(args, 'fds_update_freq', 1)
        fds_use_sbp = _get_from_args(args, 'fds_use_sbp', True)
        fds_use_dbp = _get_from_args(args, 'fds_use_dbp', True)
        
        # 验证：如果使用fft_attention，必须use_fft=True
        if anti_aliasing_method == "fft_attention" and not use_fft:
            raise ValueError("anti_aliasing_method='fft_attention' 需要 use_fft=True")
        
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
        self.use_fft = use_fft
        self.signal_length = signal_length
        self.use_linear_conv = use_linear_conv
        self.use_anti_aliasing = use_anti_aliasing
        self.anti_aliasing_decay_factor = anti_aliasing_decay_factor
        self.anti_aliasing_method = anti_aliasing_method
        self.zero_high_freq_after_attention = zero_high_freq_after_attention
        self.high_freq_scale_factor = high_freq_scale_factor
        self.use_ptt = use_ptt
        self.ptt_out_dim = ptt_out_dim
        self.ptt_use_unwrap = ptt_use_unwrap
        self.ptt_sample_rate = ptt_sample_rate
        self.ptt_freq_range = ptt_freq_range
        self.ptt_channel_downsample_factor = ptt_channel_downsample_factor
        self.use_channel_doubling = use_channel_doubling
        self.use_fds = use_fds
        
        # PTT相位差图编码器（可选）
        if use_ptt:
            self.ptt_encoder = PhasePTTEncoder(
                in_channels=input_channels,
                signal_length=signal_length,
                out_dim=ptt_out_dim,
                use_unwrap=ptt_use_unwrap,
                sample_rate=ptt_sample_rate,
                freq_range=ptt_freq_range,
                channel_downsample_factor=ptt_channel_downsample_factor
            )
            # FiLM融合层：将PTT特征融合到主干特征中
            # 注意：final_channels在residual_blocks创建后才会确定，所以先使用base_channels
            # 在forward中会根据实际final_channels动态调整
            self.film_layer = None  # 将在__init__末尾创建
        else:
            self.ptt_encoder = None
            self.film_layer = None
        
        # 可选的初始通道选择模块：将input_channels映射到base_channels
        if use_initial_channel_selection:
            self.initial_channel_selection = InitialChannelSelection(
                input_channels=input_channels,
                base_channels=base_channels,
                method=initial_channel_selection_method,
                reduction=initial_channel_selection_reduction,
                use_fft=use_fft
            )
            # 如果使用通道选择，initial_conv的输入通道数应该是base_channels
            initial_conv_input_channels = base_channels
        else:
            self.initial_channel_selection = nn.Identity()
            # 如果不使用通道选择，initial_conv的输入通道数是input_channels
            initial_conv_input_channels = input_channels
        
        # 初始卷积层：将输入通道数扩展到base_channels
        # 论文中：1×1000 → 64×1000（stride=1）
        if 0:
            # 构建FFT参数字典
            initial_fft_args = {
                'signal_length': signal_length,
                'use_linear_conv': use_linear_conv,
                'use_anti_aliasing': use_anti_aliasing,
                'anti_aliasing_decay_factor': anti_aliasing_decay_factor,
                'anti_aliasing_method': anti_aliasing_method,
                'zero_high_freq_after_attention': zero_high_freq_after_attention,
                'high_freq_scale_factor': high_freq_scale_factor
            }
            self.initial_conv = nn.Sequential(
                FFTConv1d(
                    initial_conv_input_channels,
                    base_channels,
                    kernel_size=7,
                    stride=1,
                    padding=3,
                    bias=False,
                    args=initial_fft_args
                ),
                nn.BatchNorm1d(base_channels),
                nn.ReLU(inplace=True)
            )
        else:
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
        current_signal_length = signal_length
        current_channels = base_channels
        
        for i in range(num_residual_blocks):
            # 第一个block使用stride=1，后续block可以使用stride=2进行下采样
            # 如果启用通道数翻倍，第二层和第三层的通道数会翻倍
            stride = 2 if i > 0 else 1  # 第一个block保持尺寸，后续block下采样
            
            # 计算当前block的输出通道数
            if use_channel_doubling:
                if i == 0:
                    # 第一层：保持base_channels
                    out_channels = base_channels
                elif i == 1:
                    # 第二层：通道数翻倍
                    out_channels = base_channels * 2
                else:
                    # 第三层及以后：继续翻倍
                    out_channels = current_channels * 2
            else:
                # 不启用通道数翻倍，所有层都保持base_channels
                out_channels = base_channels
            
            # 构建ResidualBlock1D的参数字典
            residual_block_args = {
                'use_fft': use_fft,
                'signal_length': current_signal_length,
                'use_linear_conv': use_linear_conv,
                'use_anti_aliasing': use_anti_aliasing,
                'anti_aliasing_decay_factor': anti_aliasing_decay_factor,
                'anti_aliasing_method': anti_aliasing_method,
                'zero_high_freq_after_attention': zero_high_freq_after_attention,
                'high_freq_scale_factor': high_freq_scale_factor
            }
            self.residual_blocks.append(
                ResidualBlock1D(
                    current_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    use_dsconv=use_dsconv,
                    args=residual_block_args
                )
            )
            
            # 更新当前通道数和信号长度
            current_channels = out_channels
            # 计算当前block输出后的信号长度（考虑stride下采样）
            padding = kernel_size // 2
            if stride > 1:
                current_signal_length = (current_signal_length + 2 * padding - kernel_size) // stride + 1
        
        # 保存最终通道数（用于后续的pooling和FC层）
        self.final_channels = current_channels
        
        # 如果使用PTT，现在创建FiLM层（因为final_channels已经确定）
        if use_ptt:
            self.film_layer = FiLMLayer(
                feature_dim=self.final_channels,
                conditioning_dim=ptt_out_dim
            )
        
        # 全局平均池化或通道注意力
        if use_channel_attention:
            self.pooling = ChannelAttention1D(
                channels=self.final_channels,
                reduction=attention_reduction
            )
        else:
            self.pooling = nn.AdaptiveAvgPool1d(1)
        
        # Dropout层
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # FDS层（Feature Distribution Smoothing）
        # 插入在dropout之后，fc之前
        if use_fds:
            if FDSWrapper is None:
                raise ImportError("无法导入FDSWrapper，请确保utils/fds.py存在")
            # 注意：device在模型创建时可能还未确定，所以先设为None，在模型移动到设备后再设置
            self.fds = FDSWrapper(
                feature_dim=self.final_channels,
                sbp_range=fds_sbp_range,
                dbp_range=fds_dbp_range,
                num_bins=fds_num_bins,
                sigma=fds_sigma,
                momentum=fds_momentum,
                start_update_epoch=fds_start_update_epoch,
                update_freq=fds_update_freq,
                use_sbp=fds_use_sbp,
                use_dbp=fds_use_dbp,
                device='cpu'  # 稍后会在模型移动到设备时更新
            )
        else:
            self.fds = None
        
        # 全连接层 - SBP预测
        self.fc_sbp = nn.Sequential(
            nn.Linear(self.final_channels, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(fc_hidden_size, 1)  # 输出单个SBP值
        )
        
        # 全连接层 - DBP预测
        self.fc_dbp = nn.Sequential(
            nn.Linear(self.final_channels, fc_hidden_size),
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
            features: 特征张量，形状为 (batch, final_channels) - 已进行池化
        """
        # 保存原始输入用于PTT编码器（如果需要）
        x_original = x if self.use_ptt else None
        
        # 可选的初始通道选择模块
        x = self.initial_channel_selection(x)  # (batch, base_channels, points_len) 或 (batch, input_channels, points_len)
        
        # 初始卷积层
        x = self.initial_conv(x)  # (batch, base_channels, points_len)
        
        # Residual Blocks
        for residual_block in self.residual_blocks:
            x = residual_block(x)
        
        # 全局平均池化或通道注意力
        if self.use_channel_attention:
            # 通道注意力模块内部已经进行了全局平均池化，直接返回 (batch, final_channels)
            x = self.pooling(x)  # (batch, final_channels)
        else:
            # 全局平均池化
            x = self.pooling(x)  # (batch, final_channels, 1)
            x = x.view(x.size(0), -1)  # (batch, final_channels)
        
        # PTT相位差图特征提取和FiLM融合（如果启用）
        if self.use_ptt and x_original is not None and self.film_layer is not None:
            # 提取PTT特征（使用原始输入）
            ptt_feat = self.ptt_encoder(x_original)  # (batch, ptt_out_dim)
            # 通过FiLM融合PTT特征到主干特征
            x = self.film_layer(x, ptt_feat)  # (batch, final_channels)
        
        return x
    
    def forward(
        self,
        x: torch.Tensor,
        sbp_labels: Optional[torch.Tensor] = None,
        dbp_labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, channel, points_len)
            sbp_labels: SBP标签（真实值，未归一化），形状为 (batch,)，可选，用于FDS
            dbp_labels: DBP标签（真实值，未归一化），形状为 (batch,)，可选，用于FDS
        
        Returns:
            sbp: 收缩压预测值，形状为 (batch, 1)
            dbp: 舒张压预测值，形状为 (batch, 1)
        """
        # 使用encode方法提取特征（已经包含池化）
        x = self.encode(x)  # (batch, final_channels)
        
        # Dropout
        x = self.dropout_layer(x)
        
        # FDS特征校准（如果启用）
        if self.use_fds and self.fds is not None:
            # 默认使用SBP进行校准（因为SBP的回归均值问题更严重）
            x = self.fds(x, sbp_labels=sbp_labels, dbp_labels=dbp_labels, use_sbp=True)
        
        # 通过两个全连接层分别预测SBP和DBP
        # FC层直接输出归一化的值（例如1.2表示120mmHg），计算误差时需要乘以100恢复真实值
        sbp = self.fc_sbp(x)  # (batch, 1) 输出归一化值，如1.2表示120mmHg
        dbp = self.fc_dbp(x)  # (batch, 1) 输出归一化值，如0.8表示80mmHg
        
        return sbp, dbp
    
    def update_fds_statistics(
        self,
        features: torch.Tensor,
        sbp_labels: Optional[torch.Tensor] = None,
        dbp_labels: Optional[torch.Tensor] = None
    ):
        """
        更新FDS统计量（在训练过程中调用）
        
        Args:
            features: 特征张量 (batch_size, feature_dim)，应该是encode()的输出
            sbp_labels: SBP标签（真实值，未归一化），形状为 (batch_size,)，可选
            dbp_labels: DBP标签（真实值，未归一化），形状为 (batch_size,)，可选
        """
        if self.use_fds and self.fds is not None:
            self.fds.update_statistics(features, sbp_labels, dbp_labels)
    
    def smooth_fds_statistics(self):
        """
        平滑FDS统计量（在每个epoch结束后调用）
        """
        if self.use_fds and self.fds is not None:
            self.fds.smooth_statistics()
    
    def set_fds_epoch(self, epoch: int):
        """
        设置FDS的当前epoch
        
        Args:
            epoch: 当前epoch数
        """
        if self.use_fds and self.fds is not None:
            self.fds.set_epoch(epoch)
    
    def should_update_fds(self) -> bool:
        """
        判断是否应该更新FDS统计量
        
        Returns:
            True如果应该更新，False否则
        """
        if self.use_fds and self.fds is not None:
            return self.fds.should_update()
        return False
    
    def get_post_encode_parameters(self):
        """
        获取encoder之后需要训练的参数（包括dropout、FC层等）
        注意：
        - 池化和通道注意力现在在encoder中，属于encoder的一部分，不应该被训练
        - FDS层不在encode()中，而是在forward()中（dropout之后、fc之前）
        - FDS使用buffer（running_mean, running_var等），不是parameter，所以不需要包含在这里
        - FDS的forward操作会正常执行，不会被冻结影响
        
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
        # 注意：FDS层使用buffer，不是parameter，所以不需要包含在这里
        # FDS的forward操作在forward()方法中，会正常执行，不会被冻结影响
        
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
            'use_fft': self.use_fft,
            'use_anti_aliasing': self.use_anti_aliasing,
            'anti_aliasing_decay_factor': self.anti_aliasing_decay_factor,
            'anti_aliasing_method': self.anti_aliasing_method,
            'use_ptt': self.use_ptt,
            'ptt_out_dim': self.ptt_out_dim if self.use_ptt else None,
            'ptt_use_unwrap': self.ptt_use_unwrap if self.use_ptt else None,
            'ptt_sample_rate': self.ptt_sample_rate if self.use_ptt else None,
            'ptt_freq_range': self.ptt_freq_range if self.use_ptt else None,
            'use_channel_doubling': self.use_channel_doubling,
            'use_fds': self.use_fds,
            'final_channels': self.final_channels,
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
    args: Optional[dict] = None,
    device: Optional[str] = None,
    **kwargs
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
        args: 参数字典，包含所有可选参数（详见AEBPBloodPressure.__init__的args参数说明）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
        **kwargs: 额外的关键字参数（会被合并到args中）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    # 合并args和kwargs
    if args is None:
        args = {}
    args = {**args, **kwargs}
    
    model = AEBPBloodPressure(
        input_channels=input_channels,
        base_channels=base_channels,
        num_residual_blocks=num_residual_blocks,
        kernel_size=kernel_size,
        dropout=dropout,
        fc_hidden_size=fc_hidden_size,
        use_dsconv=use_dsconv,
        args=args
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
            - use_fft: 是否使用FFT卷积替换标准卷积（可选，默认为False，参考FFTNET思路）
            - signal_length: 输入信号长度（可选，默认为800，用于计算fft_bins）
            - use_linear_conv: 是否使用线性卷积（可选，默认为True，避免循环卷积边界效应）
            - use_anti_aliasing: 是否使用抗混叠（可选，默认为True，避免下采样混叠）
            - anti_aliasing_decay_factor: 抗混叠衰减因子（可选，默认为10.0，越大衰减越快）
            - anti_aliasing_method: 抗混叠方法（可选，默认为"default"），"default"（固定衰减）或 "fft_attention"（频域注意力，仅在use_fft=True时有效）
            - use_ptt: 是否使用PTT相位差图处理（可选，默认为False）
            - ptt_out_dim: PTT特征输出维度（可选，默认为128，仅在use_ptt=True时有效）
            - ptt_use_unwrap: 是否对相位进行unwrap（可选，默认为False，仅在use_ptt=True时有效）
            - ptt_sample_rate: 信号采样率（可选，默认为100.0，仅在use_ptt=True时有效）
            - ptt_freq_range: 关注的频率范围（可选，默认为[0.0, 10.0]），只保留该范围内的频率bin（仅在use_ptt=True时有效）
            - ptt_channel_downsample_factor: 通道降采样因子（可选，默认为10），每N个通道取平均（仅在use_ptt=True时有效）
            - use_channel_doubling: 是否在第二和第三层Residual Block中启用通道数翻倍（可选，默认为False）
        device: 设备名称，可选值: 'cpu', 'cuda', None（自动检测）
    
    Returns:
        初始化好的模型实例（已移动到指定设备）
    """
    # 提取基础参数
    base_params = {
        'input_channels': config['input_channels'],
        'base_channels': config.get('base_channels', 64),
        'num_residual_blocks': config.get('num_residual_blocks', 3),
        'kernel_size': config.get('kernel_size', 3),
        'dropout': config['dropout'],
        'fc_hidden_size': config['fc_hidden_size'],
        'use_dsconv': config.get('use_dsconv', True),
    }
    
    # 提取可选参数到args字典
    args = {}
    optional_keys = [
        'use_channel_attention', 'attention_reduction',
        'use_initial_channel_selection', 'initial_channel_selection_method',
        'initial_channel_selection_reduction', 'use_fft', 'signal_length',
        'use_linear_conv', 'use_anti_aliasing', 'anti_aliasing_decay_factor',
        'anti_aliasing_method', 'zero_high_freq_after_attention',
        'high_freq_scale_factor', 'use_ptt', 'ptt_out_dim', 'ptt_use_unwrap',
        'ptt_sample_rate', 'ptt_freq_range', 'ptt_channel_downsample_factor',
        'use_channel_doubling'
    ]
    for key in optional_keys:
        if key in config:
            value = config[key]
            # 特殊处理ptt_freq_range，确保是tuple
            if key == 'ptt_freq_range' and isinstance(value, list):
                value = tuple(value)
            args[key] = value
    
    return create_model(
        **base_params,
        args=args,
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

