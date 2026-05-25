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
import torch.fft
import math


class FFTConv1d(nn.Module):
    """
    基于FFT的1D卷积层（参考FFTNET思路）
    
    使用FFT在频域进行卷积操作：
    1. 将输入信号和卷积核转换到频域
    2. 在频域相乘（相当于时域卷积）
    3. 转换回时域
    
    优势：
    - 对于长序列，FFT卷积比标准卷积更高效
    - 可以捕获全局频率特征
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = False,
        groups: int = 1,
        signal_length: int = 800,
        use_linear_conv: bool = True,
        use_anti_aliasing: bool = True,
        anti_aliasing_decay_factor: float = 10.0
    ):
        """
        初始化FFT卷积层
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小（用于初始化，实际在频域操作）
            stride: 步长（下采样时使用）
            padding: 填充（用于保持空间维度）
            bias: 是否使用偏置
            groups: 分组数（1=标准卷积，in_channels=深度可分离卷积）
            signal_length: 输入信号长度（用于计算fft_bins）
            use_linear_conv: 是否使用线性卷积（零填充至N+K-1，避免循环卷积边界效应）
            use_anti_aliasing: 是否使用抗混叠（频域高频衰减，避免下采样混叠）
            anti_aliasing_decay_factor: 抗混叠衰减因子（越大衰减越快，默认10.0）
        """
        super(FFTConv1d, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.use_linear_conv = use_linear_conv
        self.use_anti_aliasing = use_anti_aliasing
        self.anti_aliasing_decay_factor = anti_aliasing_decay_factor
        
        # 自动计算padding以保持空间维度
        if padding is None:
            padding = kernel_size // 2
        
        self.padding = padding
        
        # 计算每个组的输入/输出通道数
        assert in_channels % groups == 0, f"in_channels ({in_channels}) 必须能被 groups ({groups}) 整除"
        assert out_channels % groups == 0, f"out_channels ({out_channels}) 必须能被 groups ({groups}) 整除"
        
        self.in_channels_per_group = in_channels // groups
        self.out_channels_per_group = out_channels // groups
        
        # 计算fft_bins：考虑padding后的信号长度和线性卷积选项
        # padded_length = signal_length + 2 * padding
        padded_length = signal_length + 2 * self.padding
        
        # 如果使用线性卷积，需要计算线性卷积所需的FFT大小
        if use_linear_conv:
            # 线性卷积所需长度：N + K - 1
            linear_conv_length = padded_length + self.kernel_size - 1
            # 直接使用线性卷积长度作为FFT大小（不向上取整到2的幂次，避免FFT长度变化过多）
            fft_size = linear_conv_length
            # rfft的输出大小 = fft_size // 2 + 1
            fft_bins = fft_size // 2 + 1
        else:
            # 循环卷积：fft_bins = padded_length // 2 + 1
            fft_bins = padded_length // 2 + 1
        
        # 频域权重：直接生成堆叠的权重张量，避免for循环
        # 权重形状: (groups, out_channels_per_group, in_channels_per_group, fft_bins)
        # 直接创建堆叠的权重张量，使用Xavier初始化
        weight_real_stacked = torch.randn(
            groups,
            self.out_channels_per_group,
            self.in_channels_per_group,
            fft_bins
        ) * math.sqrt(2.0 / (self.in_channels_per_group * fft_bins))
        
        weight_imag_stacked = torch.randn(
            groups,
            self.out_channels_per_group,
            self.in_channels_per_group,
            fft_bins
        ) * math.sqrt(2.0 / (self.in_channels_per_group * fft_bins))
        
        # 注册为可训练参数
        self.weight_real_stacked = nn.Parameter(weight_real_stacked)
        self.weight_imag_stacked = nn.Parameter(weight_imag_stacked)
        
        # 偏置
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
    
    def _apply_anti_aliasing(self, weight_complex: torch.Tensor, fft_bins: int) -> torch.Tensor:
        """
        应用抗混叠：对高频bin应用衰减
        
        Args:
            weight_complex: 复数权重，形状为 (groups, out_channels_per_group, in_channels_per_group, fft_bins)
            fft_bins: FFT频率bin数量
        
        Returns:
            衰减后的权重
        """
        # 创建频率索引：归一化到[0, 1]
        freqs = torch.linspace(0, 1, fft_bins, device=weight_complex.device, dtype=weight_complex.dtype)
        
        # 奈奎斯特频率 = 0.5，下采样后 = 0.5 / stride
        nyquist_ratio = 0.5 / self.stride
        
        # 高频衰减：使用sigmoid实现平滑衰减
        # sigmoid((nyquist_ratio - freqs) * factor) 在freqs < nyquist_ratio时接近1，否则接近0
        decay = torch.sigmoid((nyquist_ratio - freqs) * self.anti_aliasing_decay_factor)
        
        # 应用衰减：扩展到与权重相同的形状
        # weight_complex: (groups, out, in, fft_bins)
        # decay: (fft_bins,) -> (1, 1, 1, fft_bins)
        decay = decay.view(1, 1, 1, -1)
        decay = decay/torch.max(torch.abs(decay))
        weight_complex = weight_complex * decay
        
        return weight_complex
    
    def _get_fft_size(self, signal_length: int) -> int:
        """
        计算FFT大小
        
        Args:
            signal_length: 填充后的信号长度
        
        Returns:
            FFT大小（如果是线性卷积，直接使用线性卷积长度）
        """
        if self.use_linear_conv:
            # 线性卷积所需长度：N + K - 1
            # 其中 N = signal_length, K = kernel_size (或等效的频域支持)
            linear_conv_length = signal_length + self.kernel_size - 1
            # 直接使用线性卷积长度（不向上取整到2的幂次，避免FFT长度变化过多）
            return linear_conv_length
        else:
            # 循环卷积：使用信号长度本身
            return signal_length
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, in_channels, length)
        
        Returns:
            输出张量，形状为 (batch, out_channels, length // stride)
        """
        batch_size, in_channels, signal_length = x.shape
        
        # 应用padding
        if self.padding > 0:
            x = nn.functional.pad(x, (self.padding, self.padding), mode='reflect')
            padded_length = signal_length + 2 * self.padding
        else:
            padded_length = signal_length
        
        # 确定FFT大小
        fft_size = self._get_fft_size(padded_length)
        
        # 一次性对所有输入通道进行FFT转换到频域（并行优化）
        # 使用rfft（实数FFT）以提高效率，输出形状为 (batch, in_channels, fft_size//2+1)
        x_fft = torch.fft.rfft(x, n=fft_size, dim=-1)  # (batch, in_channels, fft_bins)
        fft_bins = x_fft.shape[-1]
        
        # 直接使用预先生成的堆叠权重，无需循环和检查
        # 权重形状: (groups, out_channels_per_group, in_channels_per_group, fft_bins)
        # 由于fft_bins在初始化时已计算好，直接使用即可
        weights_complex_stacked = torch.complex(self.weight_real_stacked, self.weight_imag_stacked)  # (groups, out, in, fft_bins)
        
        # 应用抗混叠：如果启用且stride > 1，对高频bin应用衰减
        if self.use_anti_aliasing and self.stride > 1:
            weights_complex_stacked = self._apply_anti_aliasing(weights_complex_stacked, fft_bins)
        
        # 并行计算所有组的频域卷积
        # 将输入按组分割: (batch, groups, in_channels_per_group, fft_bins)
        x_fft_grouped = x_fft.view(
            batch_size, 
            self.groups, 
            self.in_channels_per_group, 
            fft_bins
        )  # (batch, groups, in_channels_per_group, fft_bins)
        
        # 使用einsum进行批量并行矩阵乘法
        # x_fft_grouped: (batch, groups, in_channels_per_group, fft_bins)
        # weights_complex_stacked: (groups, out_channels_per_group, in_channels_per_group, fft_bins)
        # 输出: (batch, groups, out_channels_per_group, fft_bins)
        # g=groups, b=batch, i=in_channels_per_group, o=out_channels_per_group, f=fft_bins
        # 对i维度求和（矩阵乘法），g维度对应匹配
        output_fft_grouped = torch.einsum(
            'bgif,goif->bgof', 
            x_fft_grouped, 
            weights_complex_stacked
        )  # (batch, groups, out_channels_per_group, fft_bins)
        
        # 重塑为 (batch, out_channels, fft_bins) 以便一次性进行IFFT
        output_fft = output_fft_grouped.view(
            batch_size,
            self.out_channels,
            fft_bins
        )  # (batch, out_channels, fft_bins)
        
        # 一次性转换所有输出通道回时域（并行优化）
        output = torch.fft.irfft(output_fft, n=fft_size, dim=-1)  # (batch, out_channels, fft_size)
        
        # 裁剪到原始长度（去除padding）
        # 对于线性卷积，需要裁剪到原始信号长度
        if self.use_linear_conv:
            # 线性卷积输出长度 = signal_length + kernel_size - 1
            # 需要裁剪到原始信号长度（去除padding）
            if self.padding > 0:
                # 裁剪：保留中间的有效部分
                # 输出长度 = fft_size，需要裁剪到 signal_length
                if output.shape[-1] >= signal_length:
                    # 计算裁剪起始位置：去除padding和多余的线性卷积部分
                    crop_start = self.padding
                    crop_end = crop_start + signal_length
                    output = output[:, :, crop_start:crop_end]
                else:
                    # 如果输出太短，只裁剪前面
                    output = output[:, :, self.padding:]
            else:
                # 没有padding，直接裁剪到signal_length
                if output.shape[-1] > signal_length:
                    # 线性卷积输出更长，裁剪到signal_length
                    excess = output.shape[-1] - signal_length
                    crop_start = excess // 2
                    output = output[:, :, crop_start:crop_start + signal_length]
        else:
            # 循环卷积：按原来的方式裁剪
            if self.padding > 0:
                # 确保有足够的长度来裁剪
                if output.shape[-1] > 2 * self.padding:
                    output = output[:, :, self.padding:-self.padding]
                else:
                    # 如果输出太短，只裁剪前面
                    output = output[:, :, self.padding:]
        
        # 应用stride下采样
        if self.stride > 1:
            output = output[:, :, ::self.stride]
        
        # 应用偏置
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1)
        
        return output


class DepthwiseSeparableFFTConv1d(nn.Module):
    """
    基于FFT的深度可分离卷积（Depthwise Separable FFT Convolution）
    
    将标准卷积分解为两个步骤：
    1. Depthwise FFT Convolution: 对每个输入通道独立进行FFT卷积
    2. Pointwise Convolution: 使用1x1卷积进行通道融合（或使用FFT）
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = False,
        apply_relu: bool = True,
        signal_length: int = 800,
        use_linear_conv: bool = True,
        use_anti_aliasing: bool = True,
        anti_aliasing_decay_factor: float = 10.0
    ):
        """
        初始化深度可分离FFT卷积
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小（用于初始化）
            stride: 步长
            padding: 填充（如果为None，则自动计算以保持空间维度）
            bias: 是否使用偏置
            apply_relu: 是否在最后应用ReLU
            signal_length: 输入信号长度（用于计算fft_bins）
            use_linear_conv: 是否使用线性卷积（避免循环卷积边界效应）
            use_anti_aliasing: 是否使用抗混叠（避免下采样混叠）
            anti_aliasing_decay_factor: 抗混叠衰减因子
        """
        super(DepthwiseSeparableFFTConv1d, self).__init__()
        
        # 自动计算padding以保持空间维度
        if padding is None:
            padding = kernel_size // 2
        
        # Depthwise FFT Convolution: 每个输入通道独立FFT卷积
        # groups=in_channels 表示每个输入通道独立卷积
        self.depthwise = FFTConv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
            groups=in_channels,  # 关键：groups=in_channels实现depthwise
            signal_length=signal_length,
            use_linear_conv=use_linear_conv,
            use_anti_aliasing=use_anti_aliasing,
            anti_aliasing_decay_factor=anti_aliasing_decay_factor
        )
        self.bn_depthwise = nn.BatchNorm1d(in_channels)
        
        # Pointwise Convolution: 1x1卷积进行通道融合
        # 对于1x1卷积，可以直接使用标准卷积（因为kernel_size=1时FFT没有优势）
        # 或者也可以使用FFT，这里我们使用标准卷积以提高效率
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
        # Depthwise FFT Convolution
        x = self.depthwise(x)
        x = self.bn_depthwise(x)
        x = self.relu(x)
        
        # Pointwise Convolution
        x = self.pointwise(x)
        x = self.bn_pointwise(x)
        x = self.relu(x)
        
        return x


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
        reduction: int = 16,
        use_fft: bool = False
    ):
        """
        初始化通道选择模块
        
        Args:
            input_channels: 输入通道数
            base_channels: 输出通道数（base_channels）
            method: 选择方法，"1x1_conv" 或 "channel_attention"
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
        use_dsconv: bool = True,
        use_fft: bool = False,
        signal_length: int = 800,
        use_linear_conv: bool = True,
        use_anti_aliasing: bool = True,
        anti_aliasing_decay_factor: float = 10.0
    ):
        """
        初始化残差块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长（只在第一个DSConv中使用）
            use_dsconv: 是否使用深度可分离卷积（True）或标准卷积（False）
            use_fft: 是否使用FFT卷积（True）或标准卷积（False）
            signal_length: 输入信号长度（用于计算fft_bins）
            use_linear_conv: 是否使用线性卷积（避免循环卷积边界效应）
            use_anti_aliasing: 是否使用抗混叠（避免下采样混叠）
            anti_aliasing_decay_factor: 抗混叠衰减因子
        """
        super(ResidualBlock1D, self).__init__()
        
        self.use_dsconv = use_dsconv
        self.use_fft = use_fft
        
        # 计算第一次卷积后的信号长度（考虑stride下采样）
        padding = kernel_size // 2
        output_length_after_conv1 = (signal_length + 2 * padding - kernel_size) // stride + 1
        
        # 主路径：两次DSConv（或标准卷积）
        if use_dsconv:
            if use_fft:
                # 使用FFT版本的深度可分离卷积
                # 第一次DSConv（可能包含stride下采样，包含ReLU）
                self.conv1 = DepthwiseSeparableFFTConv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    apply_relu=True,
                    signal_length=signal_length,
                    use_linear_conv=use_linear_conv,
                    use_anti_aliasing=use_anti_aliasing,
                    anti_aliasing_decay_factor=anti_aliasing_decay_factor
                )
                # 第二次DSConv（stride=1，保持空间维度，不包含最后的ReLU，因为残差连接后会加ReLU）
                self.conv2 = DepthwiseSeparableFFTConv1d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    apply_relu=False,
                    signal_length=output_length_after_conv1,
                    use_linear_conv=use_linear_conv,
                    use_anti_aliasing=use_anti_aliasing,
                    anti_aliasing_decay_factor=anti_aliasing_decay_factor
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
                # 第一次FFT卷积（可能包含stride下采样）
                self.conv1 = nn.Sequential(
                    FFTConv1d(
                        in_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                        bias=False,
                        signal_length=signal_length,
                        use_linear_conv=use_linear_conv,
                        use_anti_aliasing=use_anti_aliasing,
                        anti_aliasing_decay_factor=anti_aliasing_decay_factor
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True)
                )
                # 第二次FFT卷积（stride=1，保持空间维度）
                self.conv2 = nn.Sequential(
                    FFTConv1d(
                        out_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=padding,
                        bias=False,
                        signal_length=output_length_after_conv1,
                        use_linear_conv=use_linear_conv,
                        use_anti_aliasing=use_anti_aliasing,
                        anti_aliasing_decay_factor=anti_aliasing_decay_factor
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
        initial_channel_selection_reduction: int = 16,
        use_fft: bool = False,
        signal_length: int = 800,
        use_linear_conv: bool = True,
        use_anti_aliasing: bool = True,
        anti_aliasing_decay_factor: float = 10.0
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
            use_fft: 是否使用FFT卷积替换标准卷积（参考FFTNET思路）
            signal_length: 输入信号长度（用于计算fft_bins，默认800）
            use_linear_conv: 是否使用线性卷积（零填充至N+K-1，避免循环卷积边界效应，默认True）
            use_anti_aliasing: 是否使用抗混叠（频域高频衰减，避免下采样混叠，默认True）
            anti_aliasing_decay_factor: 抗混叠衰减因子（越大衰减越快，默认10.0）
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
        self.use_fft = use_fft
        self.signal_length = signal_length
        self.use_linear_conv = use_linear_conv
        self.use_anti_aliasing = use_anti_aliasing
        self.anti_aliasing_decay_factor = anti_aliasing_decay_factor
        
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
        if use_fft:
            self.initial_conv = nn.Sequential(
                FFTConv1d(
                    initial_conv_input_channels,
                    base_channels,
                    kernel_size=7,
                    stride=1,
                    padding=3,
                    bias=False,
                    signal_length=signal_length,
                    use_linear_conv=use_linear_conv,
                    use_anti_aliasing=use_anti_aliasing,
                    anti_aliasing_decay_factor=anti_aliasing_decay_factor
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
                    use_dsconv=use_dsconv,
                    use_fft=use_fft,
                    signal_length=current_signal_length,
                    use_linear_conv=use_linear_conv,
                    use_anti_aliasing=use_anti_aliasing,
                    anti_aliasing_decay_factor=anti_aliasing_decay_factor
                )
            )
            # 计算当前block输出后的信号长度（考虑stride下采样）
            padding = kernel_size // 2
            if stride > 1:
                current_signal_length = (current_signal_length + 2 * padding - kernel_size) // stride + 1
        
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
            'use_fft': self.use_fft,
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
    use_fft: bool = False,
    signal_length: int = 800,
    use_linear_conv: bool = True,
    use_anti_aliasing: bool = True,
    anti_aliasing_decay_factor: float = 10.0,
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
        use_fft: 是否使用FFT卷积替换标准卷积（参考FFTNET思路）
        signal_length: 输入信号长度（用于计算fft_bins，默认800）
        use_linear_conv: 是否使用线性卷积（零填充至N+K-1，避免循环卷积边界效应，默认True）
        use_anti_aliasing: 是否使用抗混叠（频域高频衰减，避免下采样混叠，默认True）
        anti_aliasing_decay_factor: 抗混叠衰减因子（越大衰减越快，默认10.0）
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
        initial_channel_selection_reduction=initial_channel_selection_reduction,
        use_fft=use_fft,
        signal_length=signal_length,
        use_linear_conv=use_linear_conv,
        use_anti_aliasing=use_anti_aliasing,
        anti_aliasing_decay_factor=anti_aliasing_decay_factor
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
        use_fft=config.get('use_fft', False),
        signal_length=config.get('signal_length', 800),
        use_linear_conv=config.get('use_linear_conv', True),
        use_anti_aliasing=config.get('use_anti_aliasing', True),
        anti_aliasing_decay_factor=config.get('anti_aliasing_decay_factor', 10.0),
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

