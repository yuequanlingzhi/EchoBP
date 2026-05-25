"""
基于FFT的1D卷积模块（参考FFTNET思路）

包含：
- FFTConv1d: 基于FFT的1D卷积层
- DepthwiseSeparableFFTConv1d: 基于FFT的深度可分离卷积
"""

import torch
import torch.nn as nn
from typing import Optional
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
        anti_aliasing_decay_factor: float = 10.0,
        anti_aliasing_method: str = "default"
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
            anti_aliasing_method: 抗混叠方法，"default"（固定衰减）或 "fft_attention"（频域注意力）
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
        self.anti_aliasing_method = anti_aliasing_method
        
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
        
        # 频域注意力模块（仅在anti_aliasing_method="fft_attention"时使用）
        if anti_aliasing_method == "fft_attention":
            # 使用全连接层从通道特征计算频域注意力权重
            # 对每个频率bin，从in_channels个通道计算一个权重值
            attention_hidden_size = max(32, in_channels // 4)  # 隐藏层大小，至少32
            self.freq_attention_fc = nn.Sequential(
                nn.Linear(in_channels, attention_hidden_size, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(attention_hidden_size, 1, bias=False),
                nn.Sigmoid()  # 输出范围[0, 1]，单个权重值
            )
        else:
            self.register_module('freq_attention_fc', None)
        
        # 偏置
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
    
    def _apply_anti_aliasing(self, weight_complex: torch.Tensor, x_fft: torch.Tensor, fft_bins: int) -> torch.Tensor:
        """
        应用抗混叠：对高频bin应用衰减
        
        Args:
            weight_complex: 复数权重，形状为 (groups, out_channels_per_group, in_channels_per_group, fft_bins)
            x_fft: 输入信号的频域表示，形状为 (batch, in_channels, fft_bins)
            fft_bins: FFT频率bin数量
        
        Returns:
            衰减后的权重
        """
        if self.anti_aliasing_method == "fft_attention":
            # 频域注意力机制：从通道特征通过全连接层计算每个频率bin的重要性权重
            batch_size = x_fft.shape[0]
            
            # 1. 计算每个频率bin的通道特征
            # x_fft: (batch, in_channels, fft_bins)
            # 使用幅度（反映频率能量）
            x_fft_magnitude = torch.abs(x_fft)  # (batch, in_channels, fft_bins)
            # 转置为 (batch, fft_bins, in_channels)，便于对每个频率bin处理
            x_fft_per_bin = x_fft_magnitude.transpose(1, 2)  # (batch, fft_bins, in_channels)
            
            # 2. 对每个频率bin，通过全连接层计算注意力权重
            # 将所有频率bin展平： (batch*fft_bins, in_channels)
            x_fft_flat = x_fft_per_bin.reshape(-1, self.in_channels)  # (batch*fft_bins, in_channels)
            # 通过全连接层：每个频率bin得到一个权重值
            freq_attention_flat = self.freq_attention_fc(x_fft_flat)  # (batch*fft_bins, 1)
            # 重塑回 (batch, fft_bins)
            freq_attention = freq_attention_flat.reshape(batch_size, fft_bins)  # (batch, fft_bins)
            # 对batch维度求平均，得到全局的注意力权重
            freq_attention = freq_attention.mean(dim=0)  # (fft_bins,)
            
            # 3. 创建频率索引：归一化到[0, 1]
            # 注意：必须使用实数类型，不能使用weight_complex的复数dtype
            real_dtype = weight_complex.real.dtype if hasattr(weight_complex, 'real') else torch.float32
            freqs = torch.linspace(0, 1, fft_bins, device=weight_complex.device, dtype=real_dtype)
            
            # 4. 奈奎斯特频率限制：下采样后 = 0.5 / stride
            nyquist_ratio = 0.5 / self.stride
            
            # 5. 结合奈奎斯特频率限制和学习的注意力权重
            # 对于超过奈奎斯特频率的部分，强制衰减（抗混叠）
            # 对于低于奈奎斯特频率的部分，使用学习的注意力权重（让模型关注重要频率）
            nyquist_mask = torch.sigmoid((nyquist_ratio - freqs) * self.anti_aliasing_decay_factor)  # (fft_bins,)
            
            # 6. 组合：在奈奎斯特频率以下使用注意力权重，以上强制衰减
            # 使用min确保不会超过奈奎斯特限制
            combined_attention = torch.min(freq_attention, nyquist_mask)  # (fft_bins,)
            
            # 7. 归一化：确保最大值为1，保持相对重要性
            combined_attention = combined_attention / (torch.max(combined_attention) + 1e-8)
            
            # 8. 应用注意力权重：扩展到与权重相同的形状
            # weight_complex: (groups, out, in, fft_bins)
            # combined_attention: (fft_bins,) -> (1, 1, 1, fft_bins)
            combined_attention = combined_attention.view(1, 1, 1, -1)
            weight_complex = weight_complex * combined_attention
            
        else:  # default
            # 默认策略：使用固定的sigmoid衰减
            # 创建频率索引：归一化到[0, 1]
            # 注意：必须使用实数类型，不能使用weight_complex的复数dtype
            real_dtype = weight_complex.real.dtype if hasattr(weight_complex, 'real') else torch.float32
            freqs = torch.linspace(0, 1, fft_bins, device=weight_complex.device, dtype=real_dtype)
            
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
            weights_complex_stacked = self._apply_anti_aliasing(weights_complex_stacked, x_fft, fft_bins)
        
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
        anti_aliasing_decay_factor: float = 10.0,
        anti_aliasing_method: str = "default"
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
            anti_aliasing_method: 抗混叠方法，"default"（固定衰减）或 "fft_attention"（频域注意力）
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
            anti_aliasing_decay_factor=anti_aliasing_decay_factor,
            anti_aliasing_method=anti_aliasing_method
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


