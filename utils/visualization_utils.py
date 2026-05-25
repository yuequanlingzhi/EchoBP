"""
可视化工具：用于绘制freq_attention注意力图
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
from torch.utils.data import DataLoader


def find_fft_conv_layers(model: nn.Module, prefix: str = "") -> List[Tuple[str, nn.Module]]:
    """
    递归查找模型中所有的FFTConv1d层
    
    Args:
        model: PyTorch模型
        prefix: 层名称前缀
        
    Returns:
        包含(层名称, 层对象)的列表
    """
    fft_layers = []
    
    # 使用named_modules来遍历所有模块（包括嵌套的）
    for name, module in model.named_modules():
        # 检查是否是FFTConv1d
        module_type = type(module).__name__
        if module_type == 'FFTConv1d':
            # 检查是否有freq_attention_fc且anti_aliasing_method是fft_attention
            if hasattr(module, 'freq_attention_fc') and module.freq_attention_fc is not None:
                # 检查是否启用了fft_attention
                if hasattr(module, 'anti_aliasing_method') and module.anti_aliasing_method == 'fft_attention':
                    fft_layers.append((name, module))
    
    return fft_layers


def extract_attention_masks(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_samples: int = 10
) -> Dict[str, List[np.ndarray]]:
    """
    从模型中提取freq_attention的注意力mask
    
    Args:
        model: 训练好的模型
        data_loader: 数据加载器
        device: 设备
        num_samples: 使用的样本数量
        
    Returns:
        字典，键为层名称，值为该层的注意力mask列表
    """
    model.eval()
    
    # 找到所有FFTConv1d层
    fft_layers = find_fft_conv_layers(model)
    
    if len(fft_layers) == 0:
        print("Warning: No FFTConv1d layers found")
        return {}
    
    print(f"Found {len(fft_layers)} FFTConv1d layers")
    
    # 存储每层的注意力mask和输入
    attention_masks = {name: [] for name, _ in fft_layers}
    layer_inputs = {name: None for name, _ in fft_layers}
    
    # 注册hook来捕获每层的输入
    hooks = []
    
    def make_hook(layer_name):
        def hook(module, input, output):
            if input[0] is not None:
                layer_inputs[layer_name] = input[0].detach()
        return hook
    
    for layer_name, layer_module in fft_layers:
        hook = layer_module.register_forward_hook(make_hook(layer_name))
        hooks.append(hook)
    
    # 收集样本
    samples_collected = 0
    with torch.no_grad():
        for batch_idx, (data, _) in enumerate(data_loader):
            if samples_collected >= num_samples:
                break
            
            data = data.to(device)
            batch_size = data.shape[0]
            
            # 对每个样本提取注意力mask
            for sample_idx in range(min(batch_size, num_samples - samples_collected)):
                sample = data[sample_idx:sample_idx+1]  # (1, channels, length)
                
                # 前向传播以捕获每层的输入
                _ = model(sample)
                
                # 为每层提取注意力mask
                for layer_name, layer_module in fft_layers:
                    try:
                        # 获取该层的实际输入
                        layer_input = layer_inputs[layer_name]
                        if layer_input is None:
                            continue
                        
                        # 获取输入信号的尺寸
                        batch_size_layer, in_channels, signal_length = layer_input.shape
                        
                        # 计算padding后的长度
                        padding = layer_module.padding if hasattr(layer_module, 'padding') else 0
                        padded_length = signal_length + 2 * padding
                        
                        # 计算FFT大小
                        use_linear_conv = getattr(layer_module, 'use_linear_conv', True)
                        kernel_size = getattr(layer_module, 'kernel_size', 3)
                        
                        if use_linear_conv:
                            fft_size = padded_length + kernel_size - 1
                        else:
                            fft_size = padded_length
                        
                        fft_bins = fft_size // 2 + 1
                        
                        # 应用padding
                        if padding > 0:
                            sample_padded = nn.functional.pad(layer_input, (padding, padding), mode='reflect')
                        else:
                            sample_padded = layer_input
                        
                        # FFT转换
                        x_fft = torch.fft.rfft(sample_padded, n=fft_size, dim=-1)  # (batch, channels, fft_bins)
                        
                        # 调用_compute_anti_aliasing_mask获取注意力mask
                        if hasattr(layer_module, '_compute_anti_aliasing_mask'):
                            attention_mask = layer_module._compute_anti_aliasing_mask(x_fft, fft_bins)
                            # 转换为numpy
                            attention_mask_np = attention_mask.cpu().numpy()  # (in_channels, fft_bins)
                            attention_masks[layer_name].append(attention_mask_np)
                        else:
                            print(f"Warning: Layer {layer_name} does not have _compute_anti_aliasing_mask method")
                    
                    except Exception as e:
                        print(f"Warning: Error extracting attention mask from layer {layer_name}: {e}")
                        import traceback
                        traceback.print_exc()
                
                samples_collected += 1
                if samples_collected >= num_samples:
                    break
    
    # 移除hooks
    for hook in hooks:
        hook.remove()
    
    return attention_masks


def visualize_freq_attention(
    attention_masks: Dict[str, List[np.ndarray]],
    save_path: str,
    show_per_channel: bool = False,
    show_average: bool = True,
    sample_rate: float = 100.0
):
    """
    可视化freq_attention注意力图
    
    Args:
        attention_masks: 注意力mask字典，键为层名称，值为该层的注意力mask列表
        save_path: 保存路径
        show_per_channel: 是否显示每个通道的注意力图
        show_average: 是否显示平均注意力图
        sample_rate: 采样率（Hz），用于计算频率轴
    """
    if len(attention_masks) == 0:
        print("Warning: No attention masks to visualize")
        return
    
    num_layers = len(attention_masks)
    
    # 计算子图布局
    if show_per_channel and show_average:
        # 每个层需要2个子图：一个显示所有通道，一个显示平均
        nrows = num_layers * 2
    else:
        nrows = num_layers
    
    ncols = 1
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
    if nrows == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    plot_idx = 0
    
    for layer_name, masks_list in attention_masks.items():
        if len(masks_list) == 0:
            continue
        
        # 计算平均mask
        masks_array = np.array(masks_list)  # (num_samples, in_channels, fft_bins)
        avg_mask = np.mean(masks_array, axis=0)  # (in_channels, fft_bins)
        
        # 计算频率轴
        # 假设所有样本的fft_bins相同
        fft_bins = avg_mask.shape[-1]
        freqs = np.fft.rfftfreq(fft_bins * 2 - 2, 1.0 / sample_rate)
        # 由于rfft只返回一半，需要调整
        if len(freqs) > fft_bins:
            freqs = freqs[:fft_bins]
        
        # 显示平均注意力图
        if show_average:
            ax = axes[plot_idx]
            # 对所有通道求平均
            avg_mask_all_channels = np.mean(avg_mask, axis=0)  # (fft_bins,)
            
            ax.plot(freqs, avg_mask_all_channels, linewidth=2)
            ax.set_xlabel('Frequency (Hz)', fontsize=12)
            ax.set_ylabel('Attention Weight', fontsize=12)
            ax.set_title(f'{layer_name} - Average Attention', fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0, sample_rate / 2])
            
            plot_idx += 1
        
        # 显示每个通道的注意力图
        if show_per_channel:
            ax = axes[plot_idx]
            
            # 绘制所有通道
            num_channels = avg_mask.shape[0]
            for ch_idx in range(min(num_channels, 20)):  # 最多显示20个通道
                ax.plot(freqs, avg_mask[ch_idx], alpha=0.5, linewidth=1, label=f'Channel {ch_idx}')
            
            ax.set_xlabel('Frequency (Hz)', fontsize=12)
            ax.set_ylabel('Attention Weight', fontsize=12)
            ax.set_title(f'{layer_name} - Per-Channel Attention', fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0, sample_rate / 2])
            if num_channels <= 10:
                ax.legend(fontsize=8)
            
            plot_idx += 1
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Attention visualization saved to: {save_path}")
    plt.close()


def draw_freq_attention_visualization(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    output_dir: str,
    config: Dict[str, Any]
):
    """
    绘制freq_attention注意力图的主函数
    
    Args:
        model: 训练好的模型
        val_loader: 验证集数据加载器
        device: 设备
        output_dir: 输出目录
        config: 配置字典，包含draw相关的配置
    """
    draw_config = config.get('draw', {})
    
    if not draw_config.get('enable', False):
        print("Visualization disabled, skipping attention plot")
        return
    
    print("\n" + "=" * 80)
    print("Starting freq_attention visualization...")
    
    # 获取配置参数
    num_samples = draw_config.get('num_samples', 10)
    save_path = draw_config.get('save_path', 'freq_attention_visualization.png')
    show_per_channel = draw_config.get('show_per_channel', False)
    show_average = draw_config.get('show_average', True)
    
    # 构建完整保存路径
    full_save_path = Path(output_dir) / save_path
    full_save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 提取注意力mask
    attention_masks = extract_attention_masks(
        model=model,
        data_loader=val_loader,
        device=device,
        num_samples=num_samples
    )
    
    if len(attention_masks) == 0:
        print("Warning: Failed to extract any attention masks, skipping visualization")
        return
    
    # 可视化
    visualize_freq_attention(
        attention_masks=attention_masks,
        save_path=str(full_save_path),
        show_per_channel=show_per_channel,
        show_average=show_average
    )
    
    print("=" * 80)
