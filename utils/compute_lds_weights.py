"""
计算LDS（Label Distribution Smoothing）权重

基于核密度估计（KDE）计算标签分布平滑后的权重，用于处理数据分布不均的问题。
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import argparse
from typing import Tuple, Dict
import json
import sys
import os

# 添加项目根目录到sys.path，以便导入模块
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dataset import create_datasets, load_data_from_npz, load_data_from_path
from utils.config_utils import load_config


def compute_lds_weights(
    labels: np.ndarray,
    value_range: Tuple[float, float],
    num_bins: int = 100,
    sigma: float = 2.0,
    min_weight_ratio: float = 0.1,
    smooth_weights: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算LDS权重
    
    Args:
        labels: 标签数组 (N,)，可以是SBP或DBP
        value_range: 标签值范围 (min, max)
        num_bins: 直方图的bin数量，默认100
        sigma: 高斯核的标准差（平滑窗口），默认2.0（对应2-3 mmHg）
        min_weight_ratio: 最小权重相对于最大权重的比例，默认0.1（确保权重不会太小）
        smooth_weights: 是否对权重进行额外的平滑处理，默认True
    
    Returns:
        bin_centers: bin中心值数组 (num_bins,)
        weights: 对应的权重数组 (num_bins,)
    """
    min_val, max_val = value_range
    
    # 构建直方图
    hist, bin_edges = np.histogram(labels, bins=num_bins, range=(min_val, max_val))
    
    # 计算bin中心
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    
    # 使用高斯核平滑直方图（核密度估计）
    # 这相当于对经验分布进行卷积，得到有效密度
    smoothed_hist = gaussian_filter1d(hist.astype(float), sigma=sigma)
    
    # 避免除零：添加小的epsilon
    epsilon = 1e-6
    smoothed_hist = smoothed_hist + epsilon
    
    # 计算权重：权重 = 1 / 有效密度
    # 归一化使得权重与密度成反比
    weights = 1.0 / smoothed_hist
    
    # 设置权重下界：确保权重不会太小
    max_weight = weights.max()
    min_weight = max_weight * min_weight_ratio
    weights = np.clip(weights, min_weight, None)
    
    # 对权重进行额外的平滑处理（可选）
    if smooth_weights:
        # 使用较小的sigma对权重进行平滑，使分布更平滑
        weights = gaussian_filter1d(weights, sigma=1.0)
        # 平滑后重新设置下界
        weights = np.clip(weights, min_weight, None)
    
    # 归一化权重，使得平均权重为1（保持训练稳定性）
    weights = weights / weights.mean()
    
    return bin_centers, weights


def create_weight_mapping(
    bin_centers: np.ndarray,
    weights: np.ndarray,
    value_range: Tuple[float, float]
) -> Dict[str, np.ndarray]:
    """
    创建从血压值到权重的映射表
    
    Args:
        bin_centers: bin中心值数组
        weights: 对应的权重数组
        value_range: 标签值范围 (min, max)
    
    Returns:
        包含bin_centers和weights的字典
    """
    return {
        'bin_centers': bin_centers,
        'weights': weights,
        'value_range': value_range
    }


def get_weight_for_value(
    value: float,
    bin_centers: np.ndarray,
    weights: np.ndarray,
    value_range: Tuple[float, float]
) -> float:
    """
    根据血压值获取对应的权重（线性插值）
    
    Args:
        value: 血压值
        bin_centers: bin中心值数组
        weights: 对应的权重数组
        value_range: 标签值范围 (min, max)
    
    Returns:
        对应的权重值
    """
    min_val, max_val = value_range
    
    # 限制在范围内
    value = np.clip(value, min_val, max_val)
    
    # 线性插值
    idx = np.searchsorted(bin_centers, value)
    
    if idx == 0:
        return weights[0]
    elif idx >= len(bin_centers):
        return weights[-1]
    else:
        # 线性插值
        weight = np.interp(value, bin_centers[idx-1:idx+1], weights[idx-1:idx+1])
        return weight


def compute_lds_weights_from_dataset(
    data_path: str,
    split_ratio: float = 0.7,
    split_mode: str = 'global',
    random_seed: int = 7,
    data_category: str = 'default',
    use_data_type: str = 'Channel',
    sbp_range: Tuple[float, float] = (40.0, 200.0),
    dbp_range: Tuple[float, float] = (30.0, 150.0),
    num_bins: int = 100,
    sigma: float = 2.0,
    min_weight_ratio: float = 0.1,
    smooth_weights: bool = True
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    从数据集中计算LDS权重
    
    Args:
        data_path: 数据路径
        split_ratio: 训练集比例
        split_mode: 分割模式 ('by_subject' 或 'global')
        random_seed: 随机种子
        data_category: 数据类别 ('default' 或其他)
        use_data_type: 数据类型 ('Data' 或 'Channel')
        sbp_range: SBP值范围 (min, max)
        dbp_range: DBP值范围 (min, max)
        num_bins: 直方图的bin数量
        sigma: 高斯核的标准差
    
    Returns:
        包含SBP和DBP权重映射的字典
    """
    # 加载数据
    print(f"加载数据: {data_path}")
    if data_path.endswith('.npz'):
        data_dic = load_data_from_npz(data_path, data_category=data_category, use_data_type=use_data_type)
    else:
        data_dic = load_data_from_path(data_path, use_data_type=use_data_type)
    
    # 创建训练集（只使用训练集计算权重）
    train_dataset, _ = create_datasets(
        data_path_or_dic=data_dic,
        split_ratio=split_ratio,
        split_mode=split_mode,
        random_seed=random_seed,
        use_data_type=use_data_type,
        data_category=data_category
    )
    
    # 获取所有标签
    labels = train_dataset.labels  # (N, 2) - 第一列是SBP，第二列是DBP
    sbp_labels = labels[:, 0]  # (N,)
    dbp_labels = labels[:, 1]  # (N,)
    
    print(f"训练集样本数: {len(labels)}")
    print(f"SBP范围: [{sbp_labels.min():.1f}, {sbp_labels.max():.1f}]")
    print(f"DBP范围: [{dbp_labels.min():.1f}, {dbp_labels.max():.1f}]")
    
    # 计算SBP权重
    print(f"\n计算SBP LDS权重...")
    print(f"  范围: {sbp_range}, bins: {num_bins}, sigma: {sigma}")
    print(f"  最小权重比例: {min_weight_ratio}, 平滑权重: {smooth_weights}")
    sbp_bin_centers, sbp_weights = compute_lds_weights(
        sbp_labels, sbp_range, num_bins, sigma, min_weight_ratio, smooth_weights
    )
    print(f"  SBP权重范围: [{sbp_weights.min():.4f}, {sbp_weights.max():.4f}], 均值: {sbp_weights.mean():.4f}")
    
    # 计算DBP权重
    print(f"\n计算DBP LDS权重...")
    print(f"  范围: {dbp_range}, bins: {num_bins}, sigma: {sigma}")
    print(f"  最小权重比例: {min_weight_ratio}, 平滑权重: {smooth_weights}")
    dbp_bin_centers, dbp_weights = compute_lds_weights(
        dbp_labels, dbp_range, num_bins, sigma, min_weight_ratio, smooth_weights
    )
    print(f"  DBP权重范围: [{dbp_weights.min():.4f}, {dbp_weights.max():.4f}], 均值: {dbp_weights.mean():.4f}")
    
    # 创建权重映射
    result = {
        'sbp': create_weight_mapping(sbp_bin_centers, sbp_weights, sbp_range),
        'dbp': create_weight_mapping(dbp_bin_centers, dbp_weights, dbp_range)
    }
    
    return result


def main():
    parser = argparse.ArgumentParser(description='计算LDS权重')
    parser.add_argument('--config', type=str, default='configs/config.toml',
                        help='配置文件路径')
    parser.add_argument('--output', type=str, default='checkpoints/lds_weights.npy',
                        help='输出权重文件路径')
    parser.add_argument('--sbp-range', type=float, nargs=2, default=[80.0, 150.0],
                        metavar=('MIN', 'MAX'), help='SBP值范围')
    parser.add_argument('--dbp-range', type=float, nargs=2, default=[40.0, 100.0],
                        metavar=('MIN', 'MAX'), help='DBP值范围')
    parser.add_argument('--num-bins', type=int, default=20,
                        help='直方图的bin数量（默认100）')
    parser.add_argument('--sigma', type=float, default=2.0,
                        help='高斯核的标准差（平滑窗口，默认2.0，对应2-3 mmHg）')
    parser.add_argument('--min-weight-ratio', type=float, default=0.2,
                        help='最小权重相对于最大权重的比例（默认0.1，确保权重不会太小）')
    parser.add_argument('--no-smooth-weights', action='store_false', dest='smooth_weights',
                        help='禁用权重的额外平滑处理')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 从配置中获取参数
    data_path = config['data']['data_path']
    split_ratio = config['data'].get('split_ratio', 0.7)
    split_mode = config['data'].get('split_mode', 'global')
    random_seed = config['data'].get('random_seed', 7)
    data_category = config['data'].get('data_category', 'default')
    use_data_type = config['data'].get('data_type', 'Channel')
    
    # 计算权重
    print("=" * 80)
    print("计算LDS权重")
    print("=" * 80)
    
    weights_dict = compute_lds_weights_from_dataset(
        data_path=data_path,
        split_ratio=split_ratio,
        split_mode=split_mode,
        random_seed=random_seed,
        data_category=data_category,
        use_data_type=use_data_type,
        sbp_range=tuple(args.sbp_range),
        dbp_range=tuple(args.dbp_range),
        num_bins=args.num_bins,
        sigma=args.sigma,
        min_weight_ratio=args.min_weight_ratio,
        smooth_weights=args.smooth_weights
    )
    
    # 保存权重
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存为npy文件（字典格式）
    np.save(output_path, weights_dict)
    print(f"\n权重已保存到: {output_path}")
    
    # 同时保存为JSON格式（便于查看）
    json_path = output_path.with_suffix('.json')
    json_dict = {
        'sbp': {
            'bin_centers': weights_dict['sbp']['bin_centers'].tolist(),
            'weights': weights_dict['sbp']['weights'].tolist(),
            'value_range': weights_dict['sbp']['value_range']
        },
        'dbp': {
            'bin_centers': weights_dict['dbp']['bin_centers'].tolist(),
            'weights': weights_dict['dbp']['weights'].tolist(),
            'value_range': weights_dict['dbp']['value_range']
        }
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_dict, f, indent=2, ensure_ascii=False)
    print(f"权重（JSON格式）已保存到: {json_path}")
    
    print("\n" + "=" * 80)
    print("LDS权重计算完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
