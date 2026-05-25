"""
训练脚本：使用 StackedLSTMBloodPressure 模型训练血压预测模型
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Union
import argparse
from pathlib import Path
import json
from datetime import datetime
from tqdm import tqdm
import pickle
from models.backbone.lstmBP import get_device
from utils.losses import get_loss_function
from utils.training_utils import train_epoch, train_downstream_epoch
from utils.evaluation_utils import validate, evaluate_test_set, evaluate_test_set_with_mixup, calculate_error_distribution
from dataset import load_data_from_npz, norm, _WaveDatasetFromArrays, _WaveDatasetFromData, ContrastiveDataset
from utils.checkpoint_utils import save_checkpoint
from utils.config_utils import load_config, get_model_loader
from utils.logger import setup_logger
from utils.scheduler_utils import create_scheduler_from_config, step_scheduler
from utils.train_flow import (
    create_data_loaders,
    train_contrastive_phase,
    setup_encoder_freeze_state,
    should_freeze_encoder,
    print_model_parameters_info,
    save_training_history,
    _create_optimizer_for_freeze_state,
    _extract_data_from_all_data_dic
)
from utils.visualization_utils import draw_freq_attention_visualization


def split_subject_data_for_one_shot(
    subject_data: Dict[str, np.ndarray],
    one_shot_num: int,
    random_seed: Optional[int] = None
) -> tuple:
    """
    将subject的数据分割为训练集和测试集（用于one_shot模式）
    
    Args:
        subject_data: subject的数据字典，格式为 {'Data': array, 'GT': array} 或包含 'subcategories'
        one_shot_num: 加入训练集的数据条数
        random_seed: 随机种子，用于打乱数据
        
    Returns:
        train_data: 训练集数据字典（包含one_shot_num条数据）
        test_data: 测试集数据字典（包含剩余数据）
    """
    if random_seed is not None:
        np.random.seed(random_seed)
        random.seed(random_seed)
    
    train_data = {}
    test_data = {}
    
    # 处理直接数据（default类别）
    if 'Data' in subject_data and len(subject_data['Data']) > 0:
        data = subject_data['Data']  # (n, channels, length)
        labels = subject_data['GT']  # (n, 2)
        
        n_samples = len(data)
        
        # 如果数据量少于等于one_shot_num，全部加入训练集，测试集为空
        if n_samples <= one_shot_num:
            train_data['Data'] = data
            train_data['GT'] = labels
            # 创建空的测试集
            test_data['Data'] = np.empty((0,) + data.shape[1:], dtype=data.dtype)
            test_data['GT'] = np.empty((0, 2), dtype=labels.dtype)
        else:
            # 打乱数据
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            # 分割数据
            train_indices = indices[:one_shot_num]
            test_indices = indices[one_shot_num:]
            
            train_data['Data'] = data[train_indices]
            train_data['GT'] = labels[train_indices]
            test_data['Data'] = data[test_indices]
            test_data['GT'] = labels[test_indices]
    
    # 处理子类别数据（如果有）
    if 'subcategories' in subject_data:
        train_data['subcategories'] = {}
        test_data['subcategories'] = {}
        
        for subcat_name, subcat_data in subject_data['subcategories'].items():
            if 'Data' in subcat_data and len(subcat_data['Data']) > 0:
                data = subcat_data['Data']
                labels = subcat_data['GT']
                
                n_samples = len(data)
                
                if n_samples <= one_shot_num:
                    train_data['subcategories'][subcat_name] = {
                        'Data': data,
                        'GT': labels
                    }
                    test_data['subcategories'][subcat_name] = {
                        'Data': np.empty((0,) + data.shape[1:], dtype=data.dtype),
                        'GT': np.empty((0, 2), dtype=labels.dtype)
                    }
                else:
                    # 打乱数据
                    indices = np.arange(n_samples)
                    np.random.shuffle(indices)
                    
                    # 分割数据
                    train_indices = indices[:one_shot_num]
                    test_indices = indices[one_shot_num:]
                    
                    train_data['subcategories'][subcat_name] = {
                        'Data': data[train_indices],
                        'GT': labels[train_indices]
                    }
                    test_data['subcategories'][subcat_name] = {
                        'Data': data[test_indices],
                        'GT': labels[test_indices]
                    }
    
    return train_data, test_data


def load_and_split_multiple_robustness_data(
    data_path: str,
    robustness_data_categories: list,
    robustness_split_ratio: float,
    split_mode: str,
    random_seed: int,
    use_data_type: str,
    enable_downsample: bool,
    downsample_factor: int,
    oh_data_path: str = ""
) -> tuple:
    """
    加载并划分多个鲁棒性实验数据类别，合并训练集和测试集
    
    Args:
        data_path: 数据路径
        robustness_data_categories: 鲁棒性实验数据类别列表
        robustness_split_ratio: 鲁棒性实验划分比例
        split_mode: 分割模式
        random_seed: 随机种子
        use_data_type: 数据类型
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        
    Returns:
        (merged_robustness_train_dic, merged_robustness_test_dic_by_subcategory)
        merged_robustness_train_dic: 合并后的鲁棒性实验训练集数据字典
        merged_robustness_test_dic_by_subcategory: 合并后的按子类别组织的测试集数据字典
    """
    import numpy as np
    
    merged_robustness_train_dic = {}
    merged_robustness_test_dic_by_subcategory = {}
    
    print(f"\n开始加载多个鲁棒性实验数据类别: {robustness_data_categories}")
    
    for category in robustness_data_categories:
        print(f"\n处理类别: {category}")
        train_dic, test_dic = load_and_split_robustness_data(
            data_path=data_path,
            robustness_data_category=category,
            robustness_split_ratio=robustness_split_ratio,
            split_mode=split_mode,
            random_seed=random_seed,
            use_data_type=use_data_type,
            enable_downsample=enable_downsample,
            downsample_factor=downsample_factor,
            oh_data_path=oh_data_path
        )
        
        # 合并训练集：使用类别前缀避免冲突
        for subject_id, subject_data in train_dic.items():
            # 为每个subject添加类别前缀
            prefixed_subject_id = f"{category}_{subject_id}"
            merged_robustness_train_dic[prefixed_subject_id] = subject_data
        
        # 合并测试集：使用类别前缀避免冲突
        for subcategory, subcategory_data in test_dic.items():
            # 为每个子类别添加类别前缀
            prefixed_subcategory = f"{category}_{subcategory}"
            merged_robustness_test_dic_by_subcategory[prefixed_subcategory] = subcategory_data
    
    # 统计信息
    train_samples = sum(len(merged_robustness_train_dic[sid]['Data']) for sid in merged_robustness_train_dic.keys())
    test_samples = sum(len(merged_robustness_test_dic_by_subcategory[sc]['Data']) for sc in merged_robustness_test_dic_by_subcategory.keys())
    print(f"\n多个鲁棒性实验数据类别合并完成:")
    print(f"  类别数量: {len(robustness_data_categories)}")
    print(f"  训练集样本数: {train_samples}")
    print(f"  测试集样本数: {test_samples} (按 {len(merged_robustness_test_dic_by_subcategory)} 个子类别组织)")
    
    return merged_robustness_train_dic, merged_robustness_test_dic_by_subcategory


def load_and_split_robustness_data(
    data_path: str,
    robustness_data_category: str,
    robustness_split_ratio: float,
    split_mode: str,
    random_seed: int,
    use_data_type: str,
    enable_downsample: bool,
    downsample_factor: int,
    oh_data_path: str = ""
) -> tuple:
    """
    加载并划分鲁棒性实验数据
    
    Args:
        data_path: 数据路径
        robustness_data_category: 鲁棒性实验数据类别
        robustness_split_ratio: 鲁棒性实验划分比例
        split_mode: 分割模式
        random_seed: 随机种子
        use_data_type: 数据类型
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        
    Returns:
        (robustness_train_dic, robustness_test_dic_by_subcategory)
        robustness_train_dic: 鲁棒性实验训练集数据字典（用于合并到主训练集）
        robustness_test_dic_by_subcategory: 按子类别组织的测试集数据字典
    """
    import random
    import numpy as np
    from pathlib import Path
    
    # 设置随机种子
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
    
    # 加载鲁棒性实验数据
    print(f"\n加载鲁棒性实验数据 (类别: {robustness_data_category})...")
    
    # 特殊处理OH数据集
    if robustness_data_category == "OH":
        if not oh_data_path:
            oh_data_path = "/tmp/ramdisk/oh_robustness_data.pkl"
        
        import pickle
        import os
        if not os.path.exists(oh_data_path):
            raise FileNotFoundError(f"OH数据集文件不存在: {oh_data_path}")
        
        print(f"从 {oh_data_path} 加载OH数据集...")
        with open(oh_data_path, 'rb') as f:
            robustness_data_dic = pickle.load(f)
        
        # 验证数据格式
        if not isinstance(robustness_data_dic, dict):
            raise ValueError("OH数据集格式错误：应该是字典格式")
        
        # 检查数据格式是否正确（应该包含subcategories）
        for subject_id in robustness_data_dic.keys():
            if 'subcategories' not in robustness_data_dic[subject_id]:
                raise ValueError(f"OH数据集格式错误：subject {subject_id} 缺少 'subcategories' 字段")
        
        print(f"成功加载OH数据集，包含 {len(robustness_data_dic)} 个subject")
    
    elif data_path.endswith('.npz'):
        from dataset import load_data_from_npz
        robustness_data_dic = load_data_from_npz(
            data_path, 
            data_category=robustness_data_category, 
            use_data_type=use_data_type
        )
    elif data_path.endswith('.pkl'):
        import pickle
        with open(data_path, 'rb') as f:
            raw_data = pickle.load(f)
        
        # 检查是否是原始结构
        is_raw_structure = False
        if isinstance(raw_data, dict) and len(raw_data) > 0:
            first_subject = list(raw_data.values())[0]
            if isinstance(first_subject, dict) and 'default' in first_subject:
                is_raw_structure = True
        
        if is_raw_structure:
            # 提取鲁棒性实验数据
            robustness_data_dic = _extract_data_from_all_data_dic(
                raw_data, robustness_data_category, use_data_type
            )
        else:
            raise ValueError("pkl文件格式不支持鲁棒性实验数据提取")
    else:
        raise ValueError(f"不支持的数据文件格式: {data_path}")
    
    # 应用降采样（如果启用）
    if enable_downsample and downsample_factor > 1:
        from dataset import apply_downsample_to_data_dict
        robustness_data_dic = apply_downsample_to_data_dict(robustness_data_dic, downsample_factor)
    
    # 检查是否有子类别数据
    has_subcategories = any('subcategories' in robustness_data_dic[sid] for sid in robustness_data_dic.keys())
    if not has_subcategories:
        print(f"警告: 鲁棒性实验数据类别 {robustness_data_category} 没有子类别数据")
        return {}, {}
    
    # 划分数据：训练集和测试集（按子类别）
    robustness_train_dic = {}
    robustness_test_dic_by_subcategory = {}
    
    # 获取所有子类别
    all_subcategories = set()
    for subject_id in robustness_data_dic.keys():
        if 'subcategories' in robustness_data_dic[subject_id]:
            all_subcategories.update(robustness_data_dic[subject_id]['subcategories'].keys())
    
    print(f"找到 {len(all_subcategories)} 个子类别: {sorted(all_subcategories)}")
    print(f"划分比例: {robustness_split_ratio} (训练集比例)")
    
    # 按split_mode进行划分
    if split_mode == 'by_subject':
        # 按subject划分：先收集每个人的所有数据，然后决定这个人是否进入训练集
        subject_list = list(robustness_data_dic.keys())
        random.shuffle(subject_list)
        split_idx = int(len(subject_list) * robustness_split_ratio)
        train_subjects = set(subject_list[:split_idx])
        test_subjects = set(subject_list[split_idx:])
        
        # 打印测试集subject名称
        test_subjects_sorted = sorted(list(test_subjects))
        print(f"    测试集包含 {len(test_subjects_sorted)} 个subject:")
        print(f"    测试集subjects: {', '.join(test_subjects_sorted)}")
        
        # 遍历每个subject和子类别，进行划分
        for subject_id in robustness_data_dic.keys():
            if 'subcategories' not in robustness_data_dic[subject_id]:
                continue
            
            # 决定这个subject属于训练集还是测试集
            is_train_subject = subject_id in train_subjects
            
            for subcategory, subcategory_data in robustness_data_dic[subject_id]['subcategories'].items():
                data = subcategory_data['Data']  # (n, channels, length)
                labels = subcategory_data['GT']  # (n, 2)
                
                # 归一化数据
                data = norm(data)
                
                if robustness_split_ratio == 0.0:
                    # 全部作为测试集
                    if subcategory not in robustness_test_dic_by_subcategory:
                        robustness_test_dic_by_subcategory[subcategory] = {
                            'Data': [],
                            'GT': []
                        }
                    robustness_test_dic_by_subcategory[subcategory]['Data'].append(data)
                    robustness_test_dic_by_subcategory[subcategory]['GT'].append(labels)
                elif robustness_split_ratio == 1.0:
                    # 全部作为训练集
                    if subject_id not in robustness_train_dic:
                        robustness_train_dic[subject_id] = {
                            'Data': [],
                            'GT': []
                        }
                    robustness_train_dic[subject_id]['Data'].append(data)
                    robustness_train_dic[subject_id]['GT'].append(labels)
                else:
                    # 根据subject的划分结果决定
                    if is_train_subject:
                        # 这个subject的所有数据进入训练集
                        if subject_id not in robustness_train_dic:
                            robustness_train_dic[subject_id] = {
                                'Data': [],
                                'GT': []
                            }
                        robustness_train_dic[subject_id]['Data'].append(data)
                        robustness_train_dic[subject_id]['GT'].append(labels)
                    else:
                        # 这个subject的所有数据进入测试集（按子类别组织）
                        if subcategory not in robustness_test_dic_by_subcategory:
                            robustness_test_dic_by_subcategory[subcategory] = {
                                'Data': [],
                                'GT': []
                            }
                        robustness_test_dic_by_subcategory[subcategory]['Data'].append(data)
                        robustness_test_dic_by_subcategory[subcategory]['GT'].append(labels)
    else:
        # 全局划分：对每个人的每个子类别数据都按照比例划分
        for subject_id in robustness_data_dic.keys():
            if 'subcategories' not in robustness_data_dic[subject_id]:
                continue
            
            for subcategory, subcategory_data in robustness_data_dic[subject_id]['subcategories'].items():
                data = subcategory_data['Data']  # (n, channels, length)
                labels = subcategory_data['GT']  # (n, 2)
                
                # 归一化数据
                data = norm(data)
                
                n_samples = len(data)
                
                if robustness_split_ratio == 0.0:
                    # 全部作为测试集
                    if subcategory not in robustness_test_dic_by_subcategory:
                        robustness_test_dic_by_subcategory[subcategory] = {
                            'Data': [],
                            'GT': []
                        }
                    robustness_test_dic_by_subcategory[subcategory]['Data'].append(data)
                    robustness_test_dic_by_subcategory[subcategory]['GT'].append(labels)
                elif robustness_split_ratio == 1.0:
                    # 全部作为训练集
                    if subject_id not in robustness_train_dic:
                        robustness_train_dic[subject_id] = {
                            'Data': [],
                            'GT': []
                        }
                    robustness_train_dic[subject_id]['Data'].append(data)
                    robustness_train_dic[subject_id]['GT'].append(labels)
                else:
                    # 全局划分：打乱后按比例划分
                    indices = np.arange(n_samples)
                    np.random.shuffle(indices)
                    
                    split_idx = int(n_samples * robustness_split_ratio)
                    
                    # 训练集
                    if subject_id not in robustness_train_dic:
                        robustness_train_dic[subject_id] = {
                            'Data': [],
                            'GT': []
                        }
                    robustness_train_dic[subject_id]['Data'].append(data[indices[:split_idx]])
                    robustness_train_dic[subject_id]['GT'].append(labels[indices[:split_idx]])
                    
                    # 测试集
                    if subcategory not in robustness_test_dic_by_subcategory:
                        robustness_test_dic_by_subcategory[subcategory] = {
                            'Data': [],
                            'GT': []
                        }
                    robustness_test_dic_by_subcategory[subcategory]['Data'].append(data[indices[split_idx:]])
                    robustness_test_dic_by_subcategory[subcategory]['GT'].append(labels[indices[split_idx:]])
    
    # 合并训练集数据
    for subject_id in robustness_train_dic.keys():
        if len(robustness_train_dic[subject_id]['Data']) > 0:
            robustness_train_dic[subject_id]['Data'] = np.concatenate(robustness_train_dic[subject_id]['Data'], axis=0)
            robustness_train_dic[subject_id]['GT'] = np.concatenate(robustness_train_dic[subject_id]['GT'], axis=0)
    
    # 合并测试集数据（按子类别）
    for subcategory in robustness_test_dic_by_subcategory.keys():
        if len(robustness_test_dic_by_subcategory[subcategory]['Data']) > 0:
            robustness_test_dic_by_subcategory[subcategory]['Data'] = np.concatenate(
                robustness_test_dic_by_subcategory[subcategory]['Data'], axis=0
            )
            robustness_test_dic_by_subcategory[subcategory]['GT'] = np.concatenate(
                robustness_test_dic_by_subcategory[subcategory]['GT'], axis=0
            )
    
    # 统计信息
    train_samples = sum(len(robustness_train_dic[sid]['Data']) for sid in robustness_train_dic.keys())
    test_samples = sum(len(robustness_test_dic_by_subcategory[sc]['Data']) for sc in robustness_test_dic_by_subcategory.keys())
    print(f"鲁棒性实验数据划分完成:")
    print(f"  训练集样本数: {train_samples}")
    print(f"  测试集样本数: {test_samples} (按 {len(robustness_test_dic_by_subcategory)} 个子类别组织)")
    
    return robustness_train_dic, robustness_test_dic_by_subcategory


def evaluate_robustness_test_sets(
    model: nn.Module,
    robustness_test_dic_by_subcategory: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    sbp_mean: float,
    sbp_std: float,
    dbp_mean: float,
    dbp_std: float,
    robustness_data_category: str
):
    """
    评估鲁棒性实验测试集（按子类别）
    
    Args:
        model: 训练好的模型
        robustness_test_dic_by_subcategory: 按子类别组织的测试集数据字典
        device: 设备
        batch_size: 批次大小
        num_workers: 工作进程数
        sbp_mean: SBP均值
        sbp_std: SBP标准差
        dbp_mean: DBP均值
        dbp_std: DBP标准差
        robustness_data_category: 鲁棒性实验数据类别
    """
    print("\n" + "=" * 80)
    print(f"开始评估鲁棒性实验测试集 (类别: {robustness_data_category})")
    print("=" * 80)
    
    all_results = []
    
    for subcategory in sorted(robustness_test_dic_by_subcategory.keys()):
        print(f"\n{'='*80}")
        print(f"评估子类别: {subcategory}")
        print(f"{'='*80}")
        
        subcategory_data = robustness_test_dic_by_subcategory[subcategory]['Data']
        subcategory_labels = robustness_test_dic_by_subcategory[subcategory]['GT']
        
        if len(subcategory_data) == 0:
            print(f"警告: 子类别 {subcategory} 没有测试数据，跳过")
            continue
        
        # 创建数据集
        subcategory_dataset = _WaveDatasetFromArrays(
            subcategory_data, subcategory_labels,
            np.array([f"subcategory_{subcategory}"] * len(subcategory_data)),
            transform=None
        )
        
        # 创建数据加载器
        subcategory_loader = DataLoader(
            subcategory_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if device.type == 'cuda' else False
        )
        
        print(f"样本数: {len(subcategory_dataset)}")
        
        # 评估
        subcategory_metrics = evaluate_test_set(
            model, subcategory_loader, device,
            sbp_mean=sbp_mean, sbp_std=sbp_std,
            dbp_mean=dbp_mean, dbp_std=dbp_std
        )
        
        # 计算误差分布
        error_stats = calculate_error_distribution(
            model, subcategory_loader, device,
            sbp_mean=sbp_mean, sbp_std=sbp_std,
            dbp_mean=dbp_mean, dbp_std=dbp_std
        )
        
        # 打印结果
        print(f"\n子类别 {subcategory} 评估结果:")
        print(f"  SBP - MAE: {subcategory_metrics['sbp_mae']:.4f} mmHg, ME: {subcategory_metrics['sbp_me']:.4f} mmHg, STD: {subcategory_metrics['sbp_std']:.4f} mmHg")
        print(f"  DBP - MAE: {subcategory_metrics['dbp_mae']:.4f} mmHg, ME: {subcategory_metrics['dbp_me']:.4f} mmHg, STD: {subcategory_metrics['dbp_std']:.4f} mmHg")
        print(f"  SBP误差 < 5 mmHg: {error_stats['sbp_lt_5']:.2f}%, < 10 mmHg: {error_stats['sbp_lt_10']:.2f}%, < 15 mmHg: {error_stats['sbp_lt_15']:.2f}%")
        print(f"  DBP误差 < 5 mmHg: {error_stats['dbp_lt_5']:.2f}%, < 10 mmHg: {error_stats['dbp_lt_10']:.2f}%, < 15 mmHg: {error_stats['dbp_lt_15']:.2f}%")
        
        all_results.append({
            'subcategory': subcategory,
            'metrics': subcategory_metrics,
            'error_stats': error_stats
        })
    
    # 打印汇总结果
    print("\n" + "=" * 80)
    print("鲁棒性实验测试集评估汇总")
    print("=" * 80)
    print(f"数据类别: {robustness_data_category}")
    print(f"子类别数量: {len(all_results)}")
    print("\n各子类别结果:")
    print(f"{'子类别':<20} {'SBP MAE':<12} {'DBP MAE':<12} {'样本数':<10}")
    print("-" * 60)
    for result in all_results:
        print(f"{result['subcategory']:<20} {result['metrics']['sbp_mae']:<12.4f} {result['metrics']['dbp_mae']:<12.4f} {result['metrics']['total_samples']:<10}")
    print("=" * 80)


def visualize_bin_centers_and_embeddings(
    criterion: nn.Module,
    model: nn.Module,
    val_loader: DataLoader,
    output_dir: str,
    timestamp: str,
    device: torch.device,
    sbp_mean: float,
    sbp_std: float,
    dbp_mean: float,
    dbp_std: float,
    train_loader: Optional[DataLoader] = None,
    test_loader: Optional[DataLoader] = None,
):
    """
    使用 t-SNE 可视化 bin embeddings（SBP 和 DBP）。
    仅依赖于 BinContrastiveLDSLoss 中的可训练 bin 向量，不遍历数据以避免额外开销。
    """
    # 延迟导入，避免在未使用时引入依赖
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("警告: 未安装 scikit-learn，跳过 t-SNE 可视化。")
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("警告: 未安装 matplotlib，跳过 t-SNE 可视化。")
        return

    # 仅对 BinContrastiveLDSLoss 生效
    try:
        from utils.losses import BinContrastiveLDSLoss
    except Exception:
        print("警告: 无法导入 BinContrastiveLDSLoss，跳过 t-SNE 可视化。")
        return

    if not isinstance(criterion, BinContrastiveLDSLoss):
        print("当前损失函数不是 BinContrastiveLDSLoss，跳过 t-SNE 可视化。")
        return

    os.makedirs(output_dir, exist_ok=True)

    def _tsne_and_plot(embeddings: torch.Tensor, centers: torch.Tensor, title: str, filename: str):
        # 将数据移到 CPU
        emb_np = embeddings.detach().cpu().numpy()
        centers_np = centers.detach().cpu().numpy()

        # t-SNE 参数：perplexity 需小于样本数
        perplexity = max(5, min(30, len(centers_np) - 1))
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="random",
            learning_rate="auto",
            random_state=42,
        )
        emb_2d = tsne.fit_transform(emb_np)

        plt.figure(figsize=(6, 5))
        scatter = plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=centers_np, cmap="viridis")
        plt.colorbar(scatter, label="Bin Center")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"t-SNE 可视化已保存: {filename}")

    # SBP / DBP embeddings 可视化
    sbp_path = os.path.join(output_dir, f"tsne_bin_embeddings_sbp_{timestamp}.png")
    dbp_path = os.path.join(output_dir, f"tsne_bin_embeddings_dbp_{timestamp}.png")

    _tsne_and_plot(criterion.bin_embeddings_sbp, criterion.sbp_bin_centers, "SBP Bin Embeddings (t-SNE)", sbp_path)
    _tsne_and_plot(criterion.bin_embeddings_dbp, criterion.dbp_bin_centers, "DBP Bin Embeddings (t-SNE)", dbp_path)


def _train_single_fold(
    train_data_dic: Dict[str, Dict[str, np.ndarray]],
    test_data_dic: Dict[str, Dict[str, np.ndarray]],
    fold_idx: int,
    test_subject: str,
    config: Dict,
    backbone_name: str,
    backbone_config: Dict,
    output_dir: Path,
    timestamp: str,
    device_obj: torch.device,
    **kwargs
) -> Dict:
    """
    单次留一法循环的训练函数
    
    Args:
        train_data_dic: 训练集数据字典
        test_data_dic: 测试集数据字典
        fold_idx: 当前循环索引
        test_subject: 当前测试subject
        config: 配置字典
        backbone_name: backbone名称
        backbone_config: backbone配置
        output_dir: 输出目录
        timestamp: 时间戳
        device_obj: 设备对象
        **kwargs: 其他训练参数
        
    Returns:
        包含测试指标的字典
    """
    from utils.train_flow import train_contrastive_phase, setup_encoder_freeze_state, should_freeze_encoder, _create_optimizer_for_freeze_state
    from utils.config_utils import get_model_loader
    from utils.checkpoint_utils import load_contrastive_weights
    from utils.scheduler_utils import create_scheduler_from_config, step_scheduler
    from utils.training_utils import train_epoch, train_downstream_epoch
    from utils.evaluation_utils import validate, evaluate_test_set, evaluate_test_set_with_mixup
    
    # 提取参数
    use_contrastive = kwargs.get('use_contrastive', False)
    use_data_type = kwargs.get('use_data_type', 'Data')
    enable_downsample = kwargs.get('enable_downsample', False)
    downsample_factor = kwargs.get('downsample_factor', 4)
    aug_config = kwargs.get('aug_config', {})
    random_seed = kwargs.get('random_seed', 20)
    batch_size = kwargs.get('batch_size', 128)
    num_workers = kwargs.get('num_workers', 0)
    epochs = kwargs.get('epochs', 100)
    learning_rate = kwargs.get('learning_rate', 0.01)
    loss_type = kwargs.get('loss_type', 'mse')
    loss_beta = kwargs.get('loss_beta', 1.0)
    lds_weights_path = kwargs.get('lds_weights_path', None)
    num_bins = kwargs.get('num_bins', 50)
    sbp_range = kwargs.get('sbp_range', (80.0, 150.0))
    dbp_range = kwargs.get('dbp_range', (40.0, 100.0))
    bin_temperature = kwargs.get('bin_temperature', 0.1)
    contrastive_weight = kwargs.get('contrastive_weight', 1.0)
    bin_lds_weight = kwargs.get('bin_lds_weight', 1.0)
    separation_weight = kwargs.get('separation_weight', 0.5)
    partial_order_weight = kwargs.get('partial_order_weight', 0.3)
    bin_margin = kwargs.get('bin_margin', 1.0)
    use_weighted_bp_loss = kwargs.get('use_weighted_bp_loss', False)
    sbp_high_threshold = kwargs.get('sbp_high_threshold', 140.0)
    sbp_low_threshold = kwargs.get('sbp_low_threshold', 90.0)
    dbp_high_threshold = kwargs.get('dbp_high_threshold', 90.0)
    dbp_low_threshold = kwargs.get('dbp_low_threshold', 60.0)
    weight_high = kwargs.get('weight_high', 2.0)
    weight_low = kwargs.get('weight_low', 2.0)
    contrastive_loss_type = kwargs.get('contrastive_loss_type', 'nt_xent')
    contrastive_temperature = kwargs.get('contrastive_temperature', 0.07)
    contrastive_margin = kwargs.get('contrastive_margin', 1.0)
    contrastive_epochs = kwargs.get('contrastive_epochs', 50)
    contrastive_learning_rate = kwargs.get('contrastive_learning_rate', learning_rate)
    pairs_per_sample = kwargs.get('pairs_per_sample', 1)
    freeze_encoder = kwargs.get('freeze_encoder', True)
    freeze_threshold_sbp_mae = kwargs.get('freeze_threshold_sbp_mae', None)
    freeze_threshold_dbp_mae = kwargs.get('freeze_threshold_dbp_mae', None)
    unfreeze_learning_rate = kwargs.get('unfreeze_learning_rate', None)
    use_pretrained_contrastive = kwargs.get('use_pretrained_contrastive', False)
    pretrained_contrastive_path = kwargs.get('pretrained_contrastive_path', None)
    contrastive_weights_dir = kwargs.get('contrastive_weights_dir', 'contrastive_weights')
    contrastive_scheduler_factor = kwargs.get('contrastive_scheduler_factor', 0.5)
    downstream_scheduler_factor = kwargs.get('downstream_scheduler_factor', 0.5)
    rnc_use_sbp = kwargs.get('rnc_use_sbp', True)
    rnc_use_dbp = kwargs.get('rnc_use_dbp', True)
    rnc_weight_mode = kwargs.get('rnc_weight_mode', 'inverse_rank')
    rnc_positive_selection_mode = kwargs.get('rnc_positive_selection_mode', 'top_k')
    rnc_positive_ratio = kwargs.get('rnc_positive_ratio', 0.5)
    scheduler_config = kwargs.get('scheduler_config', {})
    sbp_mean = kwargs.get('sbp_mean', 100.0)
    sbp_std = kwargs.get('sbp_std', 50.0)
    dbp_mean = kwargs.get('dbp_mean', 70.0)
    dbp_std = kwargs.get('dbp_std', 5.0)
    test_mixup_enable = kwargs.get('test_mixup_enable', False)
    test_mixup_multiplier = kwargs.get('test_mixup_multiplier', 3)
    test_mixup_alpha = kwargs.get('test_mixup_alpha', 0.4)
    use_best_model_for_evaluation = kwargs.get('use_best_model_for_evaluation', True)
    input_channels = kwargs.get('input_channels', None)
    base_channels = kwargs.get('base_channels', None)
    
    # 根据是否使用对比学习创建不同的数据集和数据加载器
    # 在留一法模式下，对比学习和下游任务都使用相同的留一法数据分割：
    # - 训练集：train_data_dic（除了当前测试subject之外的所有subject）
    # - 测试集：test_data_dic（当前测试subject）
    if use_contrastive:
        # 对比学习模式：使用ContrastiveDataset创建训练集（用于对比学习阶段）
        # 注意：split_ratio=1.0 表示数据已经分割好，直接使用传入的数据字典
        train_contrastive_dataset = ContrastiveDataset(
            train_data_dic,  # 使用留一法的训练集
            split='train',
            split_ratio=1.0,  # 数据已经分割好
            split_mode='by_subject',
            random_seed=random_seed,
            transform=None,
            pairs_per_sample=pairs_per_sample
        )
        train_loader = DataLoader(
            train_contrastive_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True if device_obj.type == 'cuda' else False
        )
        # 测试集用于下游任务评估，使用标准数据集（留一法的测试集）
        test_dataset = _WaveDatasetFromData(test_data_dic, transform=None)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if device_obj.type == 'cuda' else False
        )
    else:
        # 标准模式：使用_WaveDatasetFromData
        train_dataset = _WaveDatasetFromData(train_data_dic, transform=None)
        test_dataset = _WaveDatasetFromData(test_data_dic, transform=None)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True if device_obj.type == 'cuda' else False
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if device_obj.type == 'cuda' else False
        )
    
    # 调整signal_length（如果需要）
    original_signal_length = 800
    if enable_downsample and downsample_factor > 1:
        adjusted_signal_length = original_signal_length // downsample_factor
        backbone_config['signal_length'] = adjusted_signal_length
    elif 'signal_length' not in backbone_config:
        backbone_config['signal_length'] = original_signal_length
    
    # 创建模型
    model_loader = get_model_loader(backbone_name)
    model = model_loader(backbone_config, device=device_obj)
    
    # 获取模型信息
    model_info = model.get_model_info()
    
    # 获取encoder维度（用于bin-based损失）
    encoder_dim = None
    if loss_type == 'bin_contrastive_lds':
        if 'final_channels' in model_info:
            encoder_dim = model_info['final_channels']
        elif 'feature_dim' in model_info:
            encoder_dim = model_info['feature_dim']
        elif 'd_model' in model_info:
            encoder_dim = model_info['d_model']
        else:
            encoder_dim = backbone_config.get('base_channels') or backbone_config.get('d_model')
        if encoder_dim is None:
            raise ValueError("无法确定encoder维度")
    
    # 创建损失函数
    from utils.losses import get_loss_function
    criterion = get_loss_function(
        loss_type,
        beta=loss_beta,
        use_weighted_bp_loss=use_weighted_bp_loss or (loss_type == 'weighted_bp'),
        sbp_high_threshold=sbp_high_threshold,
        sbp_low_threshold=sbp_low_threshold,
        dbp_high_threshold=dbp_high_threshold,
        dbp_low_threshold=dbp_low_threshold,
        weight_high=weight_high,
        weight_low=weight_low,
        sbp_mean=sbp_mean,
        sbp_std=sbp_std,
        dbp_mean=dbp_mean,
        dbp_std=dbp_std,
        lds_weights_path=lds_weights_path,
        device=str(device_obj),
        encoder_dim=encoder_dim,
        num_bins=num_bins,
        sbp_range=sbp_range,
        dbp_range=dbp_range,
        temperature=bin_temperature,
        contrastive_weight=contrastive_weight,
        lds_weight=bin_lds_weight,
        separation_weight=separation_weight,
        partial_order_weight=partial_order_weight,
        margin=bin_margin
    )
    
    # 创建优化器
    if loss_type == 'bin_contrastive_lds':
        optimizer = optim.Adam(
            list(model.parameters()) + list(criterion.parameters()),
            lr=learning_rate
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 训练循环（简化版，复用原有逻辑）
    best_val_loss = float('inf')
    train_history = []
    val_history = []
    
    if use_contrastive:
        # 对比学习模式
        input_channels = input_channels or backbone_config.get('input_channels')
        base_channels = base_channels or backbone_config.get('base_channels')
        
        # 对比学习阶段
        if use_pretrained_contrastive:
            if load_contrastive_weights(
                model, output_dir, backbone_name, input_channels, base_channels,
                contrastive_weights_dir, enable_downsample, downsample_factor, device_obj,
                pretrained_path=pretrained_contrastive_path
            ):
                contrastive_train_history = []
            else:
                # 需要训练对比学习
                contrastive_train_history = train_contrastive_phase(
                    model=model,
                    train_loader=train_loader,
                    device=device_obj,
                    contrastive_epochs=contrastive_epochs,
                    contrastive_loss_type=contrastive_loss_type,
                    contrastive_temperature=contrastive_temperature,
                    contrastive_margin=contrastive_margin,
                    contrastive_learning_rate=contrastive_learning_rate,
                    contrastive_scheduler_factor=contrastive_scheduler_factor,
                    output_dir=output_dir,
                    backbone_name=backbone_name,
                    input_channels=input_channels,
                    base_channels=base_channels,
                    contrastive_weights_dir=contrastive_weights_dir,
                    use_pretrained_contrastive=False,
                    pretrained_contrastive_path=None,
                    enable_downsample=enable_downsample,
                    downsample_factor=downsample_factor,
                    scheduler_config=scheduler_config,
                    sbp_mean=sbp_mean,
                    sbp_std=sbp_std,
                    dbp_mean=dbp_mean,
                    dbp_std=dbp_std,
                    rnc_use_sbp=rnc_use_sbp,
                    rnc_use_dbp=rnc_use_dbp,
                    rnc_weight_mode=rnc_weight_mode,
                    rnc_positive_selection_mode=rnc_positive_selection_mode,
                    rnc_positive_ratio=rnc_positive_ratio
                )
        else:
            contrastive_train_history = train_contrastive_phase(
                model=model,
                train_loader=train_loader,
                device=device_obj,
                contrastive_epochs=contrastive_epochs,
                contrastive_loss_type=contrastive_loss_type,
                contrastive_temperature=contrastive_temperature,
                contrastive_margin=contrastive_margin,
                contrastive_learning_rate=contrastive_learning_rate,
                contrastive_scheduler_factor=contrastive_scheduler_factor,
                output_dir=output_dir,
                backbone_name=backbone_name,
                input_channels=input_channels,
                base_channels=base_channels,
                contrastive_weights_dir=contrastive_weights_dir,
                use_pretrained_contrastive=False,
                pretrained_contrastive_path=None,
                enable_downsample=enable_downsample,
                downsample_factor=downsample_factor,
                scheduler_config=scheduler_config,
                sbp_mean=sbp_mean,
                sbp_std=sbp_std,
                dbp_mean=dbp_mean,
                dbp_std=dbp_std,
                rnc_use_sbp=rnc_use_sbp,
                rnc_use_dbp=rnc_use_dbp,
                rnc_weight_mode=rnc_weight_mode,
                rnc_positive_selection_mode=rnc_positive_selection_mode,
                rnc_positive_ratio=rnc_positive_ratio
            )
        

        # 下游任务：需要创建标准的数据加载器（用于下游任务训练）
        # 使用留一法的训练集（与对比学习阶段相同的数据分割）
        train_dataset_standard = _WaveDatasetFromData(train_data_dic, transform=None)
        train_loader_standard = DataLoader(
            train_dataset_standard,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True if device_obj.type == 'cuda' else False
        )
        # test_loader 已经在上面创建好了，使用留一法的测试集
        
        encoder_ever_unfrozen = False
        initial_freeze_state, downstream_optimizer, _ = setup_encoder_freeze_state(
            model=model,
            freeze_encoder=freeze_encoder,
            freeze_threshold_sbp_mae=freeze_threshold_sbp_mae,
            freeze_threshold_dbp_mae=freeze_threshold_dbp_mae,
            learning_rate=learning_rate,
            unfreeze_learning_rate=unfreeze_learning_rate,
            epochs=epochs
        )
        current_encoder_frozen = initial_freeze_state
        
        downstream_scheduler = create_scheduler_from_config(
            optimizer=downstream_optimizer,
            scheduler_config=scheduler_config,
            epochs=epochs,
            phase="downstream"
        )
        
        for epoch in range(epochs):
            if hasattr(model, 'set_fds_epoch'):
                model.set_fds_epoch(epoch + 1)
            
            train_metrics = train_downstream_epoch(
                model, train_loader_standard, criterion, downstream_optimizer,
                device_obj, epoch+1, freeze_encoder=current_encoder_frozen,
                sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std,
                batch_augmentation=aug_config,
                scheduler=downstream_scheduler
            )
            
            val_metrics = validate(
                model, test_loader, criterion, device_obj,
                sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            
            if not freeze_encoder and freeze_threshold_sbp_mae is not None and freeze_threshold_dbp_mae is not None:
                new_freeze_state = should_freeze_encoder(
                    freeze_encoder=freeze_encoder,
                    sbp_mae=val_metrics['sbp_mae'],
                    dbp_mae=val_metrics['dbp_mae'],
                    freeze_threshold_sbp_mae=freeze_threshold_sbp_mae,
                    freeze_threshold_dbp_mae=freeze_threshold_dbp_mae,
                    encoder_ever_unfrozen=encoder_ever_unfrozen
                )
                if new_freeze_state != current_encoder_frozen:
                    current_lr = downstream_optimizer.param_groups[0]['lr']
                    if not new_freeze_state:
                        encoder_ever_unfrozen = True
                    downstream_optimizer = _create_optimizer_for_freeze_state(
                        model, new_freeze_state, current_lr, unfreeze_learning_rate if not new_freeze_state else None
                    )
                    downstream_scheduler = create_scheduler_from_config(
                        optimizer=downstream_optimizer,
                        scheduler_config=scheduler_config,
                        epochs=epochs,
                        phase="downstream"
                    )
                    current_encoder_frozen = new_freeze_state
            
            if downstream_scheduler is not None and isinstance(downstream_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                step_scheduler(downstream_scheduler, val_metrics['loss'])
            
            train_history.append(train_metrics)
            val_history.append(val_metrics)
            
            is_best = val_metrics['loss'] < best_val_loss
            if is_best:
                best_val_loss = val_metrics['loss']
    else:
        # 经典学习模式
        scheduler = create_scheduler_from_config(
            optimizer=optimizer,
            scheduler_config=scheduler_config,
            epochs=epochs,
            phase="default"
        )
        
        for epoch in range(epochs):
            if hasattr(model, 'set_fds_epoch'):
                model.set_fds_epoch(epoch + 1)
            
            train_metrics = train_epoch(
                model, train_loader, criterion, optimizer, device_obj, epoch+1,
                sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std,
                batch_augmentation=aug_config,
                scheduler=scheduler
            )
            
            val_metrics = validate(
                model, test_loader, criterion, device_obj,
                sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            
            if scheduler is not None and isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                step_scheduler(scheduler, val_metrics['loss'])
            
            train_history.append(train_metrics)
            val_history.append(val_metrics)
            
            is_best = val_metrics['loss'] < best_val_loss
            if is_best:
                best_val_loss = val_metrics['loss']
    
    # 加载最佳模型进行评估
    if use_best_model_for_evaluation:
        best_epoch_idx = min(range(len(val_history)), key=lambda i: val_history[i]['loss'])
        # 重新训练以获取最佳模型（简化处理，实际应该保存checkpoint）
        # 这里为了简化，直接使用最后一个epoch的模型
    
    # 评估测试集
    if test_mixup_enable:
        test_metrics = evaluate_test_set_with_mixup(
            model, test_loader, device_obj,
            sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std,
            mixup_alpha=test_mixup_alpha, mixup_multiplier=test_mixup_multiplier
        )
    else:
        test_metrics = evaluate_test_set(
            model, test_loader, device_obj,
            sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std
        )
    
    return {
        'test_metrics': test_metrics,
        'train_history': train_history,
        'val_history': val_history
    }


def train(
    data_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    split_ratio: Optional[float] = None,
    split_mode: Optional[str] = None,
    input_channels: Optional[int] = None,
    hidden_size: Optional[int] = None,
    num_layers: Optional[int] = None,
    dropout: Optional[float] = None,
    bidirectional: Optional[bool] = None,
    fc_hidden_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    random_seed: Optional[int] = None,
    device: Optional[str] = None,
    resume_from: Optional[str] = None,
    config_path: Optional[str] = None
):
    """
    主训练函数
    
    Args:
        data_path: 数据文件夹路径
        output_dir: 输出目录
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        split_ratio: 训练集比例
        split_mode: 分割模式 ('by_subject' 或 'global')
        input_channels: 输入通道数
        hidden_size: LSTM隐藏层大小
        num_layers: LSTM层数
        dropout: Dropout概率
        bidirectional: 是否使用双向LSTM
        fc_hidden_size: 全连接层隐藏层大小
        num_workers: DataLoader工作进程数
        random_seed: 随机种子
        device: 设备 ('cpu' 或 'cuda')
        resume_from: 从检查点恢复训练的路径
    """
    # 设置日志记录器（在加载配置之前，以便记录所有输出）
    # 使用项目根目录下的logs文件夹
    logger = setup_logger(output_dir=None)
    
    try:
        # 从配置文件加载参数
        print("从配置文件加载参数...")
        config = load_config(config_path)
        
        # 从配置文件获取参数
        data_path = config['data']['data_path']
        output_dir = config['data']['output_dir']
        split_ratio = config['data']['split_ratio']
        split_mode = config['data']['split_mode']
        random_seed = config['data']['random_seed']
        # One-shot模式配置
        one_shot_num = config['data'].get('one_shot_num', 1)
        use_data_type = config['data'].get('data_type', 'Data')  # 数据类型：'Data' 或 'Channel'
        # 降采样配置（需要在鲁棒性实验之前定义）
        enable_downsample = config['data'].get('enable_downsample', False)
        downsample_factor = config['data'].get('downsample_factor', 4)
        
        # 扩充数据集配置
        exclude_data_path = config['data'].get('exclude_data_path', '')
        if exclude_data_path == "":
            exclude_data_path = None
        exclude_split_ratio = config['data'].get('exclude_split_ratio', 1.0)
        
        # 鲁棒性实验配置
        robustness_config = config.get('robustness', {})
        robustness_enable = robustness_config.get('enable', False)
        robustness_data_category = robustness_config.get('data_category', '设备')
        robustness_split_ratio = robustness_config.get('robustness_split_ratio', 0.5)
        oh_data_path = robustness_config.get('oh_data_path', '/tmp/ramdisk/oh_robustness_data.pkl')
        
        # 处理 data_category 可能是字符串或列表的情况
        if isinstance(robustness_data_category, str):
            robustness_data_categories = [robustness_data_category]
        elif isinstance(robustness_data_category, list):
            robustness_data_categories = robustness_data_category
        else:
            raise ValueError(f"robustness.data_category 必须是字符串或字符串列表，当前类型: {type(robustness_data_category)}")
        
        # 如果启用鲁棒性实验，加载和划分鲁棒性实验数据
        robustness_train_dic = {}
        robustness_test_dic_by_subcategory = {}
        if robustness_enable:
            if len(robustness_data_categories) == 1:
                # 单个类别，使用原有函数
                robustness_train_dic, robustness_test_dic_by_subcategory = load_and_split_robustness_data(
                    data_path=data_path,
                    robustness_data_category=robustness_data_categories[0],
                    robustness_split_ratio=robustness_split_ratio,
                    split_mode=split_mode,
                    random_seed=random_seed,
                    use_data_type=use_data_type,
                    enable_downsample=enable_downsample,
                    downsample_factor=downsample_factor,
                    oh_data_path=oh_data_path
                )
            else:
                # 多个类别，使用新的合并函数
                robustness_train_dic, robustness_test_dic_by_subcategory = load_and_split_multiple_robustness_data(
                    data_path=data_path,
                    robustness_data_categories=robustness_data_categories,
                    robustness_split_ratio=robustness_split_ratio,
                    split_mode=split_mode,
                    random_seed=random_seed,
                    use_data_type=use_data_type,
                    enable_downsample=enable_downsample,
                    downsample_factor=downsample_factor,
                    oh_data_path=oh_data_path
                )
            
            # 将鲁棒性实验训练集合并到扩充数据集（通过exclude_train_dic传递）
            # 注意：我们需要修改create_data_loaders以支持额外的robustness_train_dic参数
            # 暂时先保存，稍后在create_data_loaders调用时处理
        
        # 确定主数据集使用的data_category
        # 如果启用鲁棒性实验且robustness.data_category是"时段"或"测量次数"，
        # 则主数据集不加载（为空），只使用鲁棒性实验的训练集数据，防止数据泄露
        main_data_category = config['data'].get('data_category', 'default')
        skip_main_data = False
        # 检查是否有任何类别是"时段"或"测量次数"
        if robustness_enable and any(cat in ['时段', '测量次数'] for cat in robustness_data_categories):
            skip_main_data = True
            print(f"注意：由于鲁棒性实验类别包含 '时段' 或 '测量次数'，主数据集不加载，只使用鲁棒性实验的训练集数据，防止数据泄露")
        
        epochs = config['training']['epochs']
        batch_size = config['training']['batch_size']
        learning_rate = config['training']['learning_rate']
        num_workers = config['training']['num_workers']
        loss_type = config['training'].get('loss', 'mse')  # 默认为mse
        loss_beta = config['training'].get('loss_beta', 1.0)  # Huber损失的beta参数，默认1.0
        
        # LDS损失配置
        lds_weights_path = config['training'].get('lds_weights_path', '')
        if lds_weights_path == "":
            lds_weights_path = None
        
        # Bin-based对比学习+LDS损失配置
        num_bins = config['training'].get('num_bins', 50)
        sbp_range = config['training'].get('sbp_range', [80.0, 150.0])
        if isinstance(sbp_range, list):
            sbp_range = tuple(sbp_range)
        dbp_range = config['training'].get('dbp_range', [40.0, 100.0])
        if isinstance(dbp_range, list):
            dbp_range = tuple(dbp_range)
        bin_temperature = config['training'].get('bin_temperature', 0.1)
        contrastive_weight = config['training'].get('contrastive_weight', 1.0)
        bin_lds_weight = config['training'].get('bin_lds_weight', 1.0)
        separation_weight = config['training'].get('separation_weight', 0.5)
        partial_order_weight = config['training'].get('partial_order_weight', 0.3)
        bin_margin = config['training'].get('bin_margin', 1.0)
        
        # Bin-based对比学习+LDS损失配置
        num_bins = config['training'].get('num_bins', 50)
        sbp_range = config['training'].get('sbp_range', [80.0, 150.0])
        if isinstance(sbp_range, list):
            sbp_range = tuple(sbp_range)
        dbp_range = config['training'].get('dbp_range', [40.0, 100.0])
        if isinstance(dbp_range, list):
            dbp_range = tuple(dbp_range)
        bin_temperature = config['training'].get('bin_temperature', 0.1)
        contrastive_weight = config['training'].get('contrastive_weight', 1.0)
        bin_lds_weight = config['training'].get('bin_lds_weight', 1.0)
        separation_weight = config['training'].get('separation_weight', 0.5)
        partial_order_weight = config['training'].get('partial_order_weight', 0.3)
        bin_margin = config['training'].get('bin_margin', 1.0)

        # 加权血压损失配置
        use_weighted_bp_loss = config['training'].get('use_weighted_bp_loss', False)
        sbp_high_threshold = config['training'].get('sbp_high_threshold', 140.0)
        sbp_low_threshold = config['training'].get('sbp_low_threshold', 90.0)
        dbp_high_threshold = config['training'].get('dbp_high_threshold', 90.0)
        dbp_low_threshold = config['training'].get('dbp_low_threshold', 60.0)
        weight_high = config['training'].get('weight_high', 2.0)
        weight_low = config['training'].get('weight_low', 2.0)
        
        # 对比学习配置
        use_contrastive = config['training'].get('use_contrastive', False)
        contrastive_loss_type = config['training'].get('contrastive_loss', 'nt_xent')  # 'nt_xent', 'triplet', 或 'rnc'
        contrastive_temperature = config['training'].get('contrastive_temperature', 0.07)  # NT-Xent/RNC温度参数
        contrastive_margin = config['training'].get('contrastive_margin', 1.0)  # Triplet Loss margin
        contrastive_epochs = config['training'].get('contrastive_epochs', 50)  # 上游任务训练轮数
        contrastive_learning_rate = config['training'].get('contrastive_learning_rate', learning_rate)  # 对比学习学习率，默认使用learning_rate
        pairs_per_sample = config['training'].get('pairs_per_sample', 1)  # 每个样本生成多少个配对
        freeze_encoder = config['training'].get('freeze_encoder', True)  # 下游任务时是否冻结encoder权重
        # 动态冻结阈值（仅在freeze_encoder=false时有效）
        freeze_threshold_sbp_mae = config['training'].get('freeze_threshold_sbp_mae', None)
        freeze_threshold_dbp_mae = config['training'].get('freeze_threshold_dbp_mae', None)
        # 解冻后的学习率（仅在freeze_encoder=false且使用动态冻结时有效）
        unfreeze_learning_rate = config['training'].get('unfreeze_learning_rate', None)
        use_pretrained_contrastive = config['training'].get('use_pretrained_contrastive', False)  # 是否使用先前的对比学习权重
        pretrained_contrastive_path = config['training'].get('pretrained_contrastive_path', '')  # 指定的对比学习权重路径
        if pretrained_contrastive_path == "":
            pretrained_contrastive_path = None
        contrastive_weights_dir = config['training'].get('contrastive_weights_dir', 'contrastive_weights')  # 对比学习权重目录
        contrastive_scheduler_factor = config['training'].get('contrastive_scheduler_factor', 0.5)  # 上游任务学习率调度器factor（保留以兼容旧配置）
        downstream_scheduler_factor = config['training'].get('downstream_scheduler_factor', 0.5)  # 下游任务学习率调度器factor（保留以兼容旧配置）
        
        # RNC (Rank-N-Contrast) 配置
        rnc_use_sbp = config['training'].get('rnc_use_sbp', True)  # RNC是否使用SBP
        rnc_use_dbp = config['training'].get('rnc_use_dbp', True)  # RNC是否使用DBP
        rnc_weight_mode = config['training'].get('rnc_weight_mode', 'inverse_rank')  # RNC权重模式: 'inverse_rank', 'gaussian', 'linear'
        rnc_positive_selection_mode = config['training'].get('rnc_positive_selection_mode', 'top_k')  # RNC正样本选择模式: 'top_k', 'threshold'
        rnc_positive_ratio = config['training'].get('rnc_positive_ratio', 0.5)  # RNC正样本比例（仅在top_k模式下有效）
        
        # 学习率调度器配置
        scheduler_config = config.get('scheduler', {})
        
        # 血压归一化参数
        sbp_mean = config['training'].get('sbp_mean', 100.0)
        sbp_std = config['training'].get('sbp_std', 50.0)
        dbp_mean = config['training'].get('dbp_mean', 100.0)
        dbp_std = config['training'].get('dbp_std', 50.0)
        
        # 测试时Mixup扩充配置
        test_mixup_config = config.get('test_mixup', {})
        test_mixup_enable = test_mixup_config.get('enable', False)
        test_mixup_multiplier = test_mixup_config.get('multiplier', 3)
        test_mixup_alpha = test_mixup_config.get('alpha', 0.4)
        
        # 处理device和resume_from：空字符串转换为None
        device = config['device'].get('device')
        if device == "":
            device = None
        
        resume_from = config['checkpoint'].get('resume_from')
        if resume_from == "":
            resume_from = None
        
        use_best_model_for_evaluation = config['checkpoint'].get('use_best_model_for_evaluation', True)  # 评估时使用最佳模型还是最后一个epoch的模型
        
        # 获取backbone配置
        backbone_name = config['model']['backbone']
        backbone_config = config['backbone_config']['model']
        
        print(f"使用backbone: {backbone_name}")
        
        # 设置随机种子以确保可复现性
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        # 设置 cuDNN 为确定性模式（可能影响性能，但确保可复现性）
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # 设置 Python 的哈希随机化（如果可用）
        os.environ['PYTHONHASHSEED'] = str(random_seed)
        
        # 获取设备
        device_obj = get_device(device)
        print(f"使用设备: {device_obj}")
    
        # 获取当前时间戳作为标签
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"训练时间戳: {timestamp}")
    
        # 创建输出目录
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建checkpoint保存目录（带时间戳）
        checkpoint_base_dir = output_dir / "model_pkl"
        checkpoint_dir = checkpoint_base_dir / timestamp
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"Checkpoint保存目录: {checkpoint_dir}")
    
        # 保存训练配置
        saved_config = {
            'data_path': data_path,
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'split_ratio': split_ratio,
            'split_mode': split_mode,
            'backbone': backbone_name,
            'backbone_config': backbone_config,  # 保存完整的backbone配置
            'loss': loss_type,
            'loss_beta': loss_beta,
            'random_seed': random_seed,
            'device': str(device_obj)
        }
        
        # 如果使用对比学习，添加对比学习相关配置
        if use_contrastive:
            saved_config['use_contrastive'] = True
            saved_config['contrastive_loss'] = contrastive_loss_type
            saved_config['contrastive_temperature'] = contrastive_temperature
            saved_config['contrastive_margin'] = contrastive_margin
            saved_config['contrastive_epochs'] = contrastive_epochs
            saved_config['contrastive_learning_rate'] = contrastive_learning_rate
            saved_config['pairs_per_sample'] = pairs_per_sample
            saved_config['freeze_encoder'] = freeze_encoder
            saved_config['freeze_threshold_sbp_mae'] = freeze_threshold_sbp_mae
            saved_config['freeze_threshold_dbp_mae'] = freeze_threshold_dbp_mae
            saved_config['unfreeze_learning_rate'] = unfreeze_learning_rate
            saved_config['use_pretrained_contrastive'] = use_pretrained_contrastive
            saved_config['pretrained_contrastive_path'] = pretrained_contrastive_path if pretrained_contrastive_path else ""
            saved_config['contrastive_weights_dir'] = contrastive_weights_dir
            saved_config['contrastive_scheduler_factor'] = contrastive_scheduler_factor
            saved_config['downstream_scheduler_factor'] = downstream_scheduler_factor
        else:
            saved_config['use_contrastive'] = False
    
        # 添加checkpoint相关配置
        saved_config['use_best_model_for_evaluation'] = use_best_model_for_evaluation
    
        # 降采样配置（已在前面定义，这里只是打印信息）
        if enable_downsample:
            print(f"启用降采样: 倍率={downsample_factor}")
            if use_data_type == 'Channel':
                print(f"  输入形状: (480, 800) -> 输出形状: (480, {800 // downsample_factor})")
                print(f"  采样率: 100Hz -> {100 // downsample_factor}Hz")
            else:
                print(f"  输入形状: (1, 800) -> 输出形状: (1, {800 // downsample_factor})")
                print(f"  采样率: 100Hz -> {100 // downsample_factor}Hz")
        
        # 数据增强配置
        aug_config = config.get('data_augmentation', {})
        if aug_config.get('enable_augmentation', False):
            print("\n数据增强配置:")
            print(f"  随机加噪: {'启用' if aug_config.get('noise', {}).get('enable', False) else '禁用'}")
            print(f"  标签随机加噪: {'启用' if aug_config.get('label_noise', {}).get('enable', False) else '禁用'}")
            print(f"  随机剪裁: {'启用' if aug_config.get('crop', {}).get('enable', False) else '禁用'}")
            print(f"  Mixup: {'启用' if aug_config.get('mixup', {}).get('enable', False) else '禁用'}")
            print(f"  CutMix: {'启用' if aug_config.get('cutmix', {}).get('enable', False) else '禁用'}")
        else:
            print("\n数据增强: 禁用")
        
        config_path_saved = output_dir / 'config.json'
        with open(config_path_saved, 'w', encoding='utf-8') as f:
            json.dump(saved_config, f, indent=2, ensure_ascii=False)
        print(f"保存配置到: {config_path_saved}")
    
        # 检查是否是留一法模式或one_shot模式
        if split_mode == 'leave_one_out' or split_mode == 'one_shot':
            # 留一法模式或one_shot模式：循环每个subject作为测试集
            mode_name = "One-Shot" if split_mode == 'one_shot' else "留一法（Leave-One-Out）"
            print("\n" + "=" * 80)
            print(f"使用{mode_name}模式")
            if split_mode == 'one_shot':
                print(f"每个测试subject将 {one_shot_num} 条数据加入训练集")
            print("=" * 80)
            
            # 如果使用对比学习，需要获取模型参数用于检查权重文件和训练
            input_channels = None
            base_channels = None
            if use_contrastive:
                input_channels = backbone_config.get('input_channels')
                base_channels = backbone_config.get('base_channels')
            
            # 加载所有数据以获取subject列表
            print("加载所有数据以获取subject列表...")
            if isinstance(data_path, str):
                if data_path.endswith('.npz'):
                    all_data_dic = load_data_from_npz(data_path, data_category=main_data_category, use_data_type=use_data_type)
                elif data_path.endswith('.pkl'):
                    import pickle
                    with open(data_path, 'rb') as f:
                        raw_data = pickle.load(f)
                    # 检查是否是原始结构
                    is_raw_structure = False
                    if isinstance(raw_data, dict) and len(raw_data) > 0:
                        first_subject = list(raw_data.values())[0]
                        if isinstance(first_subject, dict) and 'default' in first_subject:
                            is_raw_structure = True
                    if is_raw_structure:
                        from utils.train_flow import _extract_data_from_all_data_dic
                        all_data_dic = _extract_data_from_all_data_dic(raw_data, main_data_category, use_data_type)
                    else:
                        all_data_dic = raw_data
                else:
                    from dataset import load_data_from_path
                    all_data_dic = load_data_from_path(data_path, use_data_type=use_data_type)
            else:
                mode_label = "One-Shot" if split_mode == 'one_shot' else "留一法"
                raise ValueError(f"{mode_label}模式需要提供数据路径字符串，不能使用字典")
            
            # 应用降采样（如果需要）
            if enable_downsample:
                from dataset import apply_downsample_to_data_dict
                all_data_dic = apply_downsample_to_data_dict(all_data_dic, downsample_factor)
            
            # 获取所有subject列表
            subject_list = sorted(list(all_data_dic.keys()))
            num_subjects = len(subject_list)
            print(f"找到 {num_subjects} 个subject: {', '.join(subject_list)}")
            
            # 存储每次循环的指标
            all_fold_metrics = []
            # 实际完成的循环数（排除跳过的subject）
            actual_fold_count = 0
            
            # 创建outputs目录并初始化结果字典（用于保存每个subject的预测结果）
            outputs_dir = Path('outputs') / timestamp
            outputs_dir.mkdir(parents=True, exist_ok=True)
            predictions_pkl_path = outputs_dir / 'predictions.pkl'
            all_predictions = {}  # 存储所有subject的预测结果
            
            # 循环每个subject作为测试集
            for fold_idx, test_subject in enumerate(subject_list):
                mode_label = "One-Shot" if split_mode == 'one_shot' else "留一法"
                print("\n" + "=" * 80)
                print(f"{mode_label}循环 {fold_idx + 1}/{num_subjects}: 测试subject = {test_subject}")
                print("=" * 80)
                
                # 分割数据
                if split_mode == 'one_shot':
                    # One-shot模式：当前subject的one_shot_num条数据加入训练集，其他作为测试集
                    # 其他subject全部作为训练集
                    train_data_dic = {sid: all_data_dic[sid] for sid in subject_list if sid != test_subject}
                    
                    # 分割当前subject的数据
                    test_subject_train_data, test_subject_test_data = split_subject_data_for_one_shot(
                        all_data_dic[test_subject],
                        one_shot_num,
                        random_seed=random_seed
                    )
                    
                    # 将当前subject的训练数据加入训练集
                    train_data_dic[test_subject] = test_subject_train_data
                    
                    # 测试集只包含当前subject的剩余数据
                    test_data_dic = {test_subject: test_subject_test_data}
                else:
                    # Leave-one-out模式：当前subject作为测试集，其他作为训练集
                    train_data_dic = {sid: all_data_dic[sid] for sid in subject_list if sid != test_subject}
                    test_data_dic = {test_subject: all_data_dic[test_subject]}
                
                print(f"训练集包含 {len(train_data_dic)} 个subject")
                print(f"测试集包含 1 个subject: {test_subject}")
                
                # 合并扩充数据集（如果提供）
                if exclude_data_path:
                    from dataset import load_data_from_npz, load_data_from_path
                    if exclude_data_path.endswith('.npz'):
                        exclude_data_dic = load_data_from_npz(exclude_data_path, data_category=main_data_category, use_data_type=use_data_type)
                    elif exclude_data_path.endswith('.pkl'):
                        import pickle
                        with open(exclude_data_path, 'rb') as f:
                            exclude_raw_data = pickle.load(f)
                        is_raw_structure = False
                        if isinstance(exclude_raw_data, dict) and len(exclude_raw_data) > 0:
                            first_subject = list(exclude_raw_data.values())[0]
                            if isinstance(first_subject, dict) and 'default' in first_subject:
                                is_raw_structure = True
                        if is_raw_structure:
                            from utils.train_flow import _extract_data_from_all_data_dic
                            exclude_data_dic = _extract_data_from_all_data_dic(exclude_raw_data, main_data_category, use_data_type)
                        else:
                            exclude_data_dic = exclude_raw_data
                    else:
                        from dataset import load_data_from_path
                        exclude_data_dic = load_data_from_path(exclude_data_path, use_data_type=use_data_type)
                    
                    if enable_downsample:
                        from dataset import apply_downsample_to_data_dict
                        exclude_data_dic = apply_downsample_to_data_dict(exclude_data_dic, downsample_factor)
                    
                    # 按exclude_split_ratio划分扩充数据集
                    exclude_subject_list = list(exclude_data_dic.keys())
                    random.shuffle(exclude_subject_list)
                    exclude_split_idx = int(len(exclude_subject_list) * exclude_split_ratio)
                    exclude_train_subjects = exclude_subject_list[:exclude_split_idx]
                    exclude_test_subjects = exclude_subject_list[exclude_split_idx:]
                    
                    exclude_train_dic = {sid: exclude_data_dic[sid] for sid in exclude_train_subjects}
                    exclude_test_dic = {sid: exclude_data_dic[sid] for sid in exclude_test_subjects}
                    
                    # 合并到训练集和测试集
                    train_data_dic = {**train_data_dic, **exclude_train_dic}
                    test_data_dic = {**test_data_dic, **exclude_test_dic}
                
                # 合并鲁棒性实验训练集（如果启用）
                if robustness_enable and robustness_train_dic:
                    train_data_dic = {**train_data_dic, **robustness_train_dic}
                
                # 检查测试集是否为空（长度为0）
                test_data_length = 0
                for sid in test_data_dic.keys():
                    # 检查直接数据
                    if 'Data' in test_data_dic[sid] and len(test_data_dic[sid]['Data']) > 0:
                        test_data_length += len(test_data_dic[sid]['Data'])
                    # 检查子类别数据（如果有）
                    elif 'subcategories' in test_data_dic[sid]:
                        for subcat in test_data_dic[sid]['subcategories'].values():
                            if 'Data' in subcat and len(subcat['Data']) > 0:
                                test_data_length += len(subcat['Data'])
                
                if test_data_length == 0:
                    mode_label = "One-Shot" if split_mode == 'one_shot' else "留一法"
                    print(f"警告: 测试subject {test_subject} 的数据长度为0，跳过该subject")
                    print(f"\n{mode_label}循环 {fold_idx + 1}/{num_subjects} 跳过:")
                    print(f"  测试subject: {test_subject}")
                    print(f"  原因: 测试集数据长度为0")
                    continue
                
                # 增加实际完成的循环计数
                actual_fold_count += 1
                
                # 调用单次训练函数（复用原有训练逻辑）
                fold_metrics = _train_single_fold(
                    train_data_dic=train_data_dic,
                    test_data_dic=test_data_dic,
                    fold_idx=fold_idx,
                    test_subject=test_subject,
                    config=config,
                    backbone_name=backbone_name,
                    backbone_config=backbone_config,
                    output_dir=output_dir,
                    timestamp=timestamp,
                    device_obj=device_obj,
                    use_contrastive=use_contrastive,
                    use_data_type=use_data_type,
                    enable_downsample=False,  # 已经降采样过了
                    downsample_factor=downsample_factor,
                    aug_config=aug_config,
                    random_seed=random_seed,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    loss_type=loss_type,
                    loss_beta=loss_beta,
                    lds_weights_path=lds_weights_path,
                    num_bins=num_bins,
                    sbp_range=sbp_range,
                    dbp_range=dbp_range,
                    bin_temperature=bin_temperature,
                    contrastive_weight=contrastive_weight,
                    bin_lds_weight=bin_lds_weight,
                    separation_weight=separation_weight,
                    partial_order_weight=partial_order_weight,
                    bin_margin=bin_margin,
                    use_weighted_bp_loss=use_weighted_bp_loss,
                    sbp_high_threshold=sbp_high_threshold,
                    sbp_low_threshold=sbp_low_threshold,
                    dbp_high_threshold=dbp_high_threshold,
                    dbp_low_threshold=dbp_low_threshold,
                    weight_high=weight_high,
                    weight_low=weight_low,
                    contrastive_loss_type=contrastive_loss_type,
                    contrastive_temperature=contrastive_temperature,
                    contrastive_margin=contrastive_margin,
                    contrastive_epochs=contrastive_epochs,
                    contrastive_learning_rate=contrastive_learning_rate,
                    pairs_per_sample=pairs_per_sample,
                    freeze_encoder=freeze_encoder,
                    freeze_threshold_sbp_mae=freeze_threshold_sbp_mae,
                    freeze_threshold_dbp_mae=freeze_threshold_dbp_mae,
                    unfreeze_learning_rate=unfreeze_learning_rate,
                    use_pretrained_contrastive=use_pretrained_contrastive,
                    pretrained_contrastive_path=pretrained_contrastive_path,
                    contrastive_weights_dir=contrastive_weights_dir,
                    contrastive_scheduler_factor=contrastive_scheduler_factor,
                    downstream_scheduler_factor=downstream_scheduler_factor,
                    rnc_use_sbp=rnc_use_sbp,
                    rnc_use_dbp=rnc_use_dbp,
                    rnc_weight_mode=rnc_weight_mode,
                    rnc_positive_selection_mode=rnc_positive_selection_mode,
                    rnc_positive_ratio=rnc_positive_ratio,
                    scheduler_config=scheduler_config,
                    sbp_mean=sbp_mean,
                    sbp_std=sbp_std,
                    dbp_mean=dbp_mean,
                    dbp_std=dbp_std,
                    test_mixup_enable=test_mixup_enable,
                    test_mixup_multiplier=test_mixup_multiplier,
                    test_mixup_alpha=test_mixup_alpha,
                    use_best_model_for_evaluation=use_best_model_for_evaluation,
                    input_channels=input_channels if use_contrastive else None,
                    base_channels=base_channels if use_contrastive else None
                )
                
                # 保存本次循环的指标
                fold_metrics['fold_idx'] = fold_idx
                fold_metrics['test_subject'] = test_subject
                all_fold_metrics.append(fold_metrics)
                
                # 保存当前subject的预测结果
                if 'sbp_pred' in fold_metrics['test_metrics']:
                    all_predictions[test_subject] = {
                        'sbp_pred': fold_metrics['test_metrics']['sbp_pred'],
                        'dbp_pred': fold_metrics['test_metrics']['dbp_pred'],
                        'sbp_gt': fold_metrics['test_metrics']['sbp_gt'],
                        'dbp_gt': fold_metrics['test_metrics']['dbp_gt']
                    }
                    # 每完成一个subject就保存一次pkl文件
                    with open(predictions_pkl_path, 'wb') as f:
                        pickle.dump(all_predictions, f)
                    print(f"  预测结果已保存到: {predictions_pkl_path}")
                
                mode_label = "One-Shot" if split_mode == 'one_shot' else "留一法"
                print(f"\n{mode_label}循环 {fold_idx + 1}/{num_subjects} 完成:")
                print(f"  测试subject: {test_subject}")
                print(f"  SBP - MAE: {fold_metrics['test_metrics']['sbp_mae']:.4f} mmHg, ME: {fold_metrics['test_metrics']['sbp_me']:.4f} mmHg, STD: {fold_metrics['test_metrics']['sbp_std']:.4f} mmHg")
                print(f"  DBP - MAE: {fold_metrics['test_metrics']['dbp_mae']:.4f} mmHg, ME: {fold_metrics['test_metrics']['dbp_me']:.4f} mmHg, STD: {fold_metrics['test_metrics']['dbp_std']:.4f} mmHg")
            
            # 计算所有循环的平均指标
            mode_label = "One-Shot" if split_mode == 'one_shot' else "留一法"
            print("\n" + "=" * 80)
            print(f"{mode_label}所有循环完成，计算平均指标")
            print("=" * 80)
            
            if len(all_fold_metrics) == 0:
                print("警告: 没有有效的循环结果，所有subject的测试集都为空")
                return
            
            avg_sbp_mae = np.mean([m['test_metrics']['sbp_mae'] for m in all_fold_metrics])
            avg_dbp_mae = np.mean([m['test_metrics']['dbp_mae'] for m in all_fold_metrics])
            avg_sbp_me = np.mean([m['test_metrics']['sbp_me'] for m in all_fold_metrics])
            avg_dbp_me = np.mean([m['test_metrics']['dbp_me'] for m in all_fold_metrics])
            avg_sbp_std = np.mean([m['test_metrics']['sbp_std'] for m in all_fold_metrics])
            avg_dbp_std = np.mean([m['test_metrics']['dbp_std'] for m in all_fold_metrics])
            
            print(f"\n{mode_label}平均指标 (共 {num_subjects} 个subject，实际完成 {actual_fold_count} 次循环):")
            if split_mode == 'one_shot':
                print(f"  每个测试subject将 {one_shot_num} 条数据加入训练集")
            print(f"  SBP - MAE: {avg_sbp_mae:.4f} mmHg, ME: {avg_sbp_me:.4f} mmHg, STD: {avg_sbp_std:.4f} mmHg")
            print(f"  DBP - MAE: {avg_dbp_mae:.4f} mmHg, ME: {avg_dbp_me:.4f} mmHg, STD: {avg_dbp_std:.4f} mmHg")
            
            # 保存所有循环的详细结果
            mode_label = "One-Shot" if split_mode == 'one_shot' else "留一法"
            results_summary = {
                'split_mode': split_mode,
                'num_subjects': num_subjects,
                'actual_fold_count': actual_fold_count,
                'all_fold_metrics': all_fold_metrics,
                'average_metrics': {
                    'sbp_mae': float(avg_sbp_mae),
                    'dbp_mae': float(avg_dbp_mae),
                    'sbp_me': float(avg_sbp_me),
                    'dbp_me': float(avg_dbp_me),
                    'sbp_std': float(avg_sbp_std),
                    'dbp_std': float(avg_dbp_std)
                }
            }
            # 如果是one_shot模式，添加one_shot_num到结果中
            if split_mode == 'one_shot':
                results_summary['one_shot_num'] = one_shot_num
            
            results_filename = f"{split_mode}_results_{timestamp}.json"
            results_path = output_dir / results_filename
            with open(results_path, 'w', encoding='utf-8') as f:
                json.dump(results_summary, f, indent=2, ensure_ascii=False)
            print(f"\n{mode_label}结果已保存到: {results_path}")
            
            print("\n" + "=" * 80)
            print(f"{mode_label}训练完成!")
            print("=" * 80)
            return
        
        # 创建数据集和数据加载器（非留一法模式）
        print("加载数据并创建数据集...")
    
        # 如果使用对比学习，需要获取模型参数用于检查权重文件
        input_channels = None
        base_channels = None
        if use_contrastive and use_pretrained_contrastive:
            input_channels = backbone_config.get('input_channels')
            base_channels = backbone_config.get('base_channels')
        
        # 如果跳过主数据集，传入空字典
        main_data_path = {} if skip_main_data else data_path
        
        train_loader, val_loader, train_loader_standard, val_loader_standard = create_data_loaders(
            use_contrastive=use_contrastive,
            data_path=main_data_path,
            split_ratio=split_ratio,
            split_mode=split_mode,
            random_seed=random_seed,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device_obj,
            pairs_per_sample=pairs_per_sample,
            use_data_type=use_data_type,
            enable_downsample=enable_downsample,
            downsample_factor=downsample_factor,
            use_pretrained_contrastive=use_pretrained_contrastive,
            pretrained_contrastive_path=pretrained_contrastive_path,
            output_dir=output_dir,
            backbone_name=backbone_name if use_contrastive else None,
            input_channels=input_channels,
            base_channels=base_channels,
            contrastive_weights_dir=contrastive_weights_dir,
            aug_config=aug_config,
            exclude_data_path=exclude_data_path,
            exclude_split_ratio=exclude_split_ratio,
            data_category=main_data_category,
            robustness_train_dic=robustness_train_dic if robustness_enable else None,
            robustness_test_dic=robustness_test_dic_by_subcategory if robustness_enable else None
        )
    
        # 创建模型
        print("创建模型...")
    
        # 根据降采样配置调整signal_length
        # 注意：backbone_config已经是模型配置字典（从config['backbone_config']['model']获取）
        original_signal_length = 800  # 原始信号长度
        if enable_downsample and downsample_factor > 1:
            adjusted_signal_length = original_signal_length // downsample_factor
            # 更新backbone_config中的signal_length
            old_signal_length = backbone_config.get('signal_length', original_signal_length)
            backbone_config['signal_length'] = adjusted_signal_length
            print(f"调整signal_length: {old_signal_length} -> {adjusted_signal_length} (降采样倍率={downsample_factor})")
        else:
            # 未启用降采样，确保有signal_length配置（使用默认值或配置中的值）
            if 'signal_length' not in backbone_config:
                backbone_config['signal_length'] = original_signal_length
                print(f"设置signal_length: {original_signal_length} (默认值)")
    
        model_loader = get_model_loader(backbone_name)
        model = model_loader(backbone_config, device=device_obj)
    
        model_info = model.get_model_info()
        print(f"模型信息: {model_info}")
        
        # 格式化并打印参数量（使用K、M、B单位）
        def format_params(num_params):
            """格式化参数量，使用K、M、B单位"""
            if num_params >= 1_000_000_000:  # >= 1B
                return f"{num_params / 1_000_000_000:.2f}B"
            elif num_params >= 1_000_000:  # >= 1M
                return f"{num_params / 1_000_000:.2f}M"
            elif num_params >= 1_000:  # >= 1K
                return f"{num_params / 1_000:.2f}K"
            else:
                return str(num_params)
        
        total_params = model_info.get('total_parameters', 0)
        trainable_params = model_info.get('trainable_parameters', 0)
        
        print(f"\n模型参数量:")
        print(f"  总参数量: {total_params:,} ({format_params(total_params)})")
        print(f"  可训练参数: {trainable_params:,} ({format_params(trainable_params)})")
        if total_params > 0:
            print(f"  可训练参数比例: {trainable_params/total_params*100:.2f}%")
    
        # 打印两个配置文件的所有参数
        print("\n" + "=" * 80)
        print("配置文件参数详情:")
        print("=" * 80)
        print("\n[主配置文件 (config.toml)]:")
        # 打印主配置（排除backbone_config，因为它是嵌套的）
        main_config = {k: v for k, v in config.items() if k != 'backbone_config'}
        print(json.dumps(main_config, indent=2, ensure_ascii=False))
    
        print("\n[Backbone配置文件 (echoBPv2.toml)]:")
        backbone_config_full = config.get('backbone_config', {})
        print(json.dumps(backbone_config_full, indent=2, ensure_ascii=False))
        print("=" * 80 + "\n")
    
        # 定义损失函数和优化器
        # 获取归一化参数（用于加权血压损失）
        sbp_mean_norm = config['training'].get('sbp_mean', 100.0)
        sbp_std_norm = config['training'].get('sbp_std', 50.0)
        dbp_mean_norm = config['training'].get('dbp_mean', 100.0)
        dbp_std_norm = config['training'].get('dbp_std', 50.0)
        
        # 获取encoder维度（用于bin-based损失）
        encoder_dim = None
        if loss_type == 'bin_contrastive_lds':
            # 从模型信息中获取encoder维度
            if 'final_channels' in model_info:
                encoder_dim = model_info['final_channels']
            elif 'feature_dim' in model_info:
                encoder_dim = model_info['feature_dim']
            elif 'd_model' in model_info:
                encoder_dim = model_info['d_model']
            else:
                # 尝试从backbone配置中获取
                encoder_dim = backbone_config.get('base_channels') or backbone_config.get('d_model')
            
            if encoder_dim is None:
                raise ValueError("无法确定encoder维度，请确保模型有final_channels、feature_dim或d_model属性")
            print(f"检测到encoder维度: {encoder_dim}")
        
        criterion = get_loss_function(
            loss_type,
            beta=loss_beta,
            use_weighted_bp_loss=use_weighted_bp_loss or (loss_type == 'weighted_bp'),
            sbp_high_threshold=sbp_high_threshold,
            sbp_low_threshold=sbp_low_threshold,
            dbp_high_threshold=dbp_high_threshold,
            dbp_low_threshold=dbp_low_threshold,
            weight_high=weight_high,
            weight_low=weight_low,
            sbp_mean=sbp_mean_norm,
            sbp_std=sbp_std_norm,
            dbp_mean=dbp_mean_norm,
            dbp_std=dbp_std_norm,
            lds_weights_path=lds_weights_path,
            device=str(device_obj),
            encoder_dim=encoder_dim,
            num_bins=num_bins,
            sbp_range=sbp_range,
            dbp_range=dbp_range,
            temperature=bin_temperature,
            contrastive_weight=contrastive_weight,
            lds_weight=bin_lds_weight,
            separation_weight=separation_weight,
            partial_order_weight=partial_order_weight,
            margin=bin_margin
        )
        if loss_type in ['huber', 'smooth_l1']:
            print(f"使用损失函数: {loss_type.upper()} (beta={loss_beta})")
        elif loss_type == 'weighted_bp' or use_weighted_bp_loss:
            print(f"使用损失函数: Weighted BP Loss")
            print(f"  SBP阈值: 高={sbp_high_threshold}, 低={sbp_low_threshold}")
            print(f"  DBP阈值: 高={dbp_high_threshold}, 低={dbp_low_threshold}")
            print(f"  权重: 高={weight_high}, 低={weight_low}")
        elif loss_type == 'lds':
            print(f"使用损失函数: LDS (Label Distribution Smoothing)")
            print(f"  权重文件: {lds_weights_path}")
        elif loss_type == 'bin_contrastive_lds':
            print(f"使用损失函数: Bin-based对比学习+LDS联合损失")
            print(f"  Bin数量: {num_bins}")
            print(f"  SBP范围: {sbp_range}, DBP范围: {dbp_range}")
            print(f"  Encoder维度: {encoder_dim}")
            print(f"  对比学习权重: {contrastive_weight}, LDS权重: {bin_lds_weight}")
            print(f"  间距损失权重: {separation_weight}, 偏序损失权重: {partial_order_weight}")
            if lds_weights_path:
                print(f"  LDS权重文件: {lds_weights_path}")
        else:
            print(f"使用损失函数: {loss_type.upper()}")
        
        # 如果使用bin-based损失，需要将bin embeddings的参数添加到优化器中
        if loss_type == 'bin_contrastive_lds':
            # bin embeddings已经在损失函数中定义为nn.Parameter，会自动被优化器包含
            # 但我们需要确保它们被包含在优化器中
            optimizer = optim.Adam(
                list(model.parameters()) + list(criterion.parameters()),
                lr=learning_rate
            )
        else:
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
        # 学习率调度器
        scheduler = create_scheduler_from_config(
            optimizer=optimizer,
            scheduler_config=scheduler_config,
            epochs=epochs,
            phase="default"
        )
        if scheduler is not None:
            scheduler_type = scheduler_config.get('scheduler_type', 'reduce_on_plateau')
            print(f"使用学习率调度器: {scheduler_type}")
        else:
            print("未使用学习率调度器")
    
        # 从检查点恢复
        start_epoch = 0
        best_val_loss = float('inf')
    
        if resume_from is not None and os.path.exists(resume_from):
            print(f"从检查点恢复: {resume_from}")
            checkpoint = torch.load(resume_from, map_location=device_obj, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['val_loss']
            print(f"从epoch {start_epoch}继续训练")
        
        # 训练循环
        if use_contrastive:
            # 对比学习模式：先上游任务，后下游任务
            # 获取模型配置信息（用于权重文件命名）
            input_channels = backbone_config.get('input_channels')
            base_channels = backbone_config.get('base_channels')
            
            # 上游任务：对比学习
            # 如果train_loader为None，说明已经跳过对比学习数据集创建，需要加载权重并跳过训练
            if train_loader is None:
                print("\n跳过对比学习训练（已存在对比学习权重）")
                # 加载对比学习权重
                from utils.checkpoint_utils import load_contrastive_weights
                if load_contrastive_weights(
                    model, output_dir, backbone_name, input_channels, base_channels,
                    contrastive_weights_dir, enable_downsample, downsample_factor, device_obj,
                    pretrained_path=pretrained_contrastive_path
                ):
                    print("✓ 成功加载对比学习权重")
                else:
                    raise RuntimeError("无法加载对比学习权重，但train_loader为None")
                contrastive_train_history = []
            else:
                contrastive_train_history = train_contrastive_phase(
                model=model,
                train_loader=train_loader,
                device=device_obj,
                contrastive_epochs=contrastive_epochs,
                contrastive_loss_type=contrastive_loss_type,
                contrastive_temperature=contrastive_temperature,
                contrastive_margin=contrastive_margin,
                contrastive_learning_rate=contrastive_learning_rate,
                contrastive_scheduler_factor=contrastive_scheduler_factor,
                output_dir=output_dir,
                backbone_name=backbone_name,
                input_channels=input_channels,
                base_channels=base_channels,
                contrastive_weights_dir=contrastive_weights_dir,
                use_pretrained_contrastive=use_pretrained_contrastive,
                pretrained_contrastive_path=pretrained_contrastive_path,
                enable_downsample=enable_downsample,
                downsample_factor=downsample_factor,
                scheduler_config=scheduler_config,
                sbp_mean=sbp_mean,
                sbp_std=sbp_std,
                dbp_mean=dbp_mean,
                dbp_std=dbp_std,
                rnc_use_sbp=rnc_use_sbp,
                rnc_use_dbp=rnc_use_dbp,
                rnc_weight_mode=rnc_weight_mode,
                rnc_positive_selection_mode=rnc_positive_selection_mode,
                rnc_positive_ratio=rnc_positive_ratio
            )
            
            # 下游任务：根据配置决定是否冻结编码器
            # 标志：是否曾经解冻过encoder（一旦解冻就永远不冻结）
            encoder_ever_unfrozen = False
            
            # 初始化：根据配置设置初始冻结状态
            initial_freeze_state, downstream_optimizer, _ = setup_encoder_freeze_state(
                model=model,
                freeze_encoder=freeze_encoder,
                freeze_threshold_sbp_mae=freeze_threshold_sbp_mae,
                freeze_threshold_dbp_mae=freeze_threshold_dbp_mae,
                learning_rate=learning_rate,
                unfreeze_learning_rate=unfreeze_learning_rate,
                epochs=epochs
            )
            current_encoder_frozen = initial_freeze_state
            
            # 打印模型参数信息
            print_model_parameters_info(model, initial_freeze_state)
            
            # 创建下游任务的学习率调度器
            downstream_scheduler = create_scheduler_from_config(
                optimizer=downstream_optimizer,
                scheduler_config=scheduler_config,
                epochs=epochs,
                phase="downstream"
            )
            if downstream_scheduler is not None:
                downstream_scheduler_type = scheduler_config.get('downstream_scheduler_type', '')
                if downstream_scheduler_type == "":
                    downstream_scheduler_type = scheduler_config.get('scheduler_type', 'reduce_on_plateau')
                print(f"下游任务使用学习率调度器: {downstream_scheduler_type}")
            else:
                print("下游任务未使用学习率调度器")
            
            train_history = []
            val_history = []
            
            epoch_pbar = tqdm(range(epochs), desc='Downstream Training', unit='epoch')
            for epoch in epoch_pbar:
                # 设置FDS的当前epoch（如果启用）
                if hasattr(model, 'set_fds_epoch'):
                    model.set_fds_epoch(epoch + 1)
                
                train_metrics = train_downstream_epoch(
                    model, train_loader_standard, criterion, downstream_optimizer,
                    device_obj, epoch+1, freeze_encoder=current_encoder_frozen,
                    sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std,
                    batch_augmentation=aug_config,
                    scheduler=downstream_scheduler
                )
                
                val_metrics = validate(
                    model, val_loader_standard, criterion, device_obj,
                    sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std
                )
                
                # 动态调整encoder冻结状态（仅在freeze_encoder=false且设置了阈值时）
                if not freeze_encoder and freeze_threshold_sbp_mae is not None and freeze_threshold_dbp_mae is not None:
                    new_freeze_state = should_freeze_encoder(
                        freeze_encoder=freeze_encoder,
                        sbp_mae=val_metrics['sbp_mae'],
                        dbp_mae=val_metrics['dbp_mae'],
                        freeze_threshold_sbp_mae=freeze_threshold_sbp_mae,
                        freeze_threshold_dbp_mae=freeze_threshold_dbp_mae,
                        encoder_ever_unfrozen=encoder_ever_unfrozen
                    )
                    
                    # 如果冻结状态发生变化，重新创建optimizer和scheduler
                    if new_freeze_state != current_encoder_frozen:
                        current_lr = downstream_optimizer.param_groups[0]['lr']
                        print(f"\n[Epoch {epoch+1}] 检测到MAE变化，调整encoder冻结状态:")
                        print(f"  SBP MAE: {val_metrics['sbp_mae']:.4f} (阈值: {freeze_threshold_sbp_mae})")
                        print(f"  DBP MAE: {val_metrics['dbp_mae']:.4f} (阈值: {freeze_threshold_dbp_mae})")
                        print(f"  状态变化: {'冻结' if current_encoder_frozen else '解冻'} -> {'冻结' if new_freeze_state else '解冻'} encoder")
                        
                        # 如果解冻，设置标志为True（一旦解冻就永远不冻结）
                        use_unfreeze_lr = False
                        if not new_freeze_state:
                            encoder_ever_unfrozen = True
                            use_unfreeze_lr = True
                            print(f"  注意: encoder已解冻，将永远保持解冻状态")
                            if unfreeze_learning_rate is not None:
                                print(f"  使用解冻学习率: {unfreeze_learning_rate}")
                            else:
                                print(f"  使用当前学习率: {current_lr}")
                        
                        # 重新创建optimizer
                        downstream_optimizer = _create_optimizer_for_freeze_state(
                            model, new_freeze_state, current_lr, unfreeze_learning_rate if use_unfreeze_lr else None
                        )
                        # 重新创建scheduler
                        downstream_scheduler = create_scheduler_from_config(
                            optimizer=downstream_optimizer,
                            scheduler_config=scheduler_config,
                            epochs=epochs,
                            phase="downstream"
                        )
                        current_encoder_frozen = new_freeze_state
                
                # 对于ReduceLROnPlateau，在验证之后更新（需要验证指标）
                # 对于cosine scheduler，已经在train_downstream_epoch中更新了
                if downstream_scheduler is not None and isinstance(downstream_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    step_scheduler(downstream_scheduler, val_metrics['loss'])
                current_lr = downstream_optimizer.param_groups[0]['lr']
                
                train_history.append(train_metrics)
                val_history.append(val_metrics)
                
                # 在进度条中显示冻结状态
                freeze_status = "Frozen" if current_encoder_frozen else "Unfrozen"
                epoch_pbar.set_postfix({
                    'Train Loss': f'{train_metrics["loss"]:.4f}',
                    'Val Loss': f'{val_metrics["loss"]:.4f}',
                    'SBP MAE': f'{val_metrics["sbp_mae"]:.4f}',
                    'DBP MAE': f'{val_metrics["dbp_mae"]:.4f}',
                    'Encoder': freeze_status,
                    'LR': f'{current_lr:.6f}'
                })
                
                is_best = val_metrics['loss'] < best_val_loss
                if is_best:
                    best_val_loss = val_metrics['loss']
                
                save_checkpoint(
                    model, downstream_optimizer, epoch, train_metrics['loss'],
                    val_metrics['loss'], checkpoint_dir, is_best
                )
                
                history = {
                    'contrastive_train': contrastive_train_history,
                    'downstream_train': train_history,
                    'downstream_val': val_history
                }
                save_training_history(history, output_dir)
            
            # 使用val_loader_standard进行最终评估
            val_loader = val_loader_standard
            # 保存下游任务的优化器引用，用于后续获取学习率
            final_optimizer = downstream_optimizer
        else:
            # 经典学习模式
            print("\n开始训练...")
            print("=" * 80)
            
            train_history = []
            val_history = []
            
            epoch_pbar = tqdm(range(start_epoch, epochs), desc='Training Progress', unit='epoch')
            for epoch in epoch_pbar:
                # 设置FDS的当前epoch（如果启用）
                if hasattr(model, 'set_fds_epoch'):
                    model.set_fds_epoch(epoch + 1)
                
                train_metrics = train_epoch(
                    model, train_loader, criterion, optimizer, device_obj, epoch+1,
                    sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std,
                    batch_augmentation=aug_config,
                    scheduler=scheduler
                )
                
                val_metrics = validate(
                    model, val_loader, criterion, device_obj,
                    sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std
                )
                
                # 对于ReduceLROnPlateau，在验证之后更新（需要验证指标）
                # 对于cosine scheduler，已经在train_epoch中更新了
                if scheduler is not None and isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    step_scheduler(scheduler, val_metrics['loss'])
                current_lr = optimizer.param_groups[0]['lr']
                
                train_history.append(train_metrics)
                val_history.append(val_metrics)
                
                epoch_pbar.set_postfix({
                    'Train Loss': f'{train_metrics["loss"]:.4f}',
                    'Val Loss': f'{val_metrics["loss"]:.4f}',
                    'SBP MAE': f'{val_metrics["sbp_mae"]:.4f}',
                    'DBP MAE': f'{val_metrics["dbp_mae"]:.4f}',
                    'LR': f'{current_lr:.6f}'
                })
                
                is_best = val_metrics['loss'] < best_val_loss
                if is_best:
                    best_val_loss = val_metrics['loss']
                
                save_checkpoint(
                    model, optimizer, epoch, train_metrics['loss'],
                    val_metrics['loss'], checkpoint_dir, is_best
                )
                
                history = {
                    'train': train_history,
                    'val': val_history
                }
                save_training_history(history, output_dir)
            
            # 保存优化器引用
            final_optimizer = optimizer
    
        # 获取最后一个epoch的结果
        final_train_metrics = train_history[-1]
        final_val_metrics = val_history[-1]
        final_lr = final_optimizer.param_groups[0]['lr']
    
        # 找到最佳验证损失的epoch
        best_epoch_idx = min(range(len(val_history)), key=lambda i: val_history[i]['loss'])
        best_epoch_num = start_epoch + best_epoch_idx
    
        # 根据配置决定使用最佳模型还是最后一个epoch的模型进行评估
        if use_best_model_for_evaluation:
            print(f"\n加载最佳模型进行评估 (epoch {best_epoch_num + 1}, 验证损失: {best_val_loss:.4f})...")
            # 加载最佳模型checkpoint
            best_checkpoint_path = checkpoint_dir / 'checkpoint_best.pth'
            if best_checkpoint_path.exists():
                try:
                    checkpoint = torch.load(best_checkpoint_path, map_location=device_obj, weights_only=False)
                    model.load_state_dict(checkpoint['model_state_dict'])
                    print(f"✓ 成功加载最佳模型checkpoint")
                except Exception as e:
                    print(f"警告: 加载最佳模型失败 ({e})，使用最后一个epoch的模型进行评估")
            else:
                print(f"警告: 最佳模型checkpoint不存在 ({best_checkpoint_path})，使用最后一个epoch的模型进行评估")
        else:
            print("\n使用最后一个epoch的模型进行评估...")
    
        # 计算误差分布统计
        print("\n计算误差分布统计...")
        error_stats = calculate_error_distribution(
            model, val_loader, device_obj,
            sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std
        )
    
        # 在测试集上评估（注意：val_loader 就是测试集，与 validate 函数使用的是同一个数据集）
        print("\n在测试集上评估模型...")
        if test_mixup_enable:
            print(f"使用Mixup扩充测试集（扩充倍率: {test_mixup_multiplier}, alpha: {test_mixup_alpha}）...")
            test_metrics = evaluate_test_set_with_mixup(
                model, val_loader, device_obj,
                sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std,
                mixup_alpha=test_mixup_alpha, mixup_multiplier=test_mixup_multiplier
            )
            print(f"测试集样本数: {test_metrics['total_samples']} (原始: {test_metrics['original_samples']}, 扩充: {test_metrics['augmented_samples']})")
            print(f"结果已保存到: {test_metrics.get('output_path', 'N/A')}")
        else:
            test_metrics = evaluate_test_set(
                model, val_loader, device_obj,
                sbp_mean=sbp_mean, sbp_std=sbp_std, dbp_mean=dbp_mean, dbp_std=dbp_std
            )
    
        print("\n" + "=" * 80)
        print("训练完成!")
        print(f"epoch ({epochs}) - 训练损失: {final_train_metrics['loss']:.4f} (SBP: {final_train_metrics['sbp_loss']:.4f}, DBP: {final_train_metrics['dbp_loss']:.4f})")
        print(f"epoch ({epochs}) - 验证损失: {final_val_metrics['loss']:.4f} (SBP: {final_val_metrics['sbp_loss']:.4f}, DBP: {final_val_metrics['dbp_loss']:.4f})")
        print(f"epoch ({epochs}) - SBP MAE: {final_val_metrics['sbp_mae']:.4f}, DBP MAE: {final_val_metrics['dbp_mae']:.4f}")
        print(f"最佳验证损失: {best_val_loss:.4f} (epoch {best_epoch_num + 1})")
        print(f"学习率: {final_lr:.6f}")
        print(f"评估使用的模型: {'最佳模型' if use_best_model_for_evaluation else '最后一个epoch的模型'}")
        print("\n" + "-" * 80)
        print("测试集评估结果:")
        print(f"SBP - MAE: {test_metrics['sbp_mae']:.4f} mmHg, ME: {test_metrics['sbp_me']:.4f} mmHg, STD: {test_metrics['sbp_std']:.4f} mmHg")
        print(f"DBP - MAE: {test_metrics['dbp_mae']:.4f} mmHg, ME: {test_metrics['dbp_me']:.4f} mmHg, STD: {test_metrics['dbp_std']:.4f} mmHg")
        print(f"测试集样本数: {test_metrics['total_samples']}")
        print("\n" + "-" * 80)
        print("SBP误差分布统计 (基于测试集):")
        print(f"  误差 < 5 mmHg:  {error_stats['sbp_lt_5']:.2f}% ({int(error_stats['sbp_lt_5'] * error_stats['total_samples'] / 100)}/{error_stats['total_samples']})")
        print(f"  误差 < 10 mmHg: {error_stats['sbp_lt_10']:.2f}% ({int(error_stats['sbp_lt_10'] * error_stats['total_samples'] / 100)}/{error_stats['total_samples']})")
        print(f"  误差 < 15 mmHg: {error_stats['sbp_lt_15']:.2f}% ({int(error_stats['sbp_lt_15'] * error_stats['total_samples'] / 100)}/{error_stats['total_samples']})")
        print("\nDBP误差分布统计 (基于测试集):")
        print(f"  误差 < 5 mmHg:  {error_stats['dbp_lt_5']:.2f}% ({int(error_stats['dbp_lt_5'] * error_stats['total_samples'] / 100)}/{error_stats['total_samples']})")
        print(f"  误差 < 10 mmHg: {error_stats['dbp_lt_10']:.2f}% ({int(error_stats['dbp_lt_10'] * error_stats['total_samples'] / 100)}/{error_stats['total_samples']})")
        print(f"  误差 < 15 mmHg: {error_stats['dbp_lt_15']:.2f}% ({int(error_stats['dbp_lt_15'] * error_stats['total_samples'] / 100)}/{error_stats['total_samples']})")
        print("-" * 80)
        print(f"模型和检查点保存在: {checkpoint_dir}")
        print(f"输出目录: {output_dir}")
        
        # 如果启用鲁棒性实验，评估鲁棒性实验测试集（按子类别）
        if robustness_enable and len(robustness_test_dic_by_subcategory) > 0:
            # 将类别列表转换为字符串用于显示
            category_display = ', '.join(robustness_data_categories) if len(robustness_data_categories) > 1 else robustness_data_categories[0]
            evaluate_robustness_test_sets(
                model=model,
                robustness_test_dic_by_subcategory=robustness_test_dic_by_subcategory,
                device=device_obj,
                batch_size=batch_size,
                num_workers=num_workers,
                sbp_mean=sbp_mean,
                sbp_std=sbp_std,
                dbp_mean=dbp_mean,
                dbp_std=dbp_std,
                robustness_data_category=category_display
            )
        
        # 如果使用bin_contrastive_lds损失，可视化bin_centers和bin_embeddings
        
        # 绘制freq_attention注意力图
        try:
            draw_freq_attention_visualization(
                model=model,
                val_loader=val_loader,
                device=device_obj,
                output_dir=output_dir,
                config=config
            )
        except Exception as e:
            print(f"警告：绘制freq_attention注意力图时出错: {e}")
            import traceback
            traceback.print_exc()
    finally:
        # 关闭日志记录器
        logger.close()


def main():
    parser = argparse.ArgumentParser(description='训练血压预测模型')
    
    # 配置文件
    parser.add_argument('--config', type=str, default=r"configs/config.toml",
                        help='配置文件路径（TOML格式），如果不指定则使用configs/config.toml')
    
    args = parser.parse_args()
    
    train(config_path=args.config)


if __name__ == '__main__':
    main()
