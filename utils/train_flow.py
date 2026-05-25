"""
训练流程模块：包含训练流程相关的辅助函数
"""

import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union
from tqdm import tqdm

from dataset import create_datasets, create_contrastive_datasets
from utils.losses import NTXentLoss, TripletLoss, RankNContrastLoss
from utils.training_utils import train_contrastive_epoch, train_downstream_epoch, train_epoch
from utils.evaluation_utils import validate
from utils.checkpoint_utils import save_checkpoint, load_contrastive_weights, save_contrastive_weights
from utils.data_augmentation import create_augmentation_transform, create_batch_augmentation
from utils.scheduler_utils import create_scheduler_from_config, step_scheduler


def format_time(seconds: float) -> str:
    """格式化时间显示"""
    if seconds < 1:
        return f"{seconds * 1000:.2f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.2f}s"


def _extract_data_from_all_data_dic(
    all_data_dic: Dict,
    data_category: str = 'default',
    use_data_type: str = 'Channel'
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    从all_data_dic中提取指定data_category的数据
    
    Args:
        all_data_dic: 原始数据字典，格式为 {subject_id: {'default': {...}, ...}}
        data_category: 数据类别，'default' 或其他鲁棒性实验类别
        use_data_type: 数据类型，'Data' 或 'Channel'
        
    Returns:
        提取后的数据字典，格式为 {subject_id: {'Data': array, 'GT': array}}
    """
    from dataset import norm
    
    data_dic = {}
    t_norm_total = 0
    
    for subject_id, subject_data in all_data_dic.items():
        if subject_id not in data_dic:
            data_dic[subject_id] = {}
        
        # 处理default类别
        # 注意：当data_category是"时段"或"测量次数"时，不加载default数据，防止数据泄露
        # 因为default数据可能同时存在于测量次数和时段的鲁棒性实验中
        if data_category == 'default':
            if 'default' in subject_data:
                default_data = subject_data['default']['Data']  # (n, 2, 480, 800)
                default_gt = subject_data['default']['GT']  # (n, 2) - SBP和DBP
                
                # 向量化操作：取第二个通道 -> (n, 480, 800)
                channel_data = default_data[:, 1, :, :]  # (n, 480, 800)
                # 归一化处理
                t_norm_start = time.perf_counter()
                data_dic[subject_id]['Data'] = norm(channel_data)
                t_norm_total += time.perf_counter() - t_norm_start
                data_dic[subject_id]['GT'] = default_gt.astype(np.float32)
        
        # 处理鲁棒性实验类别
        # 当data_category是"时段"或"测量次数"时，只加载对应的鲁棒性实验数据，不加载default数据
        else:
            if data_category in subject_data:
                category_data = subject_data[data_category]  # {subcategory: {'Data': array, 'GT': array}}
                
                # 存储子类别信息
                if 'subcategories' not in data_dic[subject_id]:
                    data_dic[subject_id]['subcategories'] = {}
                
                for subcategory, subcategory_dict in category_data.items():
                    if not isinstance(subcategory_dict, dict) or 'Data' not in subcategory_dict:
                        continue
                    
                    subcategory_data = subcategory_dict['Data']  # (n, 2, 480, 800)
                    subcategory_gt = subcategory_dict['GT']  # (n, 2) - SBP和DBP
                    
                    channel_data = subcategory_data[:, 1, :, :]  # (n, 480, 800)
                
                    # 存储子类别数据（不归一化，归一化在后续处理）
                    data_dic[subject_id]['subcategories'][subcategory] = {
                        'Data': channel_data,
                        'GT': subcategory_gt.astype(np.float32)
                    }
    
    return data_dic


def create_data_loaders(
    use_contrastive: bool,
    data_path: str,
    split_ratio: float,
    split_mode: str,
    random_seed: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    pairs_per_sample: int = 1,
    use_data_type: str = 'Data',
    enable_downsample: bool = False,
    downsample_factor: int = 4,
    use_pretrained_contrastive: bool = False,
    pretrained_contrastive_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Path] = None,
    backbone_name: Optional[str] = None,
    input_channels: Optional[int] = None,
    base_channels: Optional[int] = None,
    contrastive_weights_dir: str = "contrastive_weights",
    aug_config: Optional[Dict] = None,
    exclude_data_path: Optional[str] = None,
    exclude_split_ratio: float = 1.0,
    data_category: str = 'default',
    robustness_train_dic: Optional[Dict] = None,
    robustness_test_dic: Optional[Dict] = None
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    """
    创建数据加载器
    
    Args:
        use_contrastive: 是否使用对比学习
        data_path: 数据路径
        split_ratio: 训练集比例
        split_mode: 分割模式
        random_seed: 随机种子
        batch_size: 批次大小
        num_workers: 工作进程数
        device: 设备
        pairs_per_sample: 每个样本生成多少个配对（仅对比学习）
        use_data_type: 数据类型
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        use_pretrained_contrastive: 是否使用先前的对比学习权重
        output_dir: 输出目录（用于检查权重文件）
        backbone_name: backbone名称（用于检查权重文件）
        input_channels: 输入通道数（用于检查权重文件）
        base_channels: 基础通道数（用于检查权重文件）
        contrastive_weights_dir: 对比学习权重目录
        exclude_data_path: 扩充数据集路径（可选）
        exclude_split_ratio: 扩充数据集划分比例（默认1.0，全部添加到训练集）
        data_category: 数据类别
        
    Returns:
        (train_loader, val_loader, train_loader_standard, val_loader_standard)
        对于经典学习模式，后两个为None
    """
    pin_memory = device.type == 'cuda'
    
    # 创建数据增强transform（样本级别）
    aug_transform_train = None
    if aug_config is not None:
        aug_transform_train = create_augmentation_transform(aug_config)
    
    # 优化：先加载数据一次，避免重复加载
    print("加载数据...")
    t_start = time.perf_counter()
    
    # 检查是否使用RAM磁盘（自动检测）
    ramdisk_path = None
    if isinstance(data_path, str):
        # 检查是否在RAM磁盘路径中
        if '/tmp/ramdisk' in data_path or '/dev/shm' in data_path:
            ramdisk_path = data_path
            print(f"  检测到RAM磁盘路径: {ramdisk_path}")
        elif os.path.exists('/tmp/ramdisk') and os.path.ismount('/tmp/ramdisk'):
            # 如果RAM磁盘已挂载，尝试查找文件
            source_file = Path(data_path).name
            ramdisk_file = Path('/tmp/ramdisk') / source_file
            if ramdisk_file.exists():
                ramdisk_path = str(ramdisk_file)
                print(f"  发现RAM磁盘中的文件，使用: {ramdisk_path}")
                print(f"  (原始路径: {data_path})")
    
    from dataset import load_data_from_npz, load_data_from_path
    
    # 检查是否有预加载的pickle文件（更快）
    pickle_path = None
    if isinstance(data_path, str):
        actual_path = ramdisk_path if ramdisk_path else data_path
        # 检查是否有对应的.pkl文件
        if actual_path.endswith('.npz'):
            pickle_path_candidate = actual_path.replace('.npz', '_preloaded.pkl')
            if os.path.exists(pickle_path_candidate):
                pickle_path = pickle_path_candidate
                print(f"  发现预加载文件，使用: {pickle_path}")
        elif actual_path.endswith('.pkl'):
            pickle_path = actual_path
    
    if isinstance(data_path, str):
        if pickle_path:
            # 使用预加载的pickle文件（最快）
            import pickle
            t_pickle_start = time.perf_counter()
            with open(pickle_path, 'rb') as f:
                raw_data = pickle.load(f)
            t_pickle = time.perf_counter()
            print(f"  ✓ 预加载文件加载完成，耗时: {format_time(t_pickle - t_pickle_start)}")
            
            # 检查是否是原始结构（all_data_dic），需要按data_category提取
            is_raw_structure = False
            if isinstance(raw_data, dict) and len(raw_data) > 0:
                first_subject = list(raw_data.values())[0]
                if isinstance(first_subject, dict) and 'default' in first_subject:
                    is_raw_structure = True
            
            if is_raw_structure:
                # 这是原始结构（all_data_dic），需要按data_category提取
                t_extract_start = time.perf_counter()
                data_dic = _extract_data_from_all_data_dic(raw_data, data_category, use_data_type)
                t_extract = time.perf_counter()
                print(f"  ✓ 主数据集提取完成（data_category={data_category}），耗时: {format_time(t_extract - t_extract_start)}")
            else:
                # 已经是处理后的格式，直接使用
                data_dic = raw_data
        else:
            # 使用原始npz文件
            actual_path = ramdisk_path if ramdisk_path else data_path
            if actual_path.endswith('.npz'):
                data_dic = load_data_from_npz(actual_path, data_category=data_category, use_data_type=use_data_type)
            else:
                data_dic = load_data_from_path(actual_path, use_data_type=use_data_type)
    else:
        # data_path 是字典（可能是空字典，表示跳过主数据集）
        data_dic = data_path
        if len(data_dic) == 0:
            print("  ⚠ 主数据集已跳过（为空），将只使用鲁棒性实验训练集数据")
    
    t_load = time.perf_counter()
    if len(data_dic) > 0:
        print(f"  ✓ 主数据集加载完成，耗时: {format_time(t_load - t_start)}")
    else:
        print(f"  ✓ 主数据集跳过完成，耗时: {format_time(t_load - t_start)}")
    
    # 加载扩充数据集（如果指定）
    exclude_train_dic = {}
    exclude_test_dic = {}
    if exclude_data_path is not None and exclude_data_path != "":
        print(f"加载扩充数据集: {exclude_data_path}")
        t_exclude_start = time.perf_counter()
        
        # 检查扩充数据集是否在RAM磁盘中
        exclude_ramdisk_path = None
        if '/tmp/ramdisk' in exclude_data_path or '/dev/shm' in exclude_data_path:
            exclude_ramdisk_path = exclude_data_path
        elif os.path.exists('/tmp/ramdisk') and os.path.ismount('/tmp/ramdisk'):
            source_file = Path(exclude_data_path).name
            ramdisk_file = Path('/tmp/ramdisk') / source_file
            if ramdisk_file.exists():
                exclude_ramdisk_path = str(ramdisk_file)
        
        # 加载扩充数据集
        exclude_actual_path = exclude_ramdisk_path if exclude_ramdisk_path else exclude_data_path
        
        # 检查是否是pickle文件
        if exclude_actual_path.endswith('.pkl'):
            import pickle
            t_pickle_start = time.perf_counter()
            with open(exclude_actual_path, 'rb') as f:
                exclude_raw_data = pickle.load(f)
            t_pickle = time.perf_counter()
            print(f"  ✓ 扩充数据集（pickle）加载完成，耗时: {format_time(t_pickle - t_pickle_start)}")
            
            # 检查是否是原始结构（all_data_dic），需要按data_category提取
            # 检查方法：如果第一个subject的数据包含'default'键，说明是原始结构
            is_raw_structure = False
            if isinstance(exclude_raw_data, dict) and len(exclude_raw_data) > 0:
                first_subject = list(exclude_raw_data.values())[0]
                if isinstance(first_subject, dict) and 'default' in first_subject:
                    is_raw_structure = True
            
            if is_raw_structure:
                # 这是原始结构（all_data_dic），需要按data_category提取
                t_extract_start = time.perf_counter()
                exclude_data_dic = _extract_data_from_all_data_dic(exclude_raw_data, data_category, use_data_type)
                t_extract = time.perf_counter()
                print(f"  ✓ 扩充数据集提取完成（data_category={data_category}），耗时: {format_time(t_extract - t_extract_start)}")
            else:
                # 已经是处理后的格式，直接使用
                exclude_data_dic = exclude_raw_data
        elif exclude_actual_path.endswith('.npz'):
            exclude_data_dic = load_data_from_npz(exclude_actual_path, data_category=data_category, use_data_type=use_data_type)
        else:
            exclude_data_dic = load_data_from_path(exclude_actual_path, use_data_type=use_data_type)
        
        # 对扩充数据集进行降采样（如果启用）
        if enable_downsample and downsample_factor > 1:
            from dataset import apply_downsample_to_data_dict
            exclude_data_dic = apply_downsample_to_data_dict(exclude_data_dic, downsample_factor)
        
        # 按照exclude_split_ratio划分扩充数据集
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
        
        if split_mode == 'by_subject':
            # 按subject划分
            exclude_subject_list = list(exclude_data_dic.keys())
            random.shuffle(exclude_subject_list)
            exclude_split_idx = int(len(exclude_subject_list) * exclude_split_ratio)
            exclude_train_subjects = set(exclude_subject_list[:exclude_split_idx])
            exclude_test_subjects = set(exclude_subject_list[exclude_split_idx:])
            
            exclude_train_dic = {sid: exclude_data_dic[sid] for sid in exclude_train_subjects}
            exclude_test_dic = {sid: exclude_data_dic[sid] for sid in exclude_test_subjects}
        else:
            # 全局划分：对每个人的数据都按照exclude_split_ratio划分
            for subject_id in exclude_data_dic.keys():
                data = exclude_data_dic[subject_id]['Data']
                labels = exclude_data_dic[subject_id]['GT']
                
                n_samples = len(data)
                indices = np.arange(n_samples)
                np.random.shuffle(indices)
                
                data_shuffled = data[indices]
                labels_shuffled = labels[indices]
                
                split_idx = int(n_samples * exclude_split_ratio)
                
                # 添加到训练集
                if split_idx > 0:
                    train_key = f"exclude_{subject_id}_train"
                    exclude_train_dic[train_key] = {
                        'Data': data_shuffled[:split_idx],
                        'GT': labels_shuffled[:split_idx]
                    }
                
                # 添加到测试集
                if split_idx < n_samples:
                    test_key = f"exclude_{subject_id}_test"
                    exclude_test_dic[test_key] = {
                        'Data': data_shuffled[split_idx:],
                        'GT': labels_shuffled[split_idx:]
                    }
        
        t_exclude_load = time.perf_counter()
        exclude_train_count = sum(len(v['Data']) for v in exclude_train_dic.values())
        exclude_test_count = sum(len(v['Data']) for v in exclude_test_dic.values())
        print(f"  ✓ 扩充数据集加载完成，耗时: {format_time(t_exclude_load - t_exclude_start)}")
        print(f"    扩充训练集: {len(exclude_train_dic)}个subject, {exclude_train_count}个样本")
        print(f"    扩充测试集: {len(exclude_test_dic)}个subject, {exclude_test_count}个样本")
    
    # 合并鲁棒性实验训练集（如果提供）
    if robustness_train_dic is not None and len(robustness_train_dic) > 0:
        print(f"合并鲁棒性实验训练集到主训练集...")
        robustness_train_count = sum(len(v['Data']) for v in robustness_train_dic.values())
        # 将鲁棒性实验训练集合并到exclude_train_dic
        for subject_id, subject_data in robustness_train_dic.items():
            # 使用特殊前缀避免与主数据集冲突
            robustness_key = f"robustness_{subject_id}"
            exclude_train_dic[robustness_key] = subject_data
        print(f"  ✓ 鲁棒性实验训练集已合并: {len(robustness_train_dic)}个subject, {robustness_train_count}个样本")
    
    # 合并鲁棒性实验测试集（如果提供）
    # robustness_test_dic 的格式是 {subcategory: {'Data': array, 'GT': array}}
    if robustness_test_dic is not None and len(robustness_test_dic) > 0:
        print(f"合并鲁棒性实验测试集到主测试集...")
        robustness_test_count = 0
        # 将鲁棒性实验测试集合并到exclude_test_dic
        for subcategory, subcategory_data in robustness_test_dic.items():
            if isinstance(subcategory_data, dict) and 'Data' in subcategory_data and 'GT' in subcategory_data:
                # 使用特殊前缀避免与主数据集冲突
                robustness_key = f"robustness_test_{subcategory}"
                exclude_test_dic[robustness_key] = subcategory_data
                robustness_test_count += len(subcategory_data['Data'])
        print(f"  ✓ 鲁棒性实验测试集已合并: {len(robustness_test_dic)}个子类别, {robustness_test_count}个样本")
    
    # 统一进行降采样（如果启用）
    if enable_downsample and downsample_factor > 1:
        t_downsample_start = time.perf_counter()
        from dataset import apply_downsample_to_data_dict
        data_dic = apply_downsample_to_data_dict(data_dic, downsample_factor)
        t_downsample = time.perf_counter()
        print(f"  ✓ 降采样完成，耗时: {format_time(t_downsample - t_downsample_start)}")
    
    if use_contrastive:
        # 对比学习模式
        print("使用对比学习模式...")
        
        # 检查是否已经存在对比学习权重，如果存在则跳过创建对比学习数据集
        skip_contrastive_dataset = False
        if use_pretrained_contrastive and output_dir is not None and backbone_name is not None:
            if input_channels is not None and base_channels is not None:
                # 先检查指定的路径
                if pretrained_contrastive_path:
                    pretrained_path = Path(pretrained_contrastive_path)
                    if pretrained_path.exists():
                        print(f"发现指定的对比学习权重路径: {pretrained_path}")
                        print("跳过创建对比学习数据集，直接使用标准数据集进行下游任务训练")
                        skip_contrastive_dataset = True
                
                # 如果指定路径不存在，检查默认路径
                if not skip_contrastive_dataset:
                    from utils.checkpoint_utils import get_contrastive_weights_path
                    weights_path = get_contrastive_weights_path(
                        output_dir, backbone_name, input_channels, base_channels,
                        contrastive_weights_dir, enable_downsample, downsample_factor
                    )
                    if weights_path.exists():
                        print(f"发现已存在的对比学习权重: {weights_path}")
                        print("跳过创建对比学习数据集，直接使用标准数据集进行下游任务训练")
                        skip_contrastive_dataset = True
                    else:
                        print(f"未找到对比学习权重文件: {weights_path}")
                        print("将创建对比学习数据集进行训练")
            else:
                print("警告: 无法检查对比学习权重（缺少input_channels或base_channels），将创建对比学习数据集")
        
        if not skip_contrastive_dataset:
            t_contrastive_start = time.perf_counter()
            train_dataset, val_dataset = create_contrastive_datasets(
                data_path_or_dic=data_dic,  # 使用已加载的数据字典
                split_ratio=split_ratio,
                split_mode=split_mode,
                random_seed=random_seed,
                pairs_per_sample=pairs_per_sample,
                use_data_type=use_data_type,
                enable_downsample=False,  # 已经降采样过了
                downsample_factor=downsample_factor,
                transform_train=aug_transform_train,
                transform_test=None,  # 验证集不使用数据增强
                exclude_train_dic=exclude_train_dic if exclude_train_dic else None,
                exclude_test_dic=exclude_test_dic if exclude_test_dic else None
            )
            t_contrastive_dataset = time.perf_counter()
            print(f"  ✓ 对比学习数据集创建完成，耗时: {format_time(t_contrastive_dataset - t_contrastive_start)}")
            
            t_dataloader_start = time.perf_counter()
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
            t_dataloader = time.perf_counter()
            print(f"  ✓ DataLoader创建完成，耗时: {format_time(t_dataloader - t_dataloader_start)}")
            
            print(f"对比学习训练集大小: {len(train_dataset)}")
            print(f"对比学习测试集大小: {len(val_dataset)}")
        else:
            # 跳过对比学习数据集创建，使用None作为占位符
            train_loader = None
            val_loader = None
        
        # 同时创建标准数据集用于下游任务
        t_standard_start = time.perf_counter()
        train_dataset_standard, val_dataset_standard = create_datasets(
            data_path_or_dic=data_dic,  # 使用已加载的数据字典
            split_ratio=split_ratio,
            split_mode=split_mode,
            random_seed=random_seed,
            use_data_type=use_data_type,
            enable_downsample=False,  # 已经降采样过了
            downsample_factor=downsample_factor,
            transform_train=aug_transform_train,
            transform_test=None,  # 验证集不使用数据增强
            exclude_train_dic=exclude_train_dic if exclude_train_dic else None,
            exclude_test_dic=exclude_test_dic if exclude_test_dic else None
        )
        t_standard_dataset = time.perf_counter()
        print(f"  ✓ 标准数据集创建完成，耗时: {format_time(t_standard_dataset - t_standard_start)}")
        
        t_standard_dataloader_start = time.perf_counter()
        train_loader_standard = DataLoader(
            train_dataset_standard,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        val_loader_standard = DataLoader(
            val_dataset_standard,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        t_standard_dataloader = time.perf_counter()
        print(f"  ✓ 标准DataLoader创建完成，耗时: {format_time(t_standard_dataloader - t_standard_dataloader_start)}")
        
        print(f"下游任务训练集大小: {len(train_dataset_standard)}")
        print(f"下游任务测试集大小: {len(val_dataset_standard)}")
        
        t_total = time.perf_counter()
        print(f"\n数据加载总耗时: {format_time(t_total - t_start)}")
        
        # 验证数据分割一致性（仅在创建了对比学习数据集时）
        if not skip_contrastive_dataset:
            _validate_data_split(train_dataset, val_dataset, train_dataset_standard, val_dataset_standard, split_mode)
        
        return train_loader, val_loader, train_loader_standard, val_loader_standard
    else:
        # 经典学习模式
        print("使用经典学习模式...")
        t_standard_start = time.perf_counter()
        train_dataset, val_dataset = create_datasets(
            data_path_or_dic=data_dic,  # 使用已加载的数据字典
            split_ratio=split_ratio,
            split_mode=split_mode,
            random_seed=random_seed,
            use_data_type=use_data_type,
            enable_downsample=False,  # 已经降采样过了
            downsample_factor=downsample_factor,
            transform_train=aug_transform_train,
            transform_test=None,  # 验证集不使用数据增强
            exclude_train_dic=exclude_train_dic if exclude_train_dic else None,
            exclude_test_dic=exclude_test_dic if exclude_test_dic else None
        )
        t_standard_dataset = time.perf_counter()
        print(f"  ✓ 数据集创建完成，耗时: {format_time(t_standard_dataset - t_standard_start)}")
        
        t_dataloader_start = time.perf_counter()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        t_dataloader = time.perf_counter()
        print(f"  ✓ DataLoader创建完成，耗时: {format_time(t_dataloader - t_dataloader_start)}")
        
        print(f"训练集大小: {len(train_dataset)}")
        print(f"测试集大小: {len(val_dataset)}")
        
        t_total = time.perf_counter()
        print(f"\n数据加载总耗时: {format_time(t_total - t_start)}")
        
        return train_loader, val_loader, None, None


def _validate_data_split(
    contrastive_train_dataset: Dataset,
    contrastive_val_dataset: Dataset,
    downstream_train_dataset: Dataset,
    downstream_val_dataset: Dataset,
    split_mode: str
):
    """
    验证数据分割一致性，确保没有数据泄露
    
    Args:
        contrastive_train_dataset: 对比学习训练集
        contrastive_val_dataset: 对比学习验证集
        downstream_train_dataset: 下游任务训练集
        downstream_val_dataset: 下游任务验证集
        split_mode: 分割模式
    """
    if split_mode != 'by_subject':
        return  # 只在by_subject模式下验证
    
    # 获取subject集合
    def get_subjects(dataset):
        if hasattr(dataset, 'subject_ids'):
            ids = dataset.subject_ids
            if hasattr(ids, 'tolist'):
                return set(ids.tolist())
            return set(ids)
        return set()
    
    contrastive_train_subjects = get_subjects(contrastive_train_dataset)
    downstream_train_subjects = get_subjects(downstream_train_dataset)
    contrastive_test_subjects = get_subjects(contrastive_val_dataset)
    downstream_test_subjects = get_subjects(downstream_val_dataset)
    
    # 验证：对比学习的训练集应该等于下游任务的训练集
    if contrastive_train_subjects != downstream_train_subjects:
        print("=" * 80)
        print("警告: 数据泄露检测！对比学习的训练集与下游任务的训练集不一致！")
        print(f"对比学习训练集subjects数量: {len(contrastive_train_subjects)}")
        print(f"下游任务训练集subjects数量: {len(downstream_train_subjects)}")
        print(f"差异subjects: {contrastive_train_subjects.symmetric_difference(downstream_train_subjects)}")
        print("=" * 80)
        raise ValueError("数据泄露：对比学习和下游任务使用了不同的训练集！")
    
    # 验证：对比学习的测试集应该等于下游任务的测试集
    if contrastive_test_subjects != downstream_test_subjects:
        print("=" * 80)
        print("警告: 数据泄露检测！对比学习的测试集与下游任务的测试集不一致！")
        print(f"对比学习测试集subjects数量: {len(contrastive_test_subjects)}")
        print(f"下游任务测试集subjects数量: {len(downstream_test_subjects)}")
        print(f"差异subjects: {contrastive_test_subjects.symmetric_difference(downstream_test_subjects)}")
        print("=" * 80)
        raise ValueError("数据泄露：对比学习和下游任务使用了不同的测试集！")
    
    # 验证：训练集和测试集应该互斥
    if contrastive_train_subjects & contrastive_test_subjects:
        print("=" * 80)
        print("警告: 数据泄露检测！训练集和测试集有重叠的subjects！")
        print(f"重叠subjects: {contrastive_train_subjects & contrastive_test_subjects}")
        print("=" * 80)
        raise ValueError("数据泄露：训练集和测试集有重叠！")
    
    print("=" * 80)
    print("✓ 数据分割验证通过：")
    print(f"  - 对比学习训练集subjects数量: {len(contrastive_train_subjects)}")
    print(f"  - 下游任务训练集subjects数量: {len(downstream_train_subjects)}")
    print(f"  - 对比学习测试集subjects数量: {len(contrastive_test_subjects)}")
    print(f"  - 下游任务测试集subjects数量: {len(downstream_test_subjects)}")
    print(f"  - 训练集和测试集互斥: ✓")
    print(f"  - 对比学习和下游任务使用相同的训练集: ✓")
    print("=" * 80)


def train_contrastive_phase(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    contrastive_epochs: int,
    contrastive_loss_type: str,
    contrastive_temperature: float,
    contrastive_margin: float,
    contrastive_learning_rate: float,
    contrastive_scheduler_factor: float,
    output_dir: Path,
    backbone_name: str,
    input_channels: int,
    base_channels: int,
    contrastive_weights_dir: str,
    use_pretrained_contrastive: bool,
    pretrained_contrastive_path: Optional[Union[str, Path]] = None,
    enable_downsample: bool = False,
    downsample_factor: int = 1,
    scheduler_config: Optional[Dict] = None,
    sbp_mean: float = 112.0,
    sbp_std: float = 14.0,
    dbp_mean: float = 71.0,
    dbp_std: float = 10.0,
    rnc_use_sbp: bool = True,
    rnc_use_dbp: bool = True,
    rnc_weight_mode: str = "inverse_rank",
    rnc_positive_selection_mode: str = "top_k",
    rnc_positive_ratio: float = 0.5
) -> List[Dict[str, float]]:
    """
    训练对比学习上游任务
    
    Returns:
        对比学习训练历史
    """
    print("\n开始对比学习训练...")
    print("=" * 80)
    
    # 检查是否使用先前的对比学习权重
    skip_contrastive_training = False
    if use_pretrained_contrastive:
        print(f"\n尝试加载先前的对比学习权重...")
        print(f"权重目录: {output_dir / contrastive_weights_dir}")
        if enable_downsample:
            print(f"期望的权重文件: {backbone_name}_in{input_channels}_base{base_channels}_ds{downsample_factor}.pth")
        else:
            print(f"期望的权重文件: {backbone_name}_in{input_channels}_base{base_channels}.pth")
        
        if load_contrastive_weights(
            model, output_dir, backbone_name, input_channels, base_channels,
            contrastive_weights_dir, enable_downsample, downsample_factor, device,
            pretrained_path=pretrained_contrastive_path
        ):
            print("成功加载对比学习权重，跳过对比学习训练，直接进入下游任务")
            skip_contrastive_training = True
            return []  # 空历史记录
        else:
            print("未找到匹配的对比学习权重，将重新进行对比学习训练")
    
    # 上游任务：对比学习（如果未加载权重）
    if skip_contrastive_training:
        return []
    
    print(f"\n阶段1: 上游任务（对比学习）- {contrastive_epochs} epochs")
    print("-" * 80)
    
    # 创建对比学习损失函数
    if contrastive_loss_type == 'triplet':
        contrastive_loss = TripletLoss(margin=contrastive_margin)
        use_triplet = True
        use_rnc = False
        print(f"使用Triplet Loss (margin={contrastive_margin})")
    elif contrastive_loss_type == 'rnc' or contrastive_loss_type == 'rank_n_contrast':
        contrastive_loss = RankNContrastLoss(
            temperature=contrastive_temperature,
            use_sbp=rnc_use_sbp,
            use_dbp=rnc_use_dbp,
            sbp_mean=sbp_mean,
            sbp_std=sbp_std,
            dbp_mean=dbp_mean,
            dbp_std=dbp_std,
            weight_mode=rnc_weight_mode,
            positive_selection_mode=rnc_positive_selection_mode,
            positive_ratio=rnc_positive_ratio
        )
        use_triplet = False
        use_rnc = True
        print(f"使用Rank-N-Contrast Loss (temperature={contrastive_temperature})")
        print(f"  使用SBP: {rnc_use_sbp}, 使用DBP: {rnc_use_dbp}")
        print(f"  权重模式: {rnc_weight_mode}")
        print(f"  正样本选择模式: {rnc_positive_selection_mode}")
        if rnc_positive_selection_mode == "top_k":
            print(f"  正样本比例: {rnc_positive_ratio}")
    else:
        contrastive_loss = NTXentLoss(temperature=contrastive_temperature)
        use_triplet = False
        use_rnc = False
        print(f"使用NT-Xent Loss (temperature={contrastive_temperature})")
    
    # 上游任务优化器（训练所有参数）
    contrastive_optimizer = optim.Adam(model.parameters(), lr=contrastive_learning_rate)
    
    # 创建对比学习阶段的调度器
    if scheduler_config is None:
        # 如果没有提供配置，使用旧的默认行为
        contrastive_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            contrastive_optimizer, mode='min', factor=contrastive_scheduler_factor, patience=10
        )
        print(f"对比学习学习率: {contrastive_learning_rate}")
        print(f"使用默认ReduceLROnPlateau调度器 (factor={contrastive_scheduler_factor})")
    else:
        contrastive_scheduler = create_scheduler_from_config(
            optimizer=contrastive_optimizer,
            scheduler_config=scheduler_config,
            epochs=contrastive_epochs,
            phase="contrastive"
        )
        contrastive_scheduler_type = scheduler_config.get('contrastive_scheduler_type', '')
        if contrastive_scheduler_type == "":
            contrastive_scheduler_type = scheduler_config.get('scheduler_type', 'reduce_on_plateau')
        print(f"对比学习学习率: {contrastive_learning_rate}")
        if contrastive_scheduler is not None:
            print(f"使用学习率调度器: {contrastive_scheduler_type}")
        else:
            print("未使用学习率调度器")
    
    contrastive_train_history = []
    
    epoch_pbar = tqdm(range(contrastive_epochs), desc='Contrastive Training', unit='epoch')
    for epoch in epoch_pbar:
        train_metrics = train_contrastive_epoch(
            model, train_loader, contrastive_loss, contrastive_optimizer,
            device, epoch+1, use_triplet, use_rnc
        )
        
        contrastive_train_history.append(train_metrics)
        
        epoch_pbar.set_postfix({
            'Loss': f'{train_metrics["loss"]:.4f}',
            'LR': f'{contrastive_optimizer.param_groups[0]["lr"]:.6f}'
        })
        
        # 对于ReduceLROnPlateau，在训练之后更新（使用训练损失）
        # 对于cosine scheduler，需要在optimizer.step()之后更新
        # 但train_contrastive_epoch内部已经调用了optimizer.step()，所以这里可以安全更新
        if contrastive_scheduler is not None:
            if isinstance(contrastive_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                step_scheduler(contrastive_scheduler, train_metrics['loss'])
            else:
                # 对于cosine scheduler，在optimizer.step()之后更新
                step_scheduler(contrastive_scheduler, None)
    
    print(f"\n上游任务完成！")
    
    # 保存对比学习权重
    print(f"\n保存对比学习权重...")
    save_contrastive_weights(
        model, output_dir, backbone_name, input_channels, base_channels,
        contrastive_weights_dir, enable_downsample, downsample_factor,
        additional_info={'contrastive_train_history': contrastive_train_history}
    )
    
    return contrastive_train_history


def setup_encoder_freeze_state(
    model: nn.Module,
    freeze_encoder: bool,
    freeze_threshold_sbp_mae: Optional[float],
    freeze_threshold_dbp_mae: Optional[float],
    learning_rate: float,
    unfreeze_learning_rate: Optional[float],
    epochs: int
) -> Tuple[bool, optim.Optimizer, str]:
    """
    设置encoder的初始冻结状态
    
    Returns:
        (initial_freeze_state, optimizer, description)
    """
    if freeze_encoder:
        description = f"\n阶段2: 下游任务（冻结编码器，训练encode之后的结构）- {epochs} epochs"
        initial_freeze_state = True
    else:
        if freeze_threshold_sbp_mae is not None and freeze_threshold_dbp_mae is not None:
            description = f"\n阶段2: 下游任务（动态冻结/解冻encoder，阈值: SBP MAE={freeze_threshold_sbp_mae}, DBP MAE={freeze_threshold_dbp_mae}）- {epochs} epochs"
            initial_freeze_state = True  # 初始状态：假设MAE很高，先冻结encoder
        else:
            description = f"\n阶段2: 下游任务（端到端微调，训练所有参数）- {epochs} epochs"
            initial_freeze_state = False
    
    print(description)
    print("-" * 80)
    
    optimizer = _create_optimizer_for_freeze_state(
        model, initial_freeze_state, learning_rate, unfreeze_learning_rate
    )
    
    return initial_freeze_state, optimizer, description


def _create_optimizer_for_freeze_state(
    model: nn.Module,
    should_freeze: bool,
    learning_rate: float,
    unfreeze_learning_rate: Optional[float]
) -> optim.Optimizer:
    """
    根据冻结状态创建优化器
    """
    if should_freeze:
        # 获取encoder之后需要训练的参数
        post_encode_params = list(model.get_post_encode_parameters())
        post_encode_param_ids = {id(p) for p in post_encode_params}
        
        # 冻结encoder参数，解冻encoder之后的部分
        for name, param in model.named_parameters():
            if id(param) in post_encode_param_ids:
                param.requires_grad = True
            else:
                param.requires_grad = False
        
        # 创建新的优化器（只优化encode之后的部分）
        return optim.Adam(post_encode_params, lr=learning_rate)
    else:
        # 不冻结任何参数，训练所有参数
        for name, param in model.named_parameters():
            param.requires_grad = True
        
        # 确定解冻时的学习率
        lr = unfreeze_learning_rate if unfreeze_learning_rate is not None else learning_rate
        
        # 创建新的优化器（优化所有参数）
        return optim.Adam(model.parameters(), lr=lr)


def should_freeze_encoder(
    freeze_encoder: bool,
    sbp_mae: float,
    dbp_mae: float,
    freeze_threshold_sbp_mae: Optional[float],
    freeze_threshold_dbp_mae: Optional[float],
    encoder_ever_unfrozen: bool
) -> bool:
    """
    根据MAE值判断是否需要冻结encoder
    """
    if freeze_encoder:
        return True  # 如果配置为始终冻结，则返回True
    if encoder_ever_unfrozen:
        return False  # 如果曾经解冻过，就永远不冻结
    if freeze_threshold_sbp_mae is None or freeze_threshold_dbp_mae is None:
        return False  # 如果没有设置阈值，则不冻结
    # 如果SBP MAE或DBP MAE高于阈值，则冻结encoder
    return sbp_mae > freeze_threshold_sbp_mae or dbp_mae > freeze_threshold_dbp_mae


def print_model_parameters_info(model: nn.Module, initial_freeze_state: bool):
    """
    打印模型参数信息
    """
    total_params = sum(p.numel() for p in model.parameters())
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数数量: {total_params:,}")
    print(f"冻结参数数量: {frozen_params:,}")
    print(f"训练参数数量: {trainable_params:,}")
    print(f"初始状态: {'冻结encoder' if initial_freeze_state else '解冻encoder（端到端训练）'}")
    
    # 显示训练的参数名称
    trainable_param_names = [name for name, param in model.named_parameters() if param.requires_grad]
    if len(trainable_param_names) > 0:
        print("训练的参数包括:")
        for name in trainable_param_names[:15]:  # 只显示前15个
            print(f"  - {name}")
        if len(trainable_param_names) > 15:
            print(f"  ... 还有 {len(trainable_param_names) - 15} 个参数")


def save_training_history(
    history: Dict[str, Any],
    output_dir: Path
):
    """
    保存训练历史
    """
    history_path = output_dir / 'history.json'
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)


def print_final_results(
    epochs: int,
    start_epoch: int,
    train_history: List[Dict[str, float]],
    val_history: List[Dict[str, float]],
    best_val_loss: float,
    final_optimizer: optim.Optimizer,
    use_best_model_for_evaluation: bool,
    output_dir: Path,
    device: torch.device
):
    """
    打印最终训练结果
    """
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
        best_checkpoint_path = output_dir / 'checkpoint_best.pth'
        if best_checkpoint_path.exists():
            try:
                checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
                print(f"✓ 成功加载最佳模型checkpoint")
                return checkpoint
            except Exception as e:
                print(f"警告: 加载最佳模型失败 ({e})，使用最后一个epoch的模型进行评估")
        else:
            print(f"警告: 最佳模型checkpoint不存在 ({best_checkpoint_path})，使用最后一个epoch的模型进行评估")
    else:
        print("\n使用最后一个epoch的模型进行评估...")
    
    return None
