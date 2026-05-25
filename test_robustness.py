"""
鲁棒性实验测试脚本：从pth文件加载训练好的模型，在指定数据类别上进行测试
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np

from utils.config_utils import load_config, get_model_loader
from utils.evaluation_utils import evaluate_test_set, calculate_error_distribution
from dataset import create_datasets, load_data_from_npz, norm, downsample_signal
from dataset import _WaveDatasetFromArrays
from models.backbone.lstmBP import get_device
from utils.logger import setup_logger


def load_model_from_checkpoint(
    checkpoint_path: str,
    config: Dict[str, Any],
    device: torch.device
) -> nn.Module:
    """
    从checkpoint文件加载模型
    
    Args:
        checkpoint_path: checkpoint文件路径（.pth文件）
        config: 配置字典
        device: 设备
        
    Returns:
        加载好权重的模型
    """
    print(f"从checkpoint加载模型: {checkpoint_path}")
    
    # 检查文件是否存在
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint文件不存在: {checkpoint_path}")
    
    # 获取backbone配置
    backbone_name = config['model']['backbone']
    backbone_config = config['backbone_config']['model']
    
    # 根据降采样配置调整signal_length
    enable_downsample = config['data'].get('enable_downsample', False)
    downsample_factor = config['data'].get('downsample_factor', 2)
    original_signal_length = 800
    if enable_downsample and downsample_factor > 1:
        adjusted_signal_length = original_signal_length // downsample_factor
        backbone_config['signal_length'] = adjusted_signal_length
        print(f"调整signal_length: {original_signal_length} -> {adjusted_signal_length} (降采样倍率={downsample_factor})")
    else:
        if 'signal_length' not in backbone_config:
            backbone_config['signal_length'] = original_signal_length
    
    # 创建模型
    model_loader = get_model_loader(backbone_name)
    model = model_loader(backbone_config, device=device)
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 检查checkpoint中是否有model_state_dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✓ 成功加载模型权重")
    else:
        # 如果没有model_state_dict，尝试直接加载（可能是只保存了state_dict）
        try:
            model.load_state_dict(checkpoint)
            print("✓ 成功加载模型权重（直接加载state_dict）")
        except Exception as e:
            raise ValueError(f"无法从checkpoint加载模型权重: {e}")
    
    model.eval()
    return model


def find_checkpoint_path(
    config: Dict[str, Any],
    output_dir: Path
) -> str:
    """
    根据配置查找checkpoint路径
    
    Args:
        config: 配置字典
        output_dir: 输出目录
        
    Returns:
        checkpoint文件路径
    """
    robustness_config = config.get('robustness', {})
    checkpoint_path = robustness_config.get('checkpoint_path', '')
    
    # 如果指定了checkpoint路径
    if checkpoint_path:
        # 如果是绝对路径，直接使用
        if os.path.isabs(checkpoint_path):
            if os.path.exists(checkpoint_path):
                return checkpoint_path
            else:
                raise FileNotFoundError(f"指定的checkpoint文件不存在: {checkpoint_path}")
        # 如果是相对路径，尝试相对于output_dir
        else:
            full_path = output_dir / checkpoint_path
            if full_path.exists():
                return str(full_path)
            # 如果相对于output_dir不存在，尝试作为绝对路径
            elif os.path.exists(checkpoint_path):
                return checkpoint_path
            else:
                raise FileNotFoundError(f"指定的checkpoint文件不存在: {checkpoint_path} 或 {full_path}")
    
    # 如果没有指定checkpoint路径，自动查找
    use_best_model = config['checkpoint'].get('use_best_model_for_evaluation', True)
    
    # 查找所有带时间戳的checkpoint目录
    model_pkl_dir = output_dir / 'model_pkl'
    if not model_pkl_dir.exists():
        raise FileNotFoundError(f"找不到checkpoint目录: {model_pkl_dir}")
    
    # 获取所有时间戳目录，按时间排序（最新的在前）
    timestamp_dirs = sorted([d for d in model_pkl_dir.iterdir() if d.is_dir()], reverse=True)
    
    if not timestamp_dirs:
        raise FileNotFoundError(f"在 {model_pkl_dir} 中找不到任何checkpoint目录")
    
    # 使用最新的时间戳目录
    latest_dir = timestamp_dirs[0]
    
    if use_best_model:
        checkpoint_file = latest_dir / 'checkpoint_best.pth'
        if not checkpoint_file.exists():
            # 如果最佳模型不存在，尝试使用最新模型
            checkpoint_file = latest_dir / 'checkpoint_latest.pth'
            if not checkpoint_file.exists():
                raise FileNotFoundError(f"找不到checkpoint文件: {checkpoint_file}")
            print(f"警告: 最佳模型不存在，使用最新模型: {checkpoint_file}")
        else:
            print(f"自动找到最佳模型: {checkpoint_file}")
    else:
        checkpoint_file = latest_dir / 'checkpoint_latest.pth'
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"找不到checkpoint文件: {checkpoint_file}")
        print(f"自动找到最新模型: {checkpoint_file}")
    
    return str(checkpoint_file)


def test_robustness(
    config_path: Optional[str] = None
):
    """
    鲁棒性实验测试主函数
    
    Args:
        config_path: 配置文件路径，如果为None则使用默认路径
    """
    # 设置日志记录器
    logger = setup_logger(output_dir=None)
    
    try:
        # 加载配置
        print("从配置文件加载参数...")
        config = load_config(config_path)
        
        # 检查是否启用鲁棒性实验
        robustness_config = config.get('robustness', {})
        if not robustness_config.get('enable', False):
            print("警告: 鲁棒性实验未启用（robustness.enable = false）")
            print("如果需要进行鲁棒性实验，请在配置文件中设置 robustness.enable = true")
            return
        
        # 从配置文件获取参数
        data_path = config['data']['data_path']
        output_dir = Path(config['data']['output_dir'])
        use_data_type = config['data'].get('data_type', 'Channel')
        enable_downsample = config['data'].get('enable_downsample', False)
        downsample_factor = config['data'].get('downsample_factor', 2)
        batch_size = config['training']['batch_size']
        num_workers = config['training']['num_workers']
        random_seed = config['data'].get('random_seed', 7)
        split_mode = config['data'].get('split_mode', 'global')
        
        # 从robustness配置中获取参数
        data_category = robustness_config.get('data_category', '设备')
        robustness_split_ratio = robustness_config.get('robustness_split_ratio', 0.0)
        oh_data_path = robustness_config.get('oh_data_path', '/tmp/ramdisk/oh_robustness_data.pkl')
        
        # 查找checkpoint路径
        checkpoint_path = find_checkpoint_path(config, output_dir)
        
        # 血压归一化参数
        sbp_mean = config['training'].get('sbp_mean', 110.0)
        sbp_std = config['training'].get('sbp_std', 7.0)
        dbp_mean = config['training'].get('dbp_mean', 70.0)
        dbp_std = config['training'].get('dbp_std', 5.0)
        
        # 处理device
        device_str = config['device'].get('device')
        if device_str == "":
            device_str = None
        device = get_device(device_str)
        print(f"使用设备: {device}")
        
        print(f"\n鲁棒性实验配置:")
        print(f"  数据路径: {data_path}")
        print(f"  数据类别: {data_category}")
        print(f"  划分比例: {robustness_split_ratio} (0.0表示全部作为测试集)")
        print(f"  数据类型: {use_data_type}")
        print(f"  降采样: {enable_downsample}, 倍率: {downsample_factor}")
        
        # 加载模型
        model = load_model_from_checkpoint(checkpoint_path, config, device)
        
        # 加载数据字典以获取所有子类别
        print("\n加载数据...")
        
        # 特殊处理OH数据集
        if data_category == "OH":
            if not oh_data_path:
                oh_data_path = "/tmp/ramdisk/oh_robustness_data.pkl"
            
            import pickle
            import os
            if not os.path.exists(oh_data_path):
                raise FileNotFoundError(f"OH数据集文件不存在: {oh_data_path}")
            
            print(f"从 {oh_data_path} 加载OH数据集...")
            with open(oh_data_path, 'rb') as f:
                data_dic = pickle.load(f)
            
            # 验证数据格式
            if not isinstance(data_dic, dict):
                raise ValueError("OH数据集格式错误：应该是字典格式")
            
            # 应用降采样（如果启用）
            if enable_downsample and downsample_factor > 1:
                for subject_id in data_dic.keys():
                    if 'subcategories' in data_dic[subject_id]:
                        for subcategory in data_dic[subject_id]['subcategories'].keys():
                            data_dic[subject_id]['subcategories'][subcategory]['Data'] = downsample_signal(
                                data_dic[subject_id]['subcategories'][subcategory]['Data'],
                                downsample_factor,
                                axis=-1
                            )
            
            print(f"成功加载OH数据集，包含 {len(data_dic)} 个subject")
        
        elif data_path.endswith('.npz'):
            data_dic = load_data_from_npz(data_path, data_category=data_category, use_data_type=use_data_type)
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
                # 提取数据
                data_dic = {}
                for subject_id, subject_data in raw_data.items():
                    if subject_id not in data_dic:
                        data_dic[subject_id] = {}
                    
                    if data_category in subject_data:
                        category_data = subject_data[data_category]
                        if 'subcategories' not in data_dic[subject_id]:
                            data_dic[subject_id]['subcategories'] = {}
                        
                        for subcategory, subcategory_dict in category_data.items():
                            if not isinstance(subcategory_dict, dict) or 'Data' not in subcategory_dict:
                                continue
                            
                            subcategory_data = subcategory_dict['Data']
                            subcategory_gt = subcategory_dict['GT']
                            channel_data = subcategory_data[:, 1, :, :]
                            
                            # 应用降采样（如果启用）
                            if enable_downsample and downsample_factor > 1:
                                channel_data = downsample_signal(channel_data, downsample_factor, axis=-1)
                            
                            data_dic[subject_id]['subcategories'][subcategory] = {
                                'Data': channel_data,
                                'GT': subcategory_gt.astype(np.float32)
                            }
            else:
                data_dic = raw_data
        else:
            # 使用create_datasets加载，然后提取数据字典
            train_dataset, test_dataset = create_datasets(
                data_path_or_dic=data_path,
                split_ratio=0.7,
                split_mode=split_mode,
                random_seed=random_seed,
                transform_train=None,
                transform_test=None,
                use_data_type=use_data_type,
                enable_downsample=enable_downsample,
                downsample_factor=downsample_factor,
                data_category=data_category,
                robustness_split_ratio=robustness_split_ratio
            )
            # 如果数据已经合并，无法获取子类别，使用整体测试
            print("警告: 无法获取子类别信息，使用整体测试")
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True if device.type == 'cuda' else False
            )
            test_metrics = evaluate_test_set(
                model, test_loader, device,
                sbp_mean=sbp_mean, sbp_std=sbp_std,
                dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            error_stats = calculate_error_distribution(
                model, test_loader, device,
                sbp_mean=sbp_mean, sbp_std=sbp_std,
                dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            print("\n" + "=" * 80)
            print("鲁棒性实验测试结果（整体）")
            print("=" * 80)
            print(f"数据类别: {data_category}")
            print(f"测试集样本数: {test_metrics['total_samples']}")
            print("\n" + "-" * 80)
            print("测试集评估结果:")
            print(f"SBP - MAE: {test_metrics['sbp_mae']:.4f} mmHg, ME: {test_metrics['sbp_me']:.4f} mmHg, STD: {test_metrics['sbp_std']:.4f} mmHg")
            print(f"DBP - MAE: {test_metrics['dbp_mae']:.4f} mmHg, ME: {test_metrics['dbp_me']:.4f} mmHg, STD: {test_metrics['dbp_std']:.4f} mmHg")
            print("=" * 80)
            return
        
        # 获取所有子类别
        all_subcategories = set()
        for subject_id in data_dic.keys():
            if 'subcategories' in data_dic[subject_id]:
                all_subcategories.update(data_dic[subject_id]['subcategories'].keys())
        
        if not all_subcategories:
            print("警告: 未找到任何子类别，使用整体测试")
            train_dataset, test_dataset = create_datasets(
                data_path_or_dic=data_path,
                split_ratio=0.7,
                split_mode=split_mode,
                random_seed=random_seed,
                transform_train=None,
                transform_test=None,
                use_data_type=use_data_type,
                enable_downsample=enable_downsample,
                downsample_factor=downsample_factor,
                data_category=data_category,
                robustness_split_ratio=robustness_split_ratio
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True if device.type == 'cuda' else False
            )
            test_metrics = evaluate_test_set(
                model, test_loader, device,
                sbp_mean=sbp_mean, sbp_std=sbp_std,
                dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            error_stats = calculate_error_distribution(
                model, test_loader, device,
                sbp_mean=sbp_mean, sbp_std=sbp_std,
                dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            print("\n" + "=" * 80)
            print("鲁棒性实验测试结果（整体）")
            print("=" * 80)
            print(f"数据类别: {data_category}")
            print(f"测试集样本数: {test_metrics['total_samples']}")
            print("\n" + "-" * 80)
            print("测试集评估结果:")
            print(f"SBP - MAE: {test_metrics['sbp_mae']:.4f} mmHg, ME: {test_metrics['sbp_me']:.4f} mmHg, STD: {test_metrics['sbp_std']:.4f} mmHg")
            print(f"DBP - MAE: {test_metrics['dbp_mae']:.4f} mmHg, ME: {test_metrics['dbp_me']:.4f} mmHg, STD: {test_metrics['dbp_std']:.4f} mmHg")
            print("=" * 80)
            return
        
        # 对每个子类别单独测试
        all_subcategories = sorted(list(all_subcategories))
        print(f"\n找到 {len(all_subcategories)} 个子类别: {all_subcategories}")
        print("\n" + "=" * 80)
        print("开始对每个子类别单独测试...")
        print("=" * 80)
        
        all_results = []
        
        for subcategory in all_subcategories:
            print(f"\n{'='*80}")
            print(f"测试子类别: {subcategory}")
            print(f"{'='*80}")
            
            # 收集该子类别的所有数据
            subcategory_data_list = []
            subcategory_label_list = []
            
            for subject_id in data_dic.keys():
                if 'subcategories' in data_dic[subject_id]:
                    if subcategory in data_dic[subject_id]['subcategories']:
                        subcategory_data = data_dic[subject_id]['subcategories'][subcategory]['Data']
                        subcategory_labels = data_dic[subject_id]['subcategories'][subcategory]['GT']
                        
                        # 归一化数据
                        subcategory_data = norm(subcategory_data)
                        
                        subcategory_data_list.append(subcategory_data)
                        subcategory_label_list.append(subcategory_labels)
            
            if not subcategory_data_list:
                print(f"警告: 子类别 {subcategory} 没有数据，跳过")
                continue
            
            # 合并数据
            subcategory_data = np.concatenate(subcategory_data_list, axis=0)
            subcategory_labels = np.concatenate(subcategory_label_list, axis=0)
            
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
            
            # 测试
            subcategory_metrics = evaluate_test_set(
                model, subcategory_loader, device,
                sbp_mean=sbp_mean, sbp_std=sbp_std,
                dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            
            subcategory_error_stats = calculate_error_distribution(
                model, subcategory_loader, device,
                sbp_mean=sbp_mean, sbp_std=sbp_std,
                dbp_mean=dbp_mean, dbp_std=dbp_std
            )
            
            # 保存结果
            result = {
                'subcategory': subcategory,
                'metrics': subcategory_metrics,
                'error_stats': subcategory_error_stats
            }
            all_results.append(result)
            
            # 打印结果
            print(f"\n{'─'*80}")
            print(f"子类别 {subcategory} 测试结果:")
            print(f"{'─'*80}")
            print(f"SBP - MAE: {subcategory_metrics['sbp_mae']:.4f} mmHg, ME: {subcategory_metrics['sbp_me']:.4f} mmHg, STD: {subcategory_metrics['sbp_std']:.4f} mmHg")
            print(f"DBP - MAE: {subcategory_metrics['dbp_mae']:.4f} mmHg, ME: {subcategory_metrics['dbp_me']:.4f} mmHg, STD: {subcategory_metrics['dbp_std']:.4f} mmHg")
            print(f"\nSBP误差分布:")
            print(f"  误差 < 5 mmHg:  {subcategory_error_stats['sbp_lt_5']:.2f}% ({int(subcategory_error_stats['sbp_lt_5'] * subcategory_error_stats['total_samples'] / 100)}/{subcategory_error_stats['total_samples']})")
            print(f"  误差 < 10 mmHg: {subcategory_error_stats['sbp_lt_10']:.2f}% ({int(subcategory_error_stats['sbp_lt_10'] * subcategory_error_stats['total_samples'] / 100)}/{subcategory_error_stats['total_samples']})")
            print(f"  误差 < 15 mmHg: {subcategory_error_stats['sbp_lt_15']:.2f}% ({int(subcategory_error_stats['sbp_lt_15'] * subcategory_error_stats['total_samples'] / 100)}/{subcategory_error_stats['total_samples']})")
            print(f"\nDBP误差分布:")
            print(f"  误差 < 5 mmHg:  {subcategory_error_stats['dbp_lt_5']:.2f}% ({int(subcategory_error_stats['dbp_lt_5'] * subcategory_error_stats['total_samples'] / 100)}/{subcategory_error_stats['total_samples']})")
            print(f"  误差 < 10 mmHg: {subcategory_error_stats['dbp_lt_10']:.2f}% ({int(subcategory_error_stats['dbp_lt_10'] * subcategory_error_stats['total_samples'] / 100)}/{subcategory_error_stats['total_samples']})")
            print(f"  误差 < 15 mmHg: {subcategory_error_stats['dbp_lt_15']:.2f}% ({int(subcategory_error_stats['dbp_lt_15'] * subcategory_error_stats['total_samples'] / 100)}/{subcategory_error_stats['total_samples']})")
        
        # 打印汇总结果
        print("\n" + "=" * 80)
        print("所有子类别测试结果汇总")
        print("=" * 80)
        print(f"数据类别: {data_category}")
        print(f"子类别数量: {len(all_results)}")
        print("\n" + "-" * 80)
        print(f"{'子类别':<20} {'样本数':<10} {'SBP MAE':<12} {'DBP MAE':<12} {'SBP <10':<12} {'DBP <10':<12}")
        print("-" * 80)
        for result in all_results:
            subcategory = result['subcategory']
            metrics = result['metrics']
            error_stats = result['error_stats']
            print(f"{subcategory:<20} {metrics['total_samples']:<10} {metrics['sbp_mae']:<12.4f} {metrics['dbp_mae']:<12.4f} {error_stats['sbp_lt_10']:<12.2f} {error_stats['dbp_lt_10']:<12.2f}")
        print("=" * 80)
        
    finally:
        # 关闭日志记录器
        logger.close()


def main():
    parser = argparse.ArgumentParser(description='鲁棒性实验测试脚本（从配置文件读取所有参数）')
    
    # 可选参数
    parser.add_argument('--config', type=str, default="configs/config.toml",
                        help='配置文件路径（TOML格式），如果不指定则使用configs/config.toml')
    
    args = parser.parse_args()
    
    test_robustness(config_path=args.config)


if __name__ == '__main__':
    main()
