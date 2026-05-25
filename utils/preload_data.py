#!/usr/bin/env python3
"""
预加载数据脚本：将npz文件预加载并保存为未压缩格式，加速后续加载

使用方法：
python utils/preload_data.py --input /tmp/ramdisk/data_dic_3.5hz_1.5_skip0_excludeTrue.npz --output /tmp/ramdisk/data_dic_preloaded.pkl

然后在config.toml中使用预加载的文件
"""

import argparse
import pickle
import numpy as np
import time
from pathlib import Path


def preload_npz_to_pickle(input_path: str, output_path: str, use_data_type: str = 'Channel'):
    """
    将npz文件预加载并保存为pickle格式（未压缩，加载更快）
    
    Args:
        input_path: 输入的npz文件路径
        output_path: 输出的pickle文件路径
        use_data_type: 数据类型，'Data' 或 'Channel'
    """
    print(f"预加载数据: {input_path}")
    print(f"输出文件: {output_path}")
    
    t_start = time.perf_counter()
    
    # 加载npz文件
    print("步骤1: 加载npz文件...")
    t_load = time.perf_counter()
    loaded_data = np.load(input_path, allow_pickle=True)
    all_data_dic = loaded_data['all_data_dic'].item()
    t_load_end = time.perf_counter()
    print(f"  ✓ 加载完成，耗时: {t_load_end - t_load:.2f}s")
    
    # 处理数据（归一化等）
    print("步骤2: 处理数据（归一化）...")
    t_process = time.perf_counter()
    from dataset import norm
    
    processed_data_dic = {}
    for subject_id, subject_data in all_data_dic.items():
        processed_data_dic[subject_id] = {}
        
        if 'default' in subject_data:
            default_data = subject_data['default']['Data']  # (n, 2, 480, 800)
            default_gt = subject_data['default']['GT']  # (n, 2)
            
            # 取第二个通道
            channel_data = default_data[:, 1, :, :]  # (n, 480, 800)
            
            # 归一化处理
            processed_data_dic[subject_id]['Data'] = norm(channel_data)
            processed_data_dic[subject_id]['GT'] = default_gt.astype(np.float32)
    
    t_process_end = time.perf_counter()
    print(f"  ✓ 处理完成，耗时: {t_process_end - t_process:.2f}s")
    
    # 保存为pickle格式（未压缩）
    print("步骤3: 保存为pickle格式...")
    t_save = time.perf_counter()
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(processed_data_dic, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    t_save_end = time.perf_counter()
    file_size = output_path_obj.stat().st_size / (1024 ** 3)
    print(f"  ✓ 保存完成，耗时: {t_save_end - t_save:.2f}s")
    print(f"  文件大小: {file_size:.2f} GB")
    
    t_total = time.perf_counter()
    print(f"\n总耗时: {t_total - t_start:.2f}s")
    print(f"预加载完成！现在可以使用: {output_path}")


def load_preloaded_pickle(pickle_path: str) -> dict:
    """
    加载预处理的pickle文件（快速加载）
    
    Args:
        pickle_path: pickle文件路径
        
    Returns:
        数据字典
    """
    t_start = time.perf_counter()
    with open(pickle_path, 'rb') as f:
        data_dic = pickle.load(f)
    t_end = time.perf_counter()
    print(f"  [load_preloaded_pickle] 加载耗时: {t_end - t_start:.2f}s")
    return data_dic


def main():
    parser = argparse.ArgumentParser(description='预加载npz文件为pickle格式')
    parser.add_argument('--input', type=str, required=True,
                        help='输入的npz文件路径')
    parser.add_argument('--output', type=str, required=True,
                        help='输出的pickle文件路径')
    parser.add_argument('--data-type', type=str, default='Channel',
                        choices=['Data', 'Channel'],
                        help='数据类型（默认: Channel）')
    
    args = parser.parse_args()
    
    preload_npz_to_pickle(args.input, args.output, args.data_type)


if __name__ == '__main__':
    main()
