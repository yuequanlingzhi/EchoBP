import numpy as np
import os
import gc
import queue
import threading
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

def get_diff(base_information, information):
    """找到两个 information 字典中第一个不同的键"""
    for k, v in base_information.items():
        if k in information.keys() and information[k] != v:
            return k
    return ""

def scan_subject_informations(dir_path):
    """
    扫描所有文件，收集每个 subject 的所有 information，判断哪些 subject 有多个 information
    
    Returns:
        dict: {subject_name: [information1, information2, ...]} 的字典
    """
    subject_informations = {}
    file_list = os.listdir(dir_path)
    
    for file_name in file_list:
        subject_name = file_name.split("_")[0]
        file_path = os.path.join(dir_path, file_name)
        
        try:
            raw_data = np.load(file_path, allow_pickle=True)
            for split_name in raw_data.keys():
                data = raw_data[split_name].item()
                information = data['information']
                
                if subject_name not in subject_informations:
                    subject_informations[subject_name] = []
                
                # 将 information 转换为可哈希的格式（使用元组）来判断是否已存在
                info_tuple = tuple(sorted(information.items()))
                existing_tuples = [tuple(sorted(info.items())) for info in subject_informations[subject_name]]
                if info_tuple not in existing_tuples:
                    subject_informations[subject_name].append(information)
            
            del raw_data
        except Exception as e:
            print(f"扫描文件 {file_name} 时出错: {e}")
            continue
    
    return subject_informations

def pad_wave_to_shape(wave, target_shape):
    """
    将wave补零到目标形状
    
    Args:
        wave: numpy数组，当前wave数据
        target_shape: 目标形状元组
    
    Returns:
        补零后的wave数组
    """
    wave = np.array(wave)
    if wave.shape == target_shape:
        return wave
    
    # 检查维度是否匹配（除了最后一个维度）
    if len(wave.shape) != len(target_shape):
        raise ValueError(f"维度不匹配: wave形状 {wave.shape}, 目标形状 {target_shape}")
    
    # 检查前面的维度是否一致
    for i in range(len(target_shape) - 1):
        if wave.shape[i] != target_shape[i]:
            raise ValueError(f"维度 {i} 不匹配: wave形状 {wave.shape}, 目标形状 {target_shape}")
    
    # 如果最后一个维度小于目标长度，进行补零
    if wave.shape[-1] < target_shape[-1]:
        pad_width = [(0, 0)] * (len(wave.shape) - 1) + [(0, target_shape[-1] - wave.shape[-1])]
        wave = np.pad(wave, pad_width, mode='constant', constant_values=0)
    elif wave.shape[-1] > target_shape[-1]:
        # 如果大于目标长度，截断
        slices = [slice(None)] * (len(wave.shape) - 1) + [slice(0, target_shape[-1])]
        wave = wave[tuple(slices)]
    
    return wave

def process_single_file(file_path, file_name, best_score_thr, default_skip=27, exclude_name=None, subject_has_multiple_infos=False):
    """
    处理单个文件，返回该文件处理后的数据字典
    
    Args:
        file_path: 文件路径
        file_name: 文件名
        best_score_thr: best_score 阈值
        default_skip: 在 default 模式下跳过前 N 个样本，默认为27
        exclude_name: 排除的 subject_name 列表，这些 subject 的 default 数据不会被读取
        subject_has_multiple_infos: 该 subject 是否有多个 information（跨文件）
    """
    subject_name = file_name.split("_")[0]
    file_result = {subject_name: {}}
    
    # 检查是否在排除列表中
    if exclude_name is None:
        exclude_name = []
    should_exclude_default = subject_name in exclude_name
    
    raw_data = np.load(file_path, allow_pickle=True)
    
    # 第一步：通过文件名判断是否是 default 模式
    # 如果文件名分割后的第二部分是 "1"，则是 default 模式
    file_parts = file_name.split("_")
    is_default = (len(file_parts) > 1 and file_parts[1] == "1")
    
    # 扫描所有 information，确定 state_key 和可能的 state 值
    informations = []
    for split_name in raw_data.keys():
        data = raw_data[split_name].item()
        information = data['information']
        informations.append(information)
    
    # 第二步：根据模式初始化数据结构
    if is_default:
        # Default 模式：始终初始化 default 数据结构（即使被排除，也要保留0长度数据）
        file_result[subject_name]['default'] = {
            'Data': [],
            'GT': []
        }
        
        # 如果该 subject 有多个 information（跨文件），在 default 模式下也初始化"测量次数"和"时段"的 state_key
        if subject_has_multiple_infos:
            # 初始化"测量次数"的 state_key（1, 2, 3）
            if '测量次数' not in file_result[subject_name]:
                file_result[subject_name]['测量次数'] = {}
            for measure_count in [1, 2, 3]:
                if measure_count not in file_result[subject_name]['测量次数']:
                    file_result[subject_name]['测量次数'][measure_count] = {
                        'Data': [],
                        'GT': []
                    }
            
            # 初始化"时段"的 state_key（"早上"、"下午"、"晚上"）
            if '时段' not in file_result[subject_name]:
                file_result[subject_name]['时段'] = {}
            for time_period in ['早上', '下午', '晚上']:
                if time_period not in file_result[subject_name]['时段']:
                    file_result[subject_name]['时段'][time_period] = {
                        'Data': [],
                        'GT': []
                    }
        
        # 释放不再需要的 informations 列表
        del informations
    else:
        # 非 default 模式：找到 state_key 和所有可能的 state 值
        state_key = None
        state_values = set()
        
        # 找到第一个不同的键作为 state_key（排除"测量次数"和"时段"，因为它们会单独处理）
        if len(informations) > 1:
            base_info = informations[0]
            for info in informations[1:]:
                diff_key = get_diff(base_info, info)
                # 跳过"测量次数"和"时段"，它们会作为跨文件的 state_key 单独处理
                if diff_key and diff_key not in ['测量次数', '时段']:
                    state_key = diff_key
                    break
        
        # 如果找到了 state_key，收集所有可能的 state 值
        if state_key:
            for info in informations:
                if state_key in info:
                    state_values.add(info[state_key])
            
            # 初始化数据结构：为每个 state 值创建空列表
            file_result[subject_name][state_key] = {}
            for state_value in state_values:
                file_result[subject_name][state_key][state_value] = {
                    'Data': [],
                    'GT': []
                }
            # 释放不再需要的中间变量
            del state_values
        
        # 如果该 subject 有多个 information（跨文件），初始化"测量次数"和"时段"的 state_key
        if subject_has_multiple_infos:
            # 初始化"测量次数"的 state_key（1, 2, 3）
            if '测量次数' not in file_result[subject_name]:
                file_result[subject_name]['测量次数'] = {}
            for measure_count in [1, 2, 3]:
                if measure_count not in file_result[subject_name]['测量次数']:
                    file_result[subject_name]['测量次数'][measure_count] = {
                        'Data': [],
                        'GT': []
                    }
            
            # 初始化"时段"的 state_key（"早上"、"下午"、"晚上"）
            if '时段' not in file_result[subject_name]:
                file_result[subject_name]['时段'] = {}
            for time_period in ['早上', '下午', '晚上']:
                if time_period not in file_result[subject_name]['时段']:
                    file_result[subject_name]['时段'][time_period] = {
                        'Data': [],
                        'GT': []
                    }
        
        # 如果没有找到任何 state_key 且没有跨文件的 state_key，可能是所有 information 都相同
        if not state_key and not subject_has_multiple_infos:
            del informations, raw_data
            return None
        
        # 释放 informations 列表（已不再需要）
        del informations
    
    # 第三步：遍历数据，根据模式填充数据
    # 保存第一个wave的形状，用于创建空数组（如果所有数据都被过滤）
    first_wave_shape = None
    
    for split_idx, split_name in enumerate(raw_data.keys()):
        data = raw_data[split_name].item()
        # 处理 GT 数据：可能是字典或数组
        gt_data = data['GT']
        if isinstance(gt_data, dict):
            # 如果是字典，提取 sbp 和 dbp
            GT = np.array([gt_data['sbp'], gt_data['dbp']])
        else:
            # 如果是数组或其他类型，转换为数组
            GT = np.array(gt_data)
            # 确保是形状为 (2,) 的数组
            if GT.ndim == 2:
                # 如果是 (n, 2) 形状，取第一行
                GT = GT[0]
            elif GT.ndim == 0 or len(GT) < 2:
                raise ValueError(f"无法解析 GT 数据格式: {type(gt_data)}, 形状: {GT.shape}, 值: {GT}")
            # 确保是 (2,) 形状
            GT = GT[:2] if len(GT) > 2 else GT
        
        information = data['information']
        wave = data['data']
        best_score = data['best_score']
        
        # 确保wave是numpy数组
        wave = np.array(wave)
        
        # 保存第一个wave的形状
        if first_wave_shape is None:
            first_wave_shape = wave.shape
        
        if is_default:
            # Default 模式：如果 subject_name 在 exclude_name 中，跳过 default 数据的处理
            if should_exclude_default:
                continue
            # 先跳过前 default_skip 个样本，然后应用 best_score_thr 过滤低质量数据
            if split_idx < default_skip:
                continue
            # 应用 best_score_thr 过滤低质量数据
            if best_score < best_score_thr:
                continue
            # 直接添加到 default
            file_result[subject_name]['default']['Data'].append(wave)
            file_result[subject_name]['default']['GT'].append(GT)
            
            # 如果该 subject 有多个 information（跨文件），同时填充"测量次数"和"时段"
            if subject_has_multiple_infos:
                # 填充"测量次数"
                if '测量次数' in information:
                    measure_count = information['测量次数']
                    if measure_count in file_result[subject_name]['测量次数']:
                        file_result[subject_name]['测量次数'][measure_count]['Data'].append(wave)
                        file_result[subject_name]['测量次数'][measure_count]['GT'].append(GT)
                
                # 填充"时段"
                if '时段' in information:
                    time_period = information['时段']
                    if time_period in file_result[subject_name]['时段']:
                        file_result[subject_name]['时段'][time_period]['Data'].append(wave)
                        file_result[subject_name]['时段'][time_period]['GT'].append(GT)
        else:
            # 非 default 模式：不应用 score 过滤，保留所有数据
            # 根据当前 information 的 state_key 值添加到对应位置
            if state_key and state_key in information:
                state_value = information[state_key]
                if state_value in file_result[subject_name][state_key]:
                    file_result[subject_name][state_key][state_value]['Data'].append(wave)
                    file_result[subject_name][state_key][state_value]['GT'].append(GT)
            
            # 如果该 subject 有多个 information（跨文件），同时填充"测量次数"和"时段"
            if subject_has_multiple_infos:
                # 填充"测量次数"
                if '测量次数' in information:
                    measure_count = information['测量次数']
                    if measure_count in file_result[subject_name]['测量次数']:
                        file_result[subject_name]['测量次数'][measure_count]['Data'].append(wave)
                        file_result[subject_name]['测量次数'][measure_count]['GT'].append(GT)
                
                # 填充"时段"
                if '时段' in information:
                    time_period = information['时段']
                    if time_period in file_result[subject_name]['时段']:
                        file_result[subject_name]['时段'][time_period]['Data'].append(wave)
                        file_result[subject_name]['时段'][time_period]['GT'].append(GT)
    
    # 第四步：将列表转换为 numpy 数组
    if is_default:
        if 'default' in file_result[subject_name] and len(file_result[subject_name]['default']['Data']) > 0:
            # 如果有数据，转换为 numpy 数组
            # 先检查所有wave的形状是否一致，如果不一致则进行补零
            data_list = file_result[subject_name]['default']['Data']
            shapes = [w.shape if isinstance(w, np.ndarray) else np.array(w).shape for w in data_list]
            if len(set(shapes)) > 1:
                # 形状不一致，进行补零处理
                shape_counts = {}
                for s in shapes:
                    shape_counts[s] = shape_counts.get(s, 0) + 1
                print(f"警告: 文件 {file_name} 中 default 模式的 wave 数据形状不一致，进行补零处理")
                print(f"  形状统计: {shape_counts}")
                print(f"  期望形状: {first_wave_shape}")
                # 将所有wave补零到期望形状
                data_list = [pad_wave_to_shape(w, first_wave_shape) for w in data_list]
            file_result[subject_name]['default']['Data'] = np.array(data_list)
            file_result[subject_name]['default']['GT'] = np.array(file_result[subject_name]['default']['GT'])
        else:
            # 如果没有数据（包括被排除的情况），保留空的 default 结构（0长度数组），避免训练时出现 KeyError
            # 使用第一个wave的形状来创建空数组，保持数据结构一致性
            if first_wave_shape is not None:
                # 创建形状为 (0, *wave_shape) 的空数组
                empty_data_shape = (0,) + first_wave_shape
                file_result[subject_name]['default']['Data'] = np.empty(empty_data_shape, dtype=np.float32)
                file_result[subject_name]['default']['GT'] = np.empty((0, 2), dtype=np.float32)
            else:
                # 如果连第一个wave都没有（理论上不应该发生），使用默认形状
                file_result[subject_name]['default']['Data'] = np.empty((0, 2, 480, 800), dtype=np.float32)
                file_result[subject_name]['default']['GT'] = np.empty((0, 2), dtype=np.float32)
        
        # 如果该 subject 有多个 information（跨文件），处理"测量次数"和"时段"的数组转换
        if subject_has_multiple_infos:
            # 处理"测量次数"
            if '测量次数' in file_result[subject_name]:
                for measure_count in list(file_result[subject_name]['测量次数'].keys()):
                    if len(file_result[subject_name]['测量次数'][measure_count]['Data']) > 0:
                        # 先检查所有wave的形状是否一致，如果不一致则进行补零
                        data_list = file_result[subject_name]['测量次数'][measure_count]['Data']
                        shapes = [w.shape if isinstance(w, np.ndarray) else np.array(w).shape for w in data_list]
                        if len(set(shapes)) > 1:
                            # 形状不一致，进行补零处理
                            shape_counts = {}
                            for s in shapes:
                                shape_counts[s] = shape_counts.get(s, 0) + 1
                            print(f"警告: 文件 {file_name} 中 测量次数={measure_count} 的 wave 数据形状不一致，进行补零处理")
                            print(f"  形状统计: {shape_counts}")
                            print(f"  期望形状: {first_wave_shape}")
                            # 将所有wave补零到期望形状
                            data_list = [pad_wave_to_shape(w, first_wave_shape) for w in data_list]
                        file_result[subject_name]['测量次数'][measure_count]['Data'] = np.array(data_list)
                        file_result[subject_name]['测量次数'][measure_count]['GT'] = np.array(
                            file_result[subject_name]['测量次数'][measure_count]['GT']
                        )
                    else:
                        # 如果没有数据，保留空数组（防止报错）
                        if first_wave_shape is not None:
                            empty_data_shape = (0,) + first_wave_shape
                            file_result[subject_name]['测量次数'][measure_count]['Data'] = np.empty(empty_data_shape, dtype=np.float32)
                            file_result[subject_name]['测量次数'][measure_count]['GT'] = np.empty((0, 2), dtype=np.float32)
                        else:
                            file_result[subject_name]['测量次数'][measure_count]['Data'] = np.empty((0, 2, 480, 800), dtype=np.float32)
                            file_result[subject_name]['测量次数'][measure_count]['GT'] = np.empty((0, 2), dtype=np.float32)
            
            # 处理"时段"
            if '时段' in file_result[subject_name]:
                for time_period in list(file_result[subject_name]['时段'].keys()):
                    if len(file_result[subject_name]['时段'][time_period]['Data']) > 0:
                        # 先检查所有wave的形状是否一致，如果不一致则进行补零
                        data_list = file_result[subject_name]['时段'][time_period]['Data']
                        shapes = [w.shape if isinstance(w, np.ndarray) else np.array(w).shape for w in data_list]
                        if len(set(shapes)) > 1:
                            # 形状不一致，进行补零处理
                            shape_counts = {}
                            for s in shapes:
                                shape_counts[s] = shape_counts.get(s, 0) + 1
                            print(f"警告: 文件 {file_name} 中 时段={time_period} 的 wave 数据形状不一致，进行补零处理")
                            print(f"  形状统计: {shape_counts}")
                            print(f"  期望形状: {first_wave_shape}")
                            # 将所有wave补零到期望形状
                            data_list = [pad_wave_to_shape(w, first_wave_shape) for w in data_list]
                        file_result[subject_name]['时段'][time_period]['Data'] = np.array(data_list)
                        file_result[subject_name]['时段'][time_period]['GT'] = np.array(
                            file_result[subject_name]['时段'][time_period]['GT']
                        )
                    else:
                        # 如果没有数据，保留空数组（防止报错）
                        if first_wave_shape is not None:
                            empty_data_shape = (0,) + first_wave_shape
                            file_result[subject_name]['时段'][time_period]['Data'] = np.empty(empty_data_shape, dtype=np.float32)
                            file_result[subject_name]['时段'][time_period]['GT'] = np.empty((0, 2), dtype=np.float32)
                        else:
                            file_result[subject_name]['时段'][time_period]['Data'] = np.empty((0, 2, 480, 800), dtype=np.float32)
                            file_result[subject_name]['时段'][time_period]['GT'] = np.empty((0, 2), dtype=np.float32)
    else:
        # 处理单个文件内的 state_key
        if state_key:
            # 转换每个 state 的数据为 numpy 数组
            for state_value in list(file_result[subject_name][state_key].keys()):
                if len(file_result[subject_name][state_key][state_value]['Data']) > 0:
                    # 先检查所有wave的形状是否一致，如果不一致则进行补零
                    data_list = file_result[subject_name][state_key][state_value]['Data']
                    shapes = [w.shape if isinstance(w, np.ndarray) else np.array(w).shape for w in data_list]
                    if len(set(shapes)) > 1:
                        # 形状不一致，进行补零处理
                        shape_counts = {}
                        for s in shapes:
                            shape_counts[s] = shape_counts.get(s, 0) + 1
                        print(f"警告: 文件 {file_name} 中 {state_key}={state_value} 的 wave 数据形状不一致，进行补零处理")
                        print(f"  形状统计: {shape_counts}")
                        print(f"  期望形状: {first_wave_shape}")
                        # 将所有wave补零到期望形状
                        data_list = [pad_wave_to_shape(w, first_wave_shape) for w in data_list]
                    file_result[subject_name][state_key][state_value]['Data'] = np.array(data_list)
                    file_result[subject_name][state_key][state_value]['GT'] = np.array(
                        file_result[subject_name][state_key][state_value]['GT']
                    )
                else:
                    # 如果没有数据，删除空的 state（但跨文件的 state_key 会保留空数组）
                    del file_result[subject_name][state_key][state_value]
            
            # 如果某个 state_key 下没有任何数据，删除该 state_key
            if len(file_result[subject_name][state_key]) == 0:
                del file_result[subject_name][state_key]
        
        # 处理跨文件的 state_key（"测量次数"和"时段"）
        if subject_has_multiple_infos:
            # 处理"测量次数"
            if '测量次数' in file_result[subject_name]:
                for measure_count in list(file_result[subject_name]['测量次数'].keys()):
                    if len(file_result[subject_name]['测量次数'][measure_count]['Data']) > 0:
                        # 先检查所有wave的形状是否一致，如果不一致则进行补零
                        data_list = file_result[subject_name]['测量次数'][measure_count]['Data']
                        shapes = [w.shape if isinstance(w, np.ndarray) else np.array(w).shape for w in data_list]
                        if len(set(shapes)) > 1:
                            # 形状不一致，进行补零处理
                            shape_counts = {}
                            for s in shapes:
                                shape_counts[s] = shape_counts.get(s, 0) + 1
                            print(f"警告: 文件 {file_name} 中 测量次数={measure_count} 的 wave 数据形状不一致，进行补零处理")
                            print(f"  形状统计: {shape_counts}")
                            print(f"  期望形状: {first_wave_shape}")
                            # 将所有wave补零到期望形状
                            data_list = [pad_wave_to_shape(w, first_wave_shape) for w in data_list]
                        file_result[subject_name]['测量次数'][measure_count]['Data'] = np.array(data_list)
                        file_result[subject_name]['测量次数'][measure_count]['GT'] = np.array(
                            file_result[subject_name]['测量次数'][measure_count]['GT']
                        )
                    else:
                        # 如果没有数据，保留空数组（防止报错）
                        if first_wave_shape is not None:
                            empty_data_shape = (0,) + first_wave_shape
                            file_result[subject_name]['测量次数'][measure_count]['Data'] = np.empty(empty_data_shape, dtype=np.float32)
                            file_result[subject_name]['测量次数'][measure_count]['GT'] = np.empty((0, 2), dtype=np.float32)
                        else:
                            file_result[subject_name]['测量次数'][measure_count]['Data'] = np.empty((0, 2, 480, 800), dtype=np.float32)
                            file_result[subject_name]['测量次数'][measure_count]['GT'] = np.empty((0, 2), dtype=np.float32)
            
            # 处理"时段"
            if '时段' in file_result[subject_name]:
                for time_period in list(file_result[subject_name]['时段'].keys()):
                    if len(file_result[subject_name]['时段'][time_period]['Data']) > 0:
                        # 先检查所有wave的形状是否一致，如果不一致则进行补零
                        data_list = file_result[subject_name]['时段'][time_period]['Data']
                        shapes = [w.shape if isinstance(w, np.ndarray) else np.array(w).shape for w in data_list]
                        if len(set(shapes)) > 1:
                            # 形状不一致，进行补零处理
                            shape_counts = {}
                            for s in shapes:
                                shape_counts[s] = shape_counts.get(s, 0) + 1
                            print(f"警告: 文件 {file_name} 中 时段={time_period} 的 wave 数据形状不一致，进行补零处理")
                            print(f"  形状统计: {shape_counts}")
                            print(f"  期望形状: {first_wave_shape}")
                            # 将所有wave补零到期望形状
                            data_list = [pad_wave_to_shape(w, first_wave_shape) for w in data_list]
                        file_result[subject_name]['时段'][time_period]['Data'] = np.array(data_list)
                        file_result[subject_name]['时段'][time_period]['GT'] = np.array(
                            file_result[subject_name]['时段'][time_period]['GT']
                        )
                    else:
                        # 如果没有数据，保留空数组（防止报错）
                        if first_wave_shape is not None:
                            empty_data_shape = (0,) + first_wave_shape
                            file_result[subject_name]['时段'][time_period]['Data'] = np.empty(empty_data_shape, dtype=np.float32)
                            file_result[subject_name]['时段'][time_period]['GT'] = np.empty((0, 2), dtype=np.float32)
                        else:
                            file_result[subject_name]['时段'][time_period]['Data'] = np.empty((0, 2, 480, 800), dtype=np.float32)
                            file_result[subject_name]['时段'][time_period]['GT'] = np.empty((0, 2), dtype=np.float32)
    
    # 如果 subject 下没有任何数据，返回 None
    if len(file_result[subject_name]) == 0:
        del raw_data
        return None
    
    # 释放原始数据内存
    del raw_data
    
    return file_result

def merge_results(data_dic, file_result):
    """合并单个文件的结果到总的数据字典中"""
    for subject_name, subject_data in file_result.items():
        if subject_name not in data_dic:
            data_dic[subject_name] = {}
        
        for state_key, state_data in subject_data.items():
            if state_key == 'default':
                # Default 模式：直接合并
                if 'default' not in data_dic[subject_name]:
                    data_dic[subject_name]['default'] = {
                        'Data': [],
                        'GT': []
                    }
                data_dic[subject_name]['default']['Data'].append(state_data['Data'])
                data_dic[subject_name]['default']['GT'].append(state_data['GT'])
            else:
                # 非 default 模式：合并 state_key 下的各个 state_value
                if state_key not in data_dic[subject_name]:
                    data_dic[subject_name][state_key] = {}
                
                for state_value, value_data in state_data.items():
                    if state_value not in data_dic[subject_name][state_key]:
                        data_dic[subject_name][state_key][state_value] = {
                            'Data': [],
                            'GT': []
                        }
                    data_dic[subject_name][state_key][state_value]['Data'].append(value_data['Data'])
                    # value_data['GT'] 已经是形状为 (N, 2) 的 numpy 数组，直接 append
                    data_dic[subject_name][state_key][state_value]['GT'].append(value_data['GT'])

def gen_dic(dir_path, best_score_thr, num_workers=4, default_skip=27, exclude_name=None):
    """
    生成数据字典
    
    Args:
        dir_path: 数据目录路径
        best_score_thr: best_score 阈值
        num_workers: 线程池工作线程数量，默认为4
        default_skip: 在 default 模式下跳过前 N 个样本，默认为27
        exclude_name: 排除的 subject_name 列表，这些 subject 的 default 数据不会被读取
    """
    data_dic = {}
    
    # 第一步：扫描所有 subject 的 information，判断哪些 subject 有多个 information
    if tqdm is not None:
        print("正在扫描所有 subject 的 information...")
    subject_informations = scan_subject_informations(dir_path)
    
    # 判断每个 subject 是否有多个 information
    subject_has_multiple_infos = {}
    for subject_name, informations in subject_informations.items():
        # 将 information 转换为可比较的格式（使用元组）
        unique_infos = set()
        for info in informations:
            info_tuple = tuple(sorted(info.items()))
            unique_infos.add(info_tuple)
        # 如果有多个不同的 information，则该 subject 有多个 information
        subject_has_multiple_infos[subject_name] = len(unique_infos) > 1
    
    # 释放不再需要的数据
    del subject_informations
    
    file_list = os.listdir(dir_path)
    
    # 准备文件路径和名称的元组列表
    file_tasks = [(os.path.join(dir_path, file), file) for file in file_list]
    
    # 使用线程池并行处理文件
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # 提交所有任务
        future_to_file = {
            executor.submit(
                process_single_file, 
                file_path, 
                file_name, 
                best_score_thr, 
                default_skip, 
                exclude_name,
                subject_has_multiple_infos.get(file_name.split("_")[0], False)
            ): file_name
            for file_path, file_name in file_tasks
        }
        
        # 使用 tqdm 显示进度
        if tqdm is not None:
            futures_iter = tqdm(as_completed(future_to_file), total=len(future_to_file), 
                               desc=f'Processing (thr={best_score_thr})')
        else:
            futures_iter = as_completed(future_to_file)
        
        # 收集结果并合并
        for future in futures_iter:
            try:
                file_result = future.result()
                if file_result is not None:
                    merge_results(data_dic, file_result)
                    # 立即释放文件结果内存
                    del file_result
            except Exception as e:
                file_name = future_to_file[future]
                print(f"处理文件 {file_name} 时出错: {e}")
            finally:
                # 确保 future 对象被清理
                del future
        
        # 释放 future_to_file 字典
        del future_to_file
    
    # 最后合并：将列表转换为 numpy 数组
    for subject_name in data_dic.keys():
        for state_key in list(data_dic[subject_name].keys()):
            if state_key == 'default':
                # 合并 default 的所有数据
                if len(data_dic[subject_name]['default']['Data']) > 0:
                    data_list = data_dic[subject_name]['default']['Data']
                    gt_list = data_dic[subject_name]['default']['GT']
                    data_dic[subject_name]['default']['Data'] = np.concatenate(data_list, axis=0)
                    data_dic[subject_name]['default']['GT'] = np.concatenate(gt_list, axis=0)
                    # 释放中间列表内存
                    del data_list, gt_list
                else:
                    del data_dic[subject_name]['default']
            else:
                # 判断是否是跨文件的 state_key（"测量次数"或"时段"）
                is_cross_file_state_key = (state_key == '测量次数' or state_key == '时段')
                
                # 合并非 default 模式的数据
                for state_value in list(data_dic[subject_name][state_key].keys()):
                    if len(data_dic[subject_name][state_key][state_value]['Data']) > 0:
                        data_list = data_dic[subject_name][state_key][state_value]['Data']
                        gt_list = data_dic[subject_name][state_key][state_value]['GT']
                        data_dic[subject_name][state_key][state_value]['Data'] = np.concatenate(data_list, axis=0)
                        data_dic[subject_name][state_key][state_value]['GT'] = np.concatenate(gt_list, axis=0)
                        # 释放中间列表内存
                        del data_list, gt_list
                    else:
                        # 如果是跨文件的 state_key，保留空数组；否则删除
                        if is_cross_file_state_key:
                            # 从第一个有数据的 state_value 获取形状，或者使用默认形状
                            first_wave_shape = None
                            for other_state_value in data_dic[subject_name][state_key].keys():
                                if len(data_dic[subject_name][state_key][other_state_value]['Data']) > 0:
                                    first_data = data_dic[subject_name][state_key][other_state_value]['Data']
                                    if isinstance(first_data, list) and len(first_data) > 0:
                                        first_wave = first_data[0]
                                        if isinstance(first_wave, np.ndarray):
                                            first_wave_shape = first_wave.shape
                                            break
                                    elif isinstance(first_data, np.ndarray) and first_data.shape[0] > 0:
                                        first_wave_shape = first_data.shape[1:]
                                        break
                            
                            if first_wave_shape is not None:
                                empty_data_shape = (0,) + first_wave_shape
                                data_dic[subject_name][state_key][state_value]['Data'] = np.empty(empty_data_shape, dtype=np.float32)
                            else:
                                data_dic[subject_name][state_key][state_value]['Data'] = np.empty((0, 2, 480, 800), dtype=np.float32)
                            data_dic[subject_name][state_key][state_value]['GT'] = np.empty((0, 2), dtype=np.float32)
                        else:
                            # 非跨文件的 state_key，如果没有数据则删除
                            del data_dic[subject_name][state_key][state_value]
                
                # 如果某个 state_key 下没有任何数据，删除该 state_key
                if len(data_dic[subject_name][state_key]) == 0:
                    del data_dic[subject_name][state_key]
    
    # 对于有多个 information 的 subject，确保"测量次数"和"时段"的所有可能值都被初始化
    for subject_name in list(data_dic.keys()):
        if subject_has_multiple_infos.get(subject_name, False):
            # 确保"测量次数"的所有可能值（1, 2, 3）都被初始化
            if '测量次数' not in data_dic[subject_name]:
                data_dic[subject_name]['测量次数'] = {}
            for measure_count in [1, 2, 3]:
                if measure_count not in data_dic[subject_name]['测量次数']:
                    # 从其他 state_key 获取第一个 wave 的形状
                    first_wave_shape = None
                    for other_state_key in data_dic[subject_name].keys():
                        if other_state_key != '测量次数' and other_state_key != '时段' and other_state_key != 'default':
                            for other_state_value in data_dic[subject_name][other_state_key].keys():
                                other_data = data_dic[subject_name][other_state_key][other_state_value].get('Data')
                                if other_data is not None:
                                    if isinstance(other_data, np.ndarray) and other_data.shape[0] > 0:
                                        first_wave_shape = other_data.shape[1:]
                                        break
                                    elif isinstance(other_data, list) and len(other_data) > 0:
                                        first_wave = other_data[0]
                                        if isinstance(first_wave, np.ndarray):
                                            first_wave_shape = first_wave.shape
                                            break
                                if first_wave_shape is not None:
                                    break
                        if first_wave_shape is not None:
                            break
                    
                    if first_wave_shape is not None:
                        empty_data_shape = (0,) + first_wave_shape
                        data_dic[subject_name]['测量次数'][measure_count] = {
                            'Data': np.empty(empty_data_shape, dtype=np.float32),
                            'GT': np.empty((0, 2), dtype=np.float32)
                        }
                    else:
                        data_dic[subject_name]['测量次数'][measure_count] = {
                            'Data': np.empty((0, 2, 480, 800), dtype=np.float32),
                            'GT': np.empty((0, 2), dtype=np.float32)
                        }
            
            # 确保"时段"的所有可能值（"早上"、"下午"、"晚上"）都被初始化
            if '时段' not in data_dic[subject_name]:
                data_dic[subject_name]['时段'] = {}
            for time_period in ['早上', '下午', '晚上']:
                if time_period not in data_dic[subject_name]['时段']:
                    # 从其他 state_key 获取第一个 wave 的形状
                    first_wave_shape = None
                    for other_state_key in data_dic[subject_name].keys():
                        if other_state_key != '测量次数' and other_state_key != '时段' and other_state_key != 'default':
                            for other_state_value in data_dic[subject_name][other_state_key].keys():
                                other_data = data_dic[subject_name][other_state_key][other_state_value].get('Data')
                                if other_data is not None:
                                    if isinstance(other_data, np.ndarray) and other_data.shape[0] > 0:
                                        first_wave_shape = other_data.shape[1:]
                                        break
                                    elif isinstance(other_data, list) and len(other_data) > 0:
                                        first_wave = other_data[0]
                                        if isinstance(first_wave, np.ndarray):
                                            first_wave_shape = first_wave.shape
                                            break
                                if first_wave_shape is not None:
                                    break
                        if first_wave_shape is not None:
                            break
                    
                    if first_wave_shape is not None:
                        empty_data_shape = (0,) + first_wave_shape
                        data_dic[subject_name]['时段'][time_period] = {
                            'Data': np.empty(empty_data_shape, dtype=np.float32),
                            'GT': np.empty((0, 2), dtype=np.float32)
                        }
                    else:
                        data_dic[subject_name]['时段'][time_period] = {
                            'Data': np.empty((0, 2, 480, 800), dtype=np.float32),
                            'GT': np.empty((0, 2), dtype=np.float32)
                        }
    
    # 释放不再需要的中间变量
    del file_tasks, file_list
    
    return data_dic

def save_data_async(save_file, data_dic, use_pickle=True):
    """
    异步保存数据到文件
    
    Args:
        save_file: 保存文件路径
        data_dic: 数据字典
        use_pickle: 是否使用pickle格式（True=pickle, False=npz压缩格式）
    """
    try:
        if use_pickle:
            # 保存为pickle格式（未压缩，加载更快）
            pickle_file = save_file.replace('.npz', '.pkl') if save_file.endswith('.npz') else save_file + '.pkl'
            with open(pickle_file, 'wb') as f:
                pickle.dump(data_dic, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"已保存pickle文件: {pickle_file}")
        else:
            # 保存为npz压缩格式（兼容旧代码）
            np.savez_compressed(save_file, all_data_dic=data_dic)
        
        # 保存后立即释放内存
        del data_dic
        # 强制垃圾回收
        gc.collect()
        return True
    except Exception as e:
        print(f"保存文件 {save_file} 时出错: {e}")
        return False

def write_worker(write_queue, stop_event):
    """写入工作线程，从队列中取出数据并写入文件"""
    while True:
        item = None
        try:
            # 设置超时，避免无限等待
            try:
                item = write_queue.get(timeout=1.0)
            except queue.Empty:
                # 如果队列为空且收到停止信号，退出
                if stop_event.is_set():
                    break
                continue
            
            if item is None:  # 结束信号
                write_queue.task_done()
                break
            
            save_file, data_dic, use_pickle = item
            save_data_async(save_file, data_dic, use_pickle=use_pickle)
            write_queue.task_done()
        except Exception as e:
            print(f"写入线程出错: {e}")
            if item is not None:
                write_queue.task_done()

if __name__ == "__main__":
    dir_path = "/home/pci/nas/Healthcare_Robotics_Team/UltrasonicBP/Dataset/data/"
    # save_path = "/tmp/ramdisk"
    save_path = "/home/pci/nas/Healthcare_Robotics_Team/UltrasonicBP/Dataset/processed_data_new"
    thr_list = [1.5]
    default_skip = 0
    exclude_name = ['老人2', '朱晨旭', '郝颖', '老人11', '何盈如',"老人19","老人5","老人6","老人8","老人9","老人16","老人4"]
    # exclude_name = None
    if exclude_name is not None:
        exclude = True
    else:
        exclude = False
    if tqdm is not None:
        thr_iter = tqdm(thr_list, desc='Best Score Threshold')
    else:
        thr_iter = thr_list
    
    for best_score_thr in thr_iter:
        # 处理数据
        data_dic = gen_dic(dir_path, best_score_thr, num_workers=8, default_skip=default_skip, exclude_name=exclude_name)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        # 保存为pickle格式（未压缩，加载更快）
        save_file_pkl = os.path.join(save_path, f"data_dic_3.5hz_{best_score_thr}_skip{default_skip}_exclude{exclude}_test.pkl")
        print(f"\n保存为pickle格式: {save_file_pkl}")
        import time
        t_save_start = time.perf_counter()
        with open(save_file_pkl, 'wb') as f:
            pickle.dump(data_dic, f, protocol=pickle.HIGHEST_PROTOCOL)
        t_save = time.perf_counter()
        file_size = os.path.getsize(save_file_pkl) / (1024 ** 3)
        print(f"  ✓ 保存完成，耗时: {t_save - t_save_start:.2f}s，文件大小: {file_size:.2f} GB")
        
        # 可选：同时保存为npz格式（兼容性，已注释）
        # save_file_npz = os.path.join(save_path, f"data_dic_3.5hz_{best_score_thr}_skip{default_skip}_exclude{exclude}_inverse.npz")
        # print(f"保存为npz格式: {save_file_npz}")
        # np.savez_compressed(save_file_npz, all_data_dic=data_dic)
        
        del data_dic