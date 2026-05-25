import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, Literal, Optional, Tuple, Union
import random
import os
import time


class WaveDataset(Dataset):
    """
    波形数据集类
    
    支持两种数据分割模式：
    1. 按 subject 分割：某些 subject 作为训练集，某些作为测试集
    2. 按全局分割：所有数据混合后按比例分割
    """
    
    def __init__(
        self,
        data_dic: Dict[str, Dict[str, np.ndarray]],
        split: Literal['train', 'test'] = 'train',
        split_ratio: float = 0.8,
        split_mode: Literal['by_subject', 'global'] = 'by_subject',
        random_seed: Optional[int] = None,
        transform: Optional[callable] = None
    ):
        """
        初始化数据集
        
        Args:
            data_dic: 数据字典，格式为 {subject_id: {'Data': array, 'GT': array}}
            split: 数据集类型，'train' 或 'test'
            split_ratio: 训练集比例（0-1之间）
            split_mode: 分割模式
                - 'by_subject': 按 subject 分割，某些 subject 作为训练集，某些作为测试集
                - 'global': 全局分割，所有数据混合后按比例分割
            random_seed: 随机种子，用于可复现性
            transform: 可选的数据变换函数
        """
        self.data_dic = data_dic
        self.split = split
        self.split_ratio = split_ratio
        self.split_mode = split_mode
        self.transform = transform
        
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
        
        # 准备数据
        self.data, self.labels, self.subject_ids = self._prepare_data()
    
    def _prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        根据分割模式准备数据
        
        Returns:
            data: 数据数组 (N, channels, 800) - channels可能是1（Data）或480（Channel）
            labels: 标签数组 (N, 2)
            subject_ids: 对应的 subject_id 数组 (N,)
        """
        if self.split_mode == 'by_subject':
            return self._split_by_subject()
        else:
            return self._split_global()
    
    def _split_by_subject(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        按 subject 分割数据
        """
        subject_list = list(self.data_dic.keys())
        random.shuffle(subject_list)
        
        split_idx = int(len(subject_list) * self.split_ratio)
        
        if self.split == 'train':
            selected_subjects = subject_list[:split_idx]
        else:
            selected_subjects = subject_list[split_idx:]
        
        data_list = []
        label_list = []
        subject_id_list = []
        
        for subject_id in selected_subjects:
            data = self.data_dic[subject_id]['Data']  # (n, channels, 800) - 可能是1通道或480通道
            labels = self.data_dic[subject_id]['GT']  # (n, 2)
            
            data_list.append(data)
            label_list.append(labels)
            subject_id_list.extend([subject_id] * len(data))
        
        data_array = np.concatenate(data_list, axis=0)
        label_array = np.concatenate(label_list, axis=0)
        subject_id_array = np.array(subject_id_list)
        
        return data_array, label_array, subject_id_array
    
    def _split_global(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        全局分割数据：对每个人的数据都按照split_ratio划分，然后合并
        确保每个人的数据划分比例都是split_ratio
        """
        train_data_list = []
        train_label_list = []
        train_subject_id_list = []
        test_data_list = []
        test_label_list = []
        test_subject_id_list = []
        
        # 对每个人的数据分别按照split_ratio划分
        for subject_id in self.data_dic.keys():
            data = self.data_dic[subject_id]['Data']  # (n, channels, 800) - 可能是1通道或480通道
            labels = self.data_dic[subject_id]['GT']  # (n, 2)
            
            # 打乱当前subject的数据
            n_samples = len(data)
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            data_shuffled = data[indices]
            labels_shuffled = labels[indices]
            
            # 按比例分割当前subject的数据
            split_idx = int(n_samples * self.split_ratio)
            
            train_data_list.append(data_shuffled[:split_idx])
            train_label_list.append(labels_shuffled[:split_idx])
            train_subject_id_list.extend([subject_id] * split_idx)
            
            test_data_list.append(data_shuffled[split_idx:])
            test_label_list.append(labels_shuffled[split_idx:])
            test_subject_id_list.extend([subject_id] * (n_samples - split_idx))
        
        # 合并所有subject的训练集和测试集
        if len(train_data_list) > 0:
            all_train_data = np.concatenate(train_data_list, axis=0)
            all_train_labels = np.concatenate(train_label_list, axis=0)
            all_train_subject_ids = np.array(train_subject_id_list)
        else:
            all_train_data = np.array([])
            all_train_labels = np.array([])
            all_train_subject_ids = np.array([])
        
        if len(test_data_list) > 0:
            all_test_data = np.concatenate(test_data_list, axis=0)
            all_test_labels = np.concatenate(test_label_list, axis=0)
            all_test_subject_ids = np.array(test_subject_id_list)
        else:
            all_test_data = np.array([])
            all_test_labels = np.array([])
            all_test_subject_ids = np.array([])
        
        # 打乱合并后的数据
        if self.split == 'train':
            if len(all_train_data) > 0:
                indices = np.arange(len(all_train_data))
                np.random.shuffle(indices)
                return all_train_data[indices], all_train_labels[indices], all_train_subject_ids[indices]
            else:
                return all_train_data, all_train_labels, all_train_subject_ids
        else:
            if len(all_test_data) > 0:
                indices = np.arange(len(all_test_data))
                np.random.shuffle(indices)
                return all_test_data[indices], all_test_labels[indices], all_test_subject_ids[indices]
            else:
                return all_test_data, all_test_labels, all_test_subject_ids
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取单个样本
        
        Args:
            idx: 样本索引
            
        Returns:
            data: 数据张量 (10, 800)
            label: 标签张量 (2,)
        """
        data = self.data[idx].astype(np.float32)  # (10, 800)
        label = self.labels[idx].astype(np.float32)  # (2,)
        
        # 转换为 torch tensor
        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        
        # 应用变换（如果有）
        if self.transform is not None:
            data = self.transform(data)
        
        return data, label
    
    def get_subject_id(self, idx: int) -> str:
        """获取指定索引的 subject_id"""
        return self.subject_ids[idx]

def norm(data: np.ndarray) -> np.ndarray:
    """
    归一化数据（优化版本：使用更高效的numpy操作）
    
    对数据的最后一个维度进行归一化，将每个样本归一化到[0, 1]范围
    """
    # 使用keepdims=True保持维度，便于广播
    # 计算最后一个维度的最小值和最大值
    data_min = np.min(data, axis=-1, keepdims=True)
    data_max = np.max(data, axis=-1, keepdims=True)
    
    # 避免除零错误：如果最大值等于最小值，则返回0
    data_range = data_max - data_min
    # 使用np.where处理除零情况，或者直接使用np.divide的where参数
    # 但为了兼容性，使用更简单的方法
    data = np.where(data_range > 0, (data - data_min) / data_range, 0.0)
    
    return data


def downsample_signal(data: np.ndarray, factor: int, axis: int = -1) -> np.ndarray:
    """
    对信号进行降采样（使用简单的索引切片，速度快）
    
    Args:
        data: 输入数据数组，形状为 (..., length)
        factor: 降采样倍率（必须是整数）
        axis: 降采样的轴（默认是最后一个轴，即时间维度）
        
    Returns:
        降采样后的数据数组，形状为 (..., length // factor)
        
    Example:
        >>> data = np.random.randn(480, 800)  # (channels, length)
        >>> downsampled = downsample_signal(data, factor=4)  # (480, 200)
    """
    if factor <= 1:
        return data
    
    if not isinstance(factor, int):
        raise ValueError(f"降采样倍率必须是整数，当前值: {factor}")
    
    original_length = data.shape[axis]
    if original_length % factor != 0:
        raise ValueError(
            f"原始长度 ({original_length}) 必须能被降采样倍率 ({factor}) 整除。"
            f"请调整降采样倍率或数据长度。"
        )
    
    # 使用简单的索引切片进行降采样（如 data[::factor]）
    # 这种方法速度快，但可能会有混叠问题（如果原始信号没有预滤波）
    if axis == -1:
        # 对最后一个维度进行降采样
        return data[..., ::factor]
    elif axis == 0:
        # 对第一个维度进行降采样
        return data[::factor, ...]
    else:
        # 对于其他轴，使用 np.take 或转置后切片
        # 将目标轴移到最后一个位置
        data_swapped = np.moveaxis(data, axis, -1)
        downsampled_swapped = data_swapped[..., ::factor]
        # 将轴移回原位置
        return np.moveaxis(downsampled_swapped, -1, axis)

def load_data_from_npz(
    data_path: str,
    data_category: str = 'default',
    use_data_type: str = 'Channel'
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    从.npz文件加载数据字典（新数据结构）
    
    Args:
        data_path: .npz文件路径
        data_category: 数据类别
            - 'default': 加载所有default数据
            - 其他字符串（如'环境'、'状态'等）: 加载对应的鲁棒性实验类别
        use_data_type: 使用的数据类型，'Data' 或 'Channel'
            - 'Data': 使用Data数据（1通道，800长度）
            - 'Channel': 使用Channel数据（480通道，800长度）
    
    Returns:
        data_dic: 数据字典，格式为 {subject_id: {'Data': array, 'GT': array}}
            对于鲁棒性实验，还会包含子类别信息在 'subcategories' 键下
    """
    t_start = time.perf_counter()
    # 加载.npz文件
    t_load_start = time.perf_counter()
    loaded_data = np.load(data_path, allow_pickle=True)
    all_data_dic = loaded_data['all_data_dic'].item()
    t_load = time.perf_counter()
    print(f"    [load_data_from_npz] 文件加载耗时: {t_load - t_load_start:.2f}s")
    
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
                
                # 向量化操作：取第二个通道的偶数索引 -> (n, 240, 800)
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
    
    t_total = time.perf_counter()
    print(f"    [load_data_from_npz] 总耗时: {t_total - t_start:.2f}s (归一化耗时: {t_norm_total:.2f}s)")
    return data_dic


def load_data_from_path(
    data_path: str, 
    use_data_type: str = 'Data'
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    从路径加载数据字典（不进行降采样，降采样在训练前统一进行）
    
    Args:
        data_path: 数据文件夹路径
        use_data_type: 使用的数据类型，'Data' 或 'Channel'
            - 'Data': 使用Data数据（1通道，800长度）
            - 'Channel': 使用Channel数据（480通道，800长度）
        
    Returns:
        data_dic: 数据字典，格式为 {subject_id: {'Data': array, 'GT': array}}
            注意：无论use_data_type是什么，返回的key都是'Data'，但实际内容可能是Channel数据
    """
    path_list = os.listdir(data_path)
    data_dic = {}
    for path in path_list:
        base_name = os.path.basename(path)
        base_name = base_name.split(".")[0]
        subject_id = base_name.split("_")[0][:-1]
        file_data_type = base_name.split("_")[-1]  # 文件中的数据类型（Data、Channel、GT等）
        
        if subject_id not in data_dic.keys():
            data_dic[subject_id] = {}
        
        load_data = np.load(os.path.join(data_path, path))
        tmp = []
        
        # 根据配置选择加载Data还是Channel
        if file_data_type == use_data_type:
            # 加载指定的数据类型
            for key in load_data.keys():
                if use_data_type == 'Data':
                    data_item = norm(np.mean(load_data[key][1], axis=0, keepdims=True))  # (1,800)
                    tmp.append(data_item)
                elif use_data_type == 'Channel':
                    data_item = load_data[key][1,:,:]  # (4800,800)
                    # 添加一阶差分（等长），对Channel数据（480,800），在时序维度(最后一维)做差分
                    data_item_diff = np.diff(data_item, n=1, axis=-1, prepend=data_item[..., :1]) # (480,800)
                    data_item = np.concatenate([data_item, data_item_diff], axis=0) # (960,800)
                    if not isinstance(data_item, np.ndarray):
                        data_item = np.array(data_item)
                    # 对Channel数据进行归一化
                    data_item = norm(data_item)
                    tmp.append(data_item)
            
            # 统一使用'Data'作为key，但实际内容可能是Channel数据
            if 'Data' not in data_dic[subject_id].keys():
                data_dic[subject_id]['Data'] = []
            data_dic[subject_id]['Data'].extend(tmp)
        
        elif file_data_type == 'GT':
            # 加载GT标签
            for key in load_data.keys():
                data_item = load_data[key]
                # 确保数据是numpy数组
                if not isinstance(data_item, np.ndarray):
                    data_item = np.array(data_item)
                # 如果是标量，转换为1维数组
                if data_item.ndim == 0:
                    data_item = data_item.reshape(1)
                tmp.append(data_item)
            
            if 'GT' not in data_dic[subject_id].keys():
                data_dic[subject_id]['GT'] = []
            data_dic[subject_id]['GT'].extend(tmp)
        
        elif file_data_type == 'GTwave':
            # 跳过GTwave数据
            pass
    
    # 将列表转换为numpy数组
    for subject_id in data_dic.keys():
        for data_type in data_dic[subject_id].keys():
            if len(data_dic[subject_id][data_type]) > 0:
                try:
                    data_dic[subject_id][data_type] = np.array(data_dic[subject_id][data_type])
                except ValueError as e:
                    # 如果形状不一致，尝试使用object类型数组
                    temp_list = data_dic[subject_id][data_type]
                    shapes = [item.shape if isinstance(item, np.ndarray) else np.array(item).shape for item in temp_list]
                    if len(set(shapes)) == 1:
                        data_dic[subject_id][data_type] = np.array([np.array(item) for item in temp_list])
                    else:
                        raise ValueError(
                            f"无法统一 {subject_id} 的 {data_type} 数据形状。"
                            f"检测到的形状: {shapes}。"
                            f"请检查数据文件是否一致。原始错误: {e}"
                        )
            else:
                raise ValueError(f"{subject_id} 的 {data_type} 数据为空！")
    
    return data_dic


def apply_downsample_to_data_dict(
    data_dic: Dict[str, Dict[str, np.ndarray]],
    downsample_factor: int
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    对数据字典中的所有数据进行降采样（训练前统一降采样，提高效率）
    
    使用批量处理优化性能，避免逐个样本处理
    
    Args:
        data_dic: 数据字典，格式为 {subject_id: {'Data': array, 'GT': array}}
        downsample_factor: 降采样倍率
        
    Returns:
        降采样后的数据字典
    """
    if downsample_factor <= 1:
        return data_dic
    
    # 验证降采样倍率
    if not isinstance(downsample_factor, int):
        raise ValueError(f"降采样倍率必须是整数，当前值: {downsample_factor} (类型: {type(downsample_factor)})")
    
    print(f"开始统一降采样（倍率={downsample_factor}，使用索引切片）...")
    from tqdm import tqdm
    
    t_start = time.perf_counter()
    downsampled_data_dic = {}
    total_samples = 0
    original_length = None
    
    # 使用tqdm显示进度
    for subject_id in tqdm(data_dic.keys(), desc="降采样处理", leave=False):
        downsampled_data_dic[subject_id] = {}
        
        # 降采样Data数据（default类别）
        if 'Data' in data_dic[subject_id]:
            data_array = data_dic[subject_id]['Data']  # (n, channels, length)
            
            # 验证数据形状
            if data_array.ndim < 2:
                raise ValueError(
                    f"数据数组维度不足：期望至少2维 (n, channels, length)，"
                    f"但 {subject_id} 的数据形状为 {data_array.shape}"
                )
            
            # 检查最后一个维度（时间维度）的长度
            length_dim = data_array.shape[-1]
            if original_length is None:
                original_length = length_dim
            elif original_length != length_dim:
                raise ValueError(
                    f"不同subject的数据长度不一致："
                    f"之前检测到的长度为 {original_length}，"
                    f"但 {subject_id} 的数据长度为 {length_dim}"
                )
            
            # 验证长度是否能被降采样倍率整除
            if length_dim % downsample_factor != 0:
                raise ValueError(
                    f"数据长度 ({length_dim}) 必须能被降采样倍率 ({downsample_factor}) 整除。"
                    f"请调整降采样倍率或数据长度。"
                    f"当前 {length_dim} / {downsample_factor} = {length_dim / downsample_factor}"
                )
            
            # 使用向量化操作进行批量降采样，速度更快
            # 直接对整个数组进行切片降采样
            downsampled_data_dic[subject_id]['Data'] = data_array[..., ::downsample_factor]
            total_samples += len(data_array)
        
        # GT标签不需要降采样
        if 'GT' in data_dic[subject_id]:
            downsampled_data_dic[subject_id]['GT'] = data_dic[subject_id]['GT']
        
        # 处理鲁棒性实验的子类别数据
        if 'subcategories' in data_dic[subject_id]:
            downsampled_data_dic[subject_id]['subcategories'] = {}
            for subcategory, subcategory_data in data_dic[subject_id]['subcategories'].items():
                downsampled_data_dic[subject_id]['subcategories'][subcategory] = {}
                
                if 'Data' in subcategory_data:
                    subcategory_array = subcategory_data['Data']  # (n, channels, length)
                    
                    # 检查长度维度
                    subcategory_length = subcategory_array.shape[-1]
                    if original_length is None:
                        original_length = subcategory_length
                    elif original_length != subcategory_length:
                        raise ValueError(
                            f"子类别数据长度不一致："
                            f"之前检测到的长度为 {original_length}，"
                            f"但 {subject_id}/{subcategory} 的数据长度为 {subcategory_length}"
                        )
                    
                    # 验证长度是否能被降采样倍率整除
                    if subcategory_length % downsample_factor != 0:
                        raise ValueError(
                            f"子类别数据长度 ({subcategory_length}) 必须能被降采样倍率 ({downsample_factor}) 整除。"
                            f"请调整降采样倍率或数据长度。"
                        )
                    
                    # 降采样
                    downsampled_data_dic[subject_id]['subcategories'][subcategory]['Data'] = subcategory_array[..., ::downsample_factor]
                    total_samples += len(subcategory_array)
                
                # GT标签不需要降采样
                if 'GT' in subcategory_data:
                    downsampled_data_dic[subject_id]['subcategories'][subcategory]['GT'] = subcategory_data['GT']
    
    t_total = time.perf_counter()
    if original_length is not None:
        new_length = original_length // downsample_factor
        print(f"降采样完成，共处理 {total_samples} 个样本")
        print(f"  原始长度: {original_length} -> 降采样后长度: {new_length}")
        print(f"  [apply_downsample_to_data_dict] 耗时: {t_total - t_start:.2f}s")
    else:
        print(f"降采样完成，共处理 {total_samples} 个样本（未找到Data数据）")
        print(f"  [apply_downsample_to_data_dict] 耗时: {t_total - t_start:.2f}s")
    
    return downsampled_data_dic


def _create_robustness_datasets(
    data_dic: Dict[str, Dict[str, np.ndarray]],
    robustness_split_ratio: float,
    split_mode: Literal['by_subject', 'global'],
    random_seed: Optional[int],
    transform_train: Optional[callable],
    transform_test: Optional[callable],
    enable_downsample: bool,
    downsample_factor: int
) -> Tuple[WaveDataset, WaveDataset]:
    """
    为鲁棒性实验创建数据集，按子类别分别划分训练集和测试集
    
    Args:
        data_dic: 数据字典，包含subcategories
        robustness_split_ratio: 鲁棒性实验的划分比例
        split_mode: 分割模式
        random_seed: 随机种子
        transform_train: 训练集变换
        transform_test: 测试集变换
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        
    Returns:
        train_dataset: 训练集
        test_dataset: 测试集
    """
    train_data_list = []
    train_label_list = []
    train_subject_id_list = []
    
    test_data_list = []
    test_label_list = []
    test_subject_id_list = []
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
    
    # 遍历每个subject
    for subject_id in data_dic.keys():
        if 'subcategories' not in data_dic[subject_id]:
            continue
        
        # 遍历每个子类别
        for subcategory, subcategory_data in data_dic[subject_id]['subcategories'].items():
            data = subcategory_data['Data']  # (n, channels, length)
            labels = subcategory_data['GT']  # (n, 2)
            
            # 对数据进行归一化（与default类别保持一致）
            # 对每个样本的最后一个维度进行归一化
            data = norm(data)
            
            n_samples = len(data)
            
            if robustness_split_ratio == 0.0:
                # 全部作为测试集
                test_data_list.append(data)
                test_label_list.append(labels)
                test_subject_id_list.extend([f"{subject_id}_{subcategory}"] * n_samples)
            elif robustness_split_ratio == 1.0:
                # 全部作为训练集
                train_data_list.append(data)
                train_label_list.append(labels)
                train_subject_id_list.extend([f"{subject_id}_{subcategory}"] * n_samples)
            else:
                # 按比例划分
                if split_mode == 'by_subject':
                    # 按subject划分：每个子类别的数据全部归入训练集或测试集
                    # 这里简化处理，随机决定每个子类别属于训练集还是测试集
                    if random.random() < robustness_split_ratio:
                        train_data_list.append(data)
                        train_label_list.append(labels)
                        train_subject_id_list.extend([f"{subject_id}_{subcategory}"] * n_samples)
                    else:
                        test_data_list.append(data)
                        test_label_list.append(labels)
                        test_subject_id_list.extend([f"{subject_id}_{subcategory}"] * n_samples)
                else:
                    # 全局划分：打乱后按比例划分
                    indices = np.arange(n_samples)
                    np.random.shuffle(indices)
                    
                    split_idx = int(n_samples * robustness_split_ratio)
                    
                    train_data_list.append(data[indices[:split_idx]])
                    train_label_list.append(labels[indices[:split_idx]])
                    train_subject_id_list.extend([f"{subject_id}_{subcategory}"] * split_idx)
                    
                    test_data_list.append(data[indices[split_idx:]])
                    test_label_list.append(labels[indices[split_idx:]])
                    test_subject_id_list.extend([f"{subject_id}_{subcategory}"] * (n_samples - split_idx))
    
    # 合并数据
    if len(train_data_list) > 0:
        train_data = np.concatenate(train_data_list, axis=0)
        train_labels = np.concatenate(train_label_list, axis=0)
        train_subject_ids = np.array(train_subject_id_list)
    else:
        # 如果没有训练数据，需要从现有数据中获取形状信息
        sample_shape = None
        for sid in data_dic.keys():
            if 'subcategories' in data_dic[sid]:
                for subcat in data_dic[sid]['subcategories'].values():
                    if len(subcat['Data']) > 0:
                        sample_shape = subcat['Data'].shape[1:]
                        break
                    if sample_shape is not None:
                        break
            if sample_shape is not None:
                break
        
        if sample_shape is None:
            raise ValueError("无法创建空数据集：没有找到任何数据样本")
        
        train_data = np.array([]).reshape(0, *sample_shape)
        train_labels = np.array([]).reshape(0, 2)
        train_subject_ids = np.array([])
    
    if len(test_data_list) > 0:
        test_data = np.concatenate(test_data_list, axis=0)
        test_labels = np.concatenate(test_label_list, axis=0)
        test_subject_ids = np.array(test_subject_id_list)
    else:
        # 如果没有测试数据，需要从现有数据中获取形状信息
        sample_shape = None
        for sid in data_dic.keys():
            if 'subcategories' in data_dic[sid]:
                for subcat in data_dic[sid]['subcategories'].values():
                    if len(subcat['Data']) > 0:
                        sample_shape = subcat['Data'].shape[1:]
                        break
                    if sample_shape is not None:
                        break
            if sample_shape is not None:
                break
        
        if sample_shape is None:
            raise ValueError("无法创建空数据集：没有找到任何数据样本")
        
        test_data = np.array([]).reshape(0, *sample_shape)
        test_labels = np.array([]).reshape(0, 2)
        test_subject_ids = np.array([])
    
    # 创建数据集
    train_dataset = _WaveDatasetFromArrays(train_data, train_labels, train_subject_ids, transform_train)
    test_dataset = _WaveDatasetFromArrays(test_data, test_labels, test_subject_ids, transform_test)
    
    return train_dataset, test_dataset


def create_datasets(
    data_path_or_dic: Union[str, Dict[str, Dict[str, np.ndarray]]],
    split_ratio: float = 0.8,
    split_mode: Literal['by_subject', 'global'] = 'by_subject',
    random_seed: Optional[int] = None,
    transform_train: Optional[callable] = None,
    transform_test: Optional[callable] = None,
    use_data_type: str = 'Data',
    enable_downsample: bool = False,
    downsample_factor: int = 4,
    data_category: str = 'default',
    robustness_split_ratio: float = 0.0,
    exclude_train_dic: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    exclude_test_dic: Optional[Dict[str, Dict[str, np.ndarray]]] = None
) -> Tuple[WaveDataset, WaveDataset]:
    """
    同时创建训练集和测试集 Dataset，确保它们互为补集
    
    Args:
        data_path_or_dic: 数据路径（字符串）或数据字典
            如果是字符串，会从该路径加载数据
                如果是.npz文件，会使用load_data_from_npz加载
                否则使用load_data_from_path加载文件夹
            如果是字典，格式为 {subject_id: {'Data': array, 'GT': array}}
        split_ratio: 训练集比例（0-1之间），用于default类别
        split_mode: 分割模式，'by_subject' 或 'global'
        random_seed: 随机种子
        transform_train: 训练集的数据变换函数
        transform_test: 测试集的数据变换函数
        use_data_type: 使用的数据类型，'Data' 或 'Channel'
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        data_category: 数据类别
            - 'default': 使用default数据
            - 其他字符串（如'环境'、'状态'等）: 使用对应的鲁棒性实验类别
        robustness_split_ratio: 鲁棒性实验的划分比例（0-1之间），默认0.0表示不划分，全部作为测试集
        
    Returns:
        train_dataset: 训练集 Dataset
        test_dataset: 测试集 Dataset
    """
    # 如果传入的是路径字符串，则加载数据
    if isinstance(data_path_or_dic, str):
        # 检查是否是.npz文件
        if data_path_or_dic.endswith('.npz'):
            # 使用新的加载函数
            data_dic = load_data_from_npz(data_path_or_dic, data_category=data_category, use_data_type=use_data_type)
        elif data_path_or_dic.endswith('.pkl'):
            # 处理.pkl文件（预加载的数据文件）
            import pickle
            with open(data_path_or_dic, 'rb') as f:
                raw_data = pickle.load(f)
            
            # 检查是否是原始结构（all_data_dic），需要按data_category提取
            is_raw_structure = False
            if isinstance(raw_data, dict) and len(raw_data) > 0:
                first_subject = list(raw_data.values())[0]
                if isinstance(first_subject, dict) and 'default' in first_subject:
                    is_raw_structure = True
            
            if is_raw_structure:
                # 这是原始结构（all_data_dic），需要按data_category提取
                # 直接使用load_data_from_npz的逻辑（因为数据结构相同）
                # 但需要先转换为类似npz的结构
                data_dic = {}
                for subject_id, subject_data in raw_data.items():
                    if subject_id not in data_dic:
                        data_dic[subject_id] = {}
                    
                    # 处理default类别
                    if data_category == 'default':
                        if 'default' in subject_data:
                            default_data = subject_data['default']['Data']  # (n, 2, 480, 800)
                            default_gt = subject_data['default']['GT']  # (n, 2) - SBP和DBP
                            
                            # 向量化操作：取第二个通道 -> (n, 480, 800)
                            channel_data = default_data[:, 1, :, :]  # (n, 480, 800)
                            # 归一化处理
                            data_dic[subject_id]['Data'] = norm(channel_data)
                            data_dic[subject_id]['GT'] = default_gt.astype(np.float32)
                    
                    # 处理鲁棒性实验类别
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
            else:
                # 已经是处理后的格式，直接使用
                data_dic = raw_data
        else:
            # 使用旧的加载函数（文件夹）
            data_dic = load_data_from_path(data_path_or_dic, use_data_type=use_data_type)
    else:
        data_dic = data_path_or_dic
    
    # 处理鲁棒性实验数据
    if data_category != 'default':
        # 检查是否有子类别数据
        has_subcategories = any('subcategories' in data_dic[sid] for sid in data_dic.keys())
        
        if has_subcategories:
            # 按子类别分别划分
            return _create_robustness_datasets(
                data_dic, robustness_split_ratio, split_mode, random_seed,
                transform_train, transform_test, enable_downsample, downsample_factor
            )
    
    
    # 训练前统一进行降采样（如果启用）
    if enable_downsample and downsample_factor > 1:
        data_dic = apply_downsample_to_data_dict(data_dic, downsample_factor)
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
    
    # 统一进行数据分割
    t_split_start = time.perf_counter()
    if split_mode == 'by_subject':
        # 按 subject 分割
        subject_list = list(data_dic.keys())
        random.shuffle(subject_list)
        split_idx = int(len(subject_list) * split_ratio)
        train_subjects = set(subject_list[:split_idx])
        test_subjects = set(subject_list[split_idx:])
        
        # 打印测试集subject名称
        test_subjects_sorted = sorted(list(test_subjects))
        print(f"    [create_datasets] 测试集包含 {len(test_subjects_sorted)} 个subject:")
        print(f"    [create_datasets] 测试集subjects: {', '.join(test_subjects_sorted)}")
        
        # 创建训练集数据字典
        train_data_dic = {sid: data_dic[sid] for sid in train_subjects}
        # 创建测试集数据字典
        test_data_dic = {sid: data_dic[sid] for sid in test_subjects}
        
        # 合并扩充数据集（如果提供）
        if exclude_train_dic is not None and len(exclude_train_dic) > 0:
            train_data_dic = {**train_data_dic, **exclude_train_dic}
        if exclude_test_dic is not None and len(exclude_test_dic) > 0:
            test_data_dic = {**test_data_dic, **exclude_test_dic}
        
        # 创建数据集（使用内部类来直接传入已分割的数据）
        train_dataset = _WaveDatasetFromData(train_data_dic, transform_train)
        test_dataset = _WaveDatasetFromData(test_data_dic, transform_test)
        t_split = time.perf_counter()
        print(f"    [create_datasets] 数据分割耗时: {t_split - t_split_start:.2f}s")
        
    else:
        # 全局分割：对每个人的数据都按照split_ratio划分，然后合并
        # 确保每个人的数据划分比例都是split_ratio
        train_data_list = []
        train_label_list = []
        train_subject_id_list = []
        test_data_list = []
        test_label_list = []
        test_subject_id_list = []
        
        # 对每个人的数据分别按照split_ratio划分
        for subject_id in data_dic.keys():
            data = data_dic[subject_id]['Data']  # (n, channels, 800) - channels可能是1（Data）或480（Channel）
            labels = data_dic[subject_id]['GT']  # (n, 2)
            
            # 打乱当前subject的数据
            n_samples = len(data)
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            data_shuffled = data[indices]
            labels_shuffled = labels[indices]
            
            # 按比例分割当前subject的数据
            split_idx = int(n_samples * split_ratio)
            
            train_data_list.append(data_shuffled[:split_idx])
            train_label_list.append(labels_shuffled[:split_idx])
            train_subject_id_list.extend([subject_id] * split_idx)
            
            test_data_list.append(data_shuffled[split_idx:])
            test_label_list.append(labels_shuffled[split_idx:])
            test_subject_id_list.extend([subject_id] * (n_samples - split_idx))
        
        # 合并所有subject的训练集和测试集
        if len(train_data_list) > 0:
            train_data = np.concatenate(train_data_list, axis=0)
            train_labels = np.concatenate(train_label_list, axis=0)
            train_subject_ids = np.array(train_subject_id_list)
        else:
            train_data = np.array([])
            train_labels = np.array([])
            train_subject_ids = np.array([])
        
        if len(test_data_list) > 0:
            test_data = np.concatenate(test_data_list, axis=0)
            test_labels = np.concatenate(test_label_list, axis=0)
            test_subject_ids = np.array(test_subject_id_list)
        else:
            test_data = np.array([])
            test_labels = np.array([])
            test_subject_ids = np.array([])
        
        # 合并扩充数据集（如果提供）
        if exclude_train_dic is not None and len(exclude_train_dic) > 0:
            for sid, data_dict in exclude_train_dic.items():
                exclude_data = data_dict['Data']
                exclude_labels = data_dict['GT']
                train_data_list.append(exclude_data)
                train_label_list.append(exclude_labels)
                train_subject_id_list.extend([sid] * len(exclude_data))
        
        if exclude_test_dic is not None and len(exclude_test_dic) > 0:
            for sid, data_dict in exclude_test_dic.items():
                exclude_data = data_dict['Data']
                exclude_labels = data_dict['GT']
                test_data_list.append(exclude_data)
                test_label_list.append(exclude_labels)
                test_subject_id_list.extend([sid] * len(exclude_data))
        
        # 重新合并所有数据（包括扩充数据集）
        if len(train_data_list) > 0:
            train_data = np.concatenate(train_data_list, axis=0)
            train_labels = np.concatenate(train_label_list, axis=0)
            train_subject_ids = np.array(train_subject_id_list)
        else:
            train_data = np.array([])
            train_labels = np.array([])
            train_subject_ids = np.array([])
        
        if len(test_data_list) > 0:
            test_data = np.concatenate(test_data_list, axis=0)
            test_labels = np.concatenate(test_label_list, axis=0)
            test_subject_ids = np.array(test_subject_id_list)
        else:
            test_data = np.array([])
            test_labels = np.array([])
            test_subject_ids = np.array([])
        
        # 打乱合并后的数据
        if len(train_data) > 0:
            indices = np.arange(len(train_data))
            np.random.shuffle(indices)
            train_data = train_data[indices]
            train_labels = train_labels[indices]
            train_subject_ids = train_subject_ids[indices]
        
        if len(test_data) > 0:
            indices = np.arange(len(test_data))
            np.random.shuffle(indices)
            test_data = test_data[indices]
            test_labels = test_labels[indices]
            test_subject_ids = test_subject_ids[indices]
        
        # 创建数据集
        train_dataset = _WaveDatasetFromArrays(train_data, train_labels, train_subject_ids, transform_train)
        test_dataset = _WaveDatasetFromArrays(test_data, test_labels, test_subject_ids, transform_test)
    
    return train_dataset, test_dataset


class _WaveDatasetFromData(Dataset):
    """内部辅助类：从已分割的数据字典创建数据集"""
    def __init__(self, data_dic: Dict[str, Dict[str, np.ndarray]], transform: Optional[callable] = None):
        self.transform = transform
        data_list = []
        label_list = []
        subject_id_list = []
        
        for subject_id in data_dic.keys():
            data = data_dic[subject_id]['Data']
            labels = data_dic[subject_id]['GT']
            data_list.append(data)
            label_list.append(labels)
            subject_id_list.extend([subject_id] * len(data))
        
        self.data = np.concatenate(data_list, axis=0)
        self.labels = np.concatenate(label_list, axis=0)
        self.subject_ids = np.array(subject_id_list)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.data[idx].astype(np.float32)
        label = self.labels[idx].astype(np.float32)
        
        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        
        if self.transform is not None:
            data = self.transform(data)
        
        return data, label
    
    def get_subject_id(self, idx: int) -> str:
        return self.subject_ids[idx]


class _WaveDatasetFromArrays(Dataset):
    """内部辅助类：从已分割的数组创建数据集"""
    def __init__(self, data: np.ndarray, labels: np.ndarray, subject_ids: np.ndarray, transform: Optional[callable] = None):
        self.data = data
        self.labels = labels
        self.subject_ids = subject_ids
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.data[idx].astype(np.float32)
        label = self.labels[idx].astype(np.float32)
        
        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        
        if self.transform is not None:
            data = self.transform(data)
        
        return data, label
    
    def get_subject_id(self, idx: int) -> str:
        return self.subject_ids[idx]


def create_dataloaders(
    data_path_or_dic: Union[str, Dict[str, Dict[str, np.ndarray]]],
    batch_size: int = 32,
    split_ratio: float = 0.8,
    split_mode: Literal['by_subject', 'global'] = 'by_subject',
    num_workers: int = 0,
    shuffle_train: bool = True,
    shuffle_test: bool = False,
    random_seed: Optional[int] = None,
    transform_train: Optional[callable] = None,
    transform_test: Optional[callable] = None
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练集和测试集的 DataLoader
    
    Args:
        data_path_or_dic: 数据路径（字符串）或数据字典
            如果是字符串，会从该路径加载数据
            如果是字典，格式为 {subject_id: {'Data': array, 'GT': array}}
        batch_size: 批次大小
        split_ratio: 训练集比例（0-1之间）
        split_mode: 分割模式，'by_subject' 或 'global'
        num_workers: DataLoader 的工作进程数
        shuffle_train: 是否打乱训练集
        shuffle_test: 是否打乱测试集
        random_seed: 随机种子
        transform_train: 训练集的数据变换函数
        transform_test: 测试集的数据变换函数
        
    Returns:
        train_loader: 训练集 DataLoader
        test_loader: 测试集 DataLoader
    """
    # 使用 create_datasets 确保训练集和测试集互为补集
    train_dataset, test_dataset = create_datasets(
        data_path_or_dic=data_path_or_dic,
        split_ratio=split_ratio,
        split_mode=split_mode,
        random_seed=random_seed,
        transform_train=transform_train,
        transform_test=transform_test
    )
    
    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=shuffle_test,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, test_loader


class ContrastiveDataset(Dataset):
    """
    对比学习数据集类
    
    自动获取不同subject的样本对，用于对比学习训练
    """
    
    def __init__(
        self,
        data_dic: Dict[str, Dict[str, np.ndarray]],
        split: Literal['train', 'test'] = 'train',
        split_ratio: float = 0.8,
        split_mode: Literal['by_subject', 'global'] = 'by_subject',
        random_seed: Optional[int] = None,
        transform: Optional[callable] = None,
        pairs_per_sample: int = 1
    ):
        """
        初始化对比学习数据集
        
        Args:
            data_dic: 数据字典，格式为 {subject_id: {'Data': array, 'GT': array}}
            split: 数据集类型，'train' 或 'test'
            split_ratio: 训练集比例（0-1之间）
            split_mode: 分割模式
                - 'by_subject': 按 subject 分割
                - 'global': 全局分割
            random_seed: 随机种子
            transform: 可选的数据变换函数
            pairs_per_sample: 每个样本生成多少个配对（默认1个）
        """
        self.data_dic = data_dic
        self.split = split
        self.split_ratio = split_ratio
        self.split_mode = split_mode
        self.transform = transform
        self.pairs_per_sample = pairs_per_sample
        
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
        
        # 准备数据
        t_prepare_start = time.perf_counter()
        self.data, self.labels, self.subject_ids = self._prepare_data()
        t_prepare = time.perf_counter()
        if self.split == 'train':
            print(f"      [ContrastiveDataset] 数据准备耗时: {t_prepare - t_prepare_start:.2f}s")
        
        # 构建样本对索引
        t_build_start = time.perf_counter()
        self.pairs = self._build_pairs()
        t_build = time.perf_counter()
        if self.split == 'train':
            print(f"      [ContrastiveDataset] 构建样本对耗时: {t_build - t_build_start:.2f}s (共 {len(self.pairs)} 对)")
    
    def _prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """根据分割模式准备数据"""
        # 如果split_ratio=1.0，说明数据已经分割好了，直接使用
        if self.split_ratio == 1.0:
            # 数据已经分割好，直接合并所有subject的数据
            data_list = []
            label_list = []
            subject_id_list = []
            
            for subject_id in self.data_dic.keys():
                data = self.data_dic[subject_id]['Data']  # 可能是1通道或480通道
                labels = self.data_dic[subject_id]['GT']
                
                if len(data) > 0:
                    data_list.append(data)
                    label_list.append(labels)
                    subject_id_list.extend([subject_id] * len(data))
            
            if len(data_list) == 0:
                raise ValueError(f"{self.split}集数据为空！")
            
            data_array = np.concatenate(data_list, axis=0)
            label_array = np.concatenate(label_list, axis=0)
            subject_id_array = np.array(subject_id_list)
            
            return data_array, label_array, subject_id_array
        
        # 否则，根据split_mode进行分割
        if self.split_mode == 'by_subject':
            return self._split_by_subject()
        else:
            return self._split_global()
    
    def _split_by_subject(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按 subject 分割数据"""
        subject_list = list(self.data_dic.keys())
        random.shuffle(subject_list)
        
        split_idx = int(len(subject_list) * self.split_ratio)
        
        if self.split == 'train':
            selected_subjects = subject_list[:split_idx]
        else:
            selected_subjects = subject_list[split_idx:]
        
        data_list = []
        label_list = []
        subject_id_list = []
        
        for subject_id in selected_subjects:
            data = self.data_dic[subject_id]['Data']  # 可能是1通道或480通道
            labels = self.data_dic[subject_id]['GT']
            
            # 确保数据不为空
            if len(data) > 0:
                data_list.append(data)
                label_list.append(labels)
                subject_id_list.extend([subject_id] * len(data))
        
        # 检查是否有数据
        if len(data_list) == 0:
            raise ValueError(
                f"分割后的{self.split}集为空！可能的原因：\n"
                f"1. 数据分割比例不合适（当前split_ratio={self.split_ratio}）\n"
                f"2. 某些subject的数据为空\n"
                f"3. 总subject数量太少\n"
                f"请检查数据分割比例或数据字典。"
            )
        
        data_array = np.concatenate(data_list, axis=0)
        label_array = np.concatenate(label_list, axis=0)
        subject_id_array = np.array(subject_id_list)
        
        return data_array, label_array, subject_id_array
    
    def _split_global(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        全局分割数据：对每个人的数据都按照split_ratio划分，然后合并
        确保每个人的数据划分比例都是split_ratio
        """
        train_data_list = []
        train_label_list = []
        train_subject_id_list = []
        test_data_list = []
        test_label_list = []
        test_subject_id_list = []
        
        # 对每个人的数据分别按照split_ratio划分
        for subject_id in self.data_dic.keys():
            data = self.data_dic[subject_id]['Data']  # 可能是1通道或480通道
            labels = self.data_dic[subject_id]['GT']
            
            # 打乱当前subject的数据
            n_samples = len(data)
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            data_shuffled = data[indices]
            labels_shuffled = labels[indices]
            
            # 按比例分割当前subject的数据
            split_idx = int(n_samples * self.split_ratio)
            
            train_data_list.append(data_shuffled[:split_idx])
            train_label_list.append(labels_shuffled[:split_idx])
            train_subject_id_list.extend([subject_id] * split_idx)
            
            test_data_list.append(data_shuffled[split_idx:])
            test_label_list.append(labels_shuffled[split_idx:])
            test_subject_id_list.extend([subject_id] * (n_samples - split_idx))
        
        # 合并所有subject的训练集和测试集
        if len(train_data_list) > 0:
            all_train_data = np.concatenate(train_data_list, axis=0)
            all_train_labels = np.concatenate(train_label_list, axis=0)
            all_train_subject_ids = np.array(train_subject_id_list)
        else:
            all_train_data = np.array([])
            all_train_labels = np.array([])
            all_train_subject_ids = np.array([])
        
        if len(test_data_list) > 0:
            all_test_data = np.concatenate(test_data_list, axis=0)
            all_test_labels = np.concatenate(test_label_list, axis=0)
            all_test_subject_ids = np.array(test_subject_id_list)
        else:
            all_test_data = np.array([])
            all_test_labels = np.array([])
            all_test_subject_ids = np.array([])
        
        # 打乱合并后的数据
        if self.split == 'train':
            if len(all_train_data) > 0:
                indices = np.arange(len(all_train_data))
                np.random.shuffle(indices)
                return all_train_data[indices], all_train_labels[indices], all_train_subject_ids[indices]
            else:
                return all_train_data, all_train_labels, all_train_subject_ids
        else:
            if len(all_test_data) > 0:
                indices = np.arange(len(all_test_data))
                np.random.shuffle(indices)
                return all_test_data[indices], all_test_labels[indices], all_test_subject_ids[indices]
            else:
                return all_test_data, all_test_labels, all_test_subject_ids
    
    def _build_pairs(self) -> list:
        """
        构建样本对（优化版本：使用向量化操作和预计算）
        
        Returns:
            pairs: 样本对列表，每个元素为 (anchor_idx, positive_idx, negative_idx, label)
                label: 1表示positive pair（相同subject），0表示negative pair（不同subject）
        """
        pairs = []
        n_samples = len(self.data)
        
        # 预计算：为每个subject建立索引映射
        unique_subjects = np.unique(self.subject_ids)
        subject_to_indices = {}
        for sid in unique_subjects:
            indices = np.where(self.subject_ids == sid)[0]
            subject_to_indices[sid] = indices
        
        # 预计算：为每个anchor预生成所有可能的配对索引
        # 使用numpy的随机数生成器批量生成随机索引，避免循环中的多次调用
        rng = np.random.default_rng()
        
        # 为每个样本预生成pairs_per_sample个配对
        for anchor_idx in range(n_samples):
            anchor_subject = self.subject_ids[anchor_idx]
            
            # 获取同subject的其他样本索引（排除自己）
            same_subject_indices = subject_to_indices[anchor_subject]
            positive_candidates = same_subject_indices[same_subject_indices != anchor_idx]
            
            # 获取不同subject的列表（预计算，避免每次循环都重新计算）
            different_subjects = [sid for sid in unique_subjects if sid != anchor_subject]
            
            # 批量生成pairs_per_sample个配对
            for _ in range(self.pairs_per_sample):
                # 选择positive样本
                if len(positive_candidates) > 0:
                    positive_idx = rng.choice(positive_candidates)
                    pairs.append((anchor_idx, positive_idx, 1))  # label=1表示positive
                
                # 选择negative样本
                if len(different_subjects) > 0:
                    # 随机选择一个不同的subject
                    negative_subject = rng.choice(different_subjects)
                    negative_candidates = subject_to_indices[negative_subject]
                    negative_idx = rng.choice(negative_candidates)
                    pairs.append((anchor_idx, negative_idx, 0))  # label=0表示negative
        
        return pairs
    
    def __len__(self) -> int:
        """返回数据集大小（样本对的数量）"""
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        获取单个样本对
        
        Args:
            idx: 样本对索引
            
        Returns:
            anchor: anchor样本 (10, 800)
            positive: positive/negative样本 (10, 800)
            label: 标签，1表示positive pair，0表示negative pair
            anchor_label: anchor样本的血压标签 (2,)
            other_label: other样本的血压标签 (2,)
        """
        anchor_idx, other_idx, pair_label = self.pairs[idx]
        
        anchor_data = self.data[anchor_idx].astype(np.float32)
        other_data = self.data[other_idx].astype(np.float32)
        anchor_label = self.labels[anchor_idx].astype(np.float32)
        other_label = self.labels[other_idx].astype(np.float32)
        
        # 转换为torch tensor
        anchor_data = torch.from_numpy(anchor_data)
        other_data = torch.from_numpy(other_data)
        anchor_label = torch.from_numpy(anchor_label)
        other_label = torch.from_numpy(other_label)
        pair_label = torch.tensor(pair_label, dtype=torch.long)
        
        # 应用变换（如果有）
        if self.transform is not None:
            anchor_data = self.transform(anchor_data)
            other_data = self.transform(other_data)
        
        return anchor_data, other_data, pair_label, anchor_label, other_label


def create_contrastive_datasets(
    data_path_or_dic: Union[str, Dict[str, Dict[str, np.ndarray]]],
    split_ratio: float = 0.8,
    split_mode: Literal['by_subject', 'global'] = 'by_subject',
    random_seed: Optional[int] = None,
    transform_train: Optional[callable] = None,
    transform_test: Optional[callable] = None,
    pairs_per_sample: int = 1,
    use_data_type: str = 'Data',
    enable_downsample: bool = False,
    downsample_factor: int = 4,
    data_category: str = 'default',
    robustness_split_ratio: float = 0.0,
    exclude_train_dic: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    exclude_test_dic: Optional[Dict[str, Dict[str, np.ndarray]]] = None
) -> Tuple[ContrastiveDataset, ContrastiveDataset]:
    """
    创建对比学习的训练集和测试集
    
    Args:
        data_path_or_dic: 数据路径或数据字典
        split_ratio: 训练集比例（用于default类别）
        split_mode: 分割模式
        random_seed: 随机种子
        transform_train: 训练集变换
        transform_test: 测试集变换
        pairs_per_sample: 每个样本生成多少个配对
        use_data_type: 使用的数据类型，'Data' 或 'Channel'
        enable_downsample: 是否启用降采样
        downsample_factor: 降采样倍率
        data_category: 数据类别，'default' 或其他鲁棒性实验类别
        robustness_split_ratio: 鲁棒性实验的划分比例
        
    Returns:
        train_dataset: 训练集
        test_dataset: 测试集
    """
    if isinstance(data_path_or_dic, str):
        # 检查是否是.npz文件
        if data_path_or_dic.endswith('.npz'):
            # 使用新的加载函数
            data_dic = load_data_from_npz(data_path_or_dic, data_category=data_category, use_data_type=use_data_type)
        else:
            # 使用旧的加载函数（文件夹）
            data_dic = load_data_from_path(data_path_or_dic, use_data_type=use_data_type)
    else:
        data_dic = data_path_or_dic
    
    # 训练前统一进行降采样（如果启用）
    if enable_downsample and downsample_factor > 1:
        data_dic = apply_downsample_to_data_dict(data_dic, downsample_factor)
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
    
    # 统一进行数据分割
    if split_mode == 'by_subject':
        subject_list = list(data_dic.keys())
        random.shuffle(subject_list)
        split_idx = int(len(subject_list) * split_ratio)
        train_subjects = set(subject_list[:split_idx])
        test_subjects = set(subject_list[split_idx:])
        
        # 打印测试集subject名称
        test_subjects_sorted = sorted(list(test_subjects))
        print(f"    [create_contrastive_datasets] 测试集包含 {len(test_subjects_sorted)} 个subject:")
        print(f"    [create_contrastive_datasets] 测试集subjects: {', '.join(test_subjects_sorted)}")
        
        # 检查分割结果
        if len(train_subjects) == 0:
            raise ValueError(
                f"训练集为空！split_ratio={split_ratio} 导致没有subject被分配到训练集。"
                f"总subject数量: {len(subject_list)}"
            )
        if len(test_subjects) == 0:
            raise ValueError(
                f"测试集为空！split_ratio={split_ratio} 导致没有subject被分配到测试集。"
                f"总subject数量: {len(subject_list)}"
            )
        
        train_data_dic = {sid: data_dic[sid] for sid in train_subjects}
        test_data_dic = {sid: data_dic[sid] for sid in test_subjects}
        
        # 合并扩充数据集（如果提供）
        if exclude_train_dic is not None and len(exclude_train_dic) > 0:
            train_data_dic = {**train_data_dic, **exclude_train_dic}
        if exclude_test_dic is not None and len(exclude_test_dic) > 0:
            test_data_dic = {**test_data_dic, **exclude_test_dic}
        
        # 注意：split_ratio=1.0 表示数据已经分割好，split_mode参数不再起作用
        # 但为了保持一致性，仍然传入原始的split_mode
        print("    [create_contrastive_datasets] 创建训练集...")
        train_dataset = ContrastiveDataset(
            train_data_dic, 'train', 1.0, split_mode, random_seed,
            transform_train, pairs_per_sample
        )
        print("    [create_contrastive_datasets] 创建测试集...")
        test_dataset = ContrastiveDataset(
            test_data_dic, 'test', 1.0, split_mode, random_seed,
            transform_test, pairs_per_sample
        )
    else:
        # 全局分割：对每个人的数据都按照split_ratio划分，然后合并
        # 确保每个人的数据划分比例都是split_ratio
        train_data_list = []
        train_label_list = []
        train_subject_id_list = []
        test_data_list = []
        test_label_list = []
        test_subject_id_list = []
        
        # 对每个人的数据分别按照split_ratio划分
        for subject_id in data_dic.keys():
            if not data_dic[subject_id]:
                continue

            data = data_dic[subject_id]['Data']  # 可能是1通道或480通道
            labels = data_dic[subject_id]['GT']
            
            # 打乱当前subject的数据
            n_samples = len(data)
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            
            data_shuffled = data[indices]
            labels_shuffled = labels[indices]
            
            # 按比例分割当前subject的数据
            split_idx = int(n_samples * split_ratio)
            
            train_data_list.append(data_shuffled[:split_idx])
            train_label_list.append(labels_shuffled[:split_idx])
            train_subject_id_list.extend([subject_id] * split_idx)
            
            test_data_list.append(data_shuffled[split_idx:])
            test_label_list.append(labels_shuffled[split_idx:])
            test_subject_id_list.extend([subject_id] * (n_samples - split_idx))
        
        # 合并扩充数据集（如果提供）
        if exclude_train_dic is not None and len(exclude_train_dic) > 0:
            for sid, data_dict in exclude_train_dic.items():
                exclude_data = data_dict['Data']
                exclude_labels = data_dict['GT']
                train_data_list.append(exclude_data)
                train_label_list.append(exclude_labels)
                train_subject_id_list.extend([sid] * len(exclude_data))
        
        if exclude_test_dic is not None and len(exclude_test_dic) > 0:
            for sid, data_dict in exclude_test_dic.items():
                exclude_data = data_dict['Data']
                exclude_labels = data_dict['GT']
                test_data_list.append(exclude_data)
                test_label_list.append(exclude_labels)
                test_subject_id_list.extend([sid] * len(exclude_data))
        
        # 合并所有subject的训练集和测试集（包括扩充数据集）
        if len(train_data_list) > 0:
            train_data = np.concatenate(train_data_list, axis=0)
            train_labels = np.concatenate(train_label_list, axis=0)
            train_subject_ids = np.array(train_subject_id_list)
        else:
            train_data = np.array([])
            train_labels = np.array([])
            train_subject_ids = np.array([])
        
        if len(test_data_list) > 0:
            test_data = np.concatenate(test_data_list, axis=0)
            test_labels = np.concatenate(test_label_list, axis=0)
            test_subject_ids = np.array(test_subject_id_list)
        else:
            test_data = np.array([])
            test_labels = np.array([])
            test_subject_ids = np.array([])
        
        # 检查分割结果
        if len(train_data) == 0:
            raise ValueError(
                f"训练集为空！split_ratio={split_ratio} 导致没有数据被分配到训练集。"
            )
        if len(test_data) == 0:
            raise ValueError(
                f"测试集为空！split_ratio={split_ratio} 导致没有数据被分配到测试集。"
            )
        
        # 打乱合并后的数据
        if len(train_data) > 0:
            indices = np.arange(len(train_data))
            np.random.shuffle(indices)
            train_data = train_data[indices]
            train_labels = train_labels[indices]
            train_subject_ids = train_subject_ids[indices]
        
        if len(test_data) > 0:
            indices = np.arange(len(test_data))
            np.random.shuffle(indices)
            test_data = test_data[indices]
            test_labels = test_labels[indices]
            test_subject_ids = test_subject_ids[indices]
        
        # 创建临时数据字典用于ContrastiveDataset
        train_data_dic = {}
        test_data_dic = {}
        
        for i, sid in enumerate(train_subject_ids):
            if sid not in train_data_dic:
                train_data_dic[sid] = {'Data': [], 'GT': []}
            train_data_dic[sid]['Data'].append(train_data[i])
            train_data_dic[sid]['GT'].append(train_labels[i])
        
        for sid in train_data_dic:
            train_data_dic[sid]['Data'] = np.array(train_data_dic[sid]['Data'])
            train_data_dic[sid]['GT'] = np.array(train_data_dic[sid]['GT'])
        
        for i, sid in enumerate(test_subject_ids):
            if sid not in test_data_dic:
                test_data_dic[sid] = {'Data': [], 'GT': []}
            test_data_dic[sid]['Data'].append(test_data[i])
            test_data_dic[sid]['GT'].append(test_labels[i])
        
        for sid in test_data_dic:
            test_data_dic[sid]['Data'] = np.array(test_data_dic[sid]['Data'])
            test_data_dic[sid]['GT'] = np.array(test_data_dic[sid]['GT'])
        
        # 检查数据字典是否为空
        if len(train_data_dic) == 0:
            raise ValueError("训练集数据字典为空！")
        if len(test_data_dic) == 0:
            raise ValueError("测试集数据字典为空！")
        
        # 注意：split_ratio=1.0 表示数据已经分割好，split_mode参数不再起作用
        # 但为了保持一致性，仍然传入原始的split_mode
        train_dataset = ContrastiveDataset(
            train_data_dic, 'train', 1.0, split_mode, random_seed,
            transform_train, pairs_per_sample
        )
        test_dataset = ContrastiveDataset(
            test_data_dic, 'test', 1.0, split_mode, random_seed,
            transform_test, pairs_per_sample
        )
    
    return train_dataset, test_dataset


def create_contrastive_dataloaders(
    data_path_or_dic: Union[str, Dict[str, Dict[str, np.ndarray]]],
    batch_size: int = 32,
    split_ratio: float = 0.8,
    split_mode: Literal['by_subject', 'global'] = 'by_subject',
    num_workers: int = 0,
    shuffle_train: bool = True,
    shuffle_test: bool = False,
    random_seed: Optional[int] = None,
    transform_train: Optional[callable] = None,
    transform_test: Optional[callable] = None,
    pairs_per_sample: int = 1,
    use_data_type: str = 'Data'
) -> Tuple[DataLoader, DataLoader]:
    """
    创建对比学习的DataLoader
    
    Args:
        data_path_or_dic: 数据路径或数据字典
        batch_size: 批次大小
        split_ratio: 训练集比例
        split_mode: 分割模式
        num_workers: DataLoader工作进程数
        shuffle_train: 是否打乱训练集
        shuffle_test: 是否打乱测试集
        random_seed: 随机种子
        transform_train: 训练集变换
        transform_test: 测试集变换
        pairs_per_sample: 每个样本生成多少个配对
        use_data_type: 使用的数据类型，'Data' 或 'Channel'
        
    Returns:
        train_loader: 训练集DataLoader
        test_loader: 测试集DataLoader
    """
    train_dataset, test_dataset = create_contrastive_datasets(
        data_path_or_dic=data_path_or_dic,
        split_ratio=split_ratio,
        split_mode=split_mode,
        random_seed=random_seed,
        transform_train=transform_train,
        transform_test=transform_test,
        pairs_per_sample=pairs_per_sample,
        use_data_type=use_data_type
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=shuffle_test,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, test_loader