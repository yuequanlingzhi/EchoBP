"""
ROI (Region of Interest) 相关函数
"""

import numpy as np


def find_best_continuous_block(fusion_indices, total_channels=480, window_size=21):
    """
    根据离散的 fusion_indices，寻找最佳的连续通道块。
    策略：滑动窗口搜索，优先最大化包含的特征通道数，其次最小化中心偏移。
    """
    if len(fusion_indices) == 0:
        # 如果没有输入，默认取中间
        start = (total_channels - window_size) // 2
        return np.arange(start, start + window_size)

    # 确保转换为 numpy 数组方便计算
    target_indices = np.array(fusion_indices)
    
    best_start = 0
    max_hits = -1       # 窗口内包含的目标通道数量
    min_dist = float('inf') # 中心偏移距离

    # 遍历所有可能的起始位置
    # 比如总长240，窗口21，有效起始点是 0 到 219
    for start in range(total_channels - window_size + 1):
        end = start + window_size
        
        # 1. 计算当前窗口包含了多少个目标索引
        # 使用逻辑索引快速筛选
        in_window = target_indices[(target_indices >= start) & (target_indices < end)]
        hits = len(in_window)
        
        # 2. 计算中心度 (只有当命中数有竞争力时才计算)
        # 如果命中数比当前最大值小，直接跳过，节省计算
        if hits < max_hits:
            continue
            
        current_dist = float('inf')
        if hits > 0:
            # 目标索引的重心
            indices_center = np.mean(in_window)
            # 当前窗口的几何中心
            window_center = start + (window_size - 1) / 2.0
            # 计算距离
            current_dist = abs(indices_center - window_center)
        
        # 3. 更新最佳窗口
        # 逻辑：优先 hits 多；如果 hits 一样，选 dist 小的
        if hits > max_hits:
            max_hits = hits
            min_dist = current_dist
            best_start = start
        elif hits == max_hits:
            if current_dist < min_dist:
                min_dist = current_dist
                best_start = start
                
    # 生成连续的索引数组
    continuous_indices = np.arange(best_start, best_start + window_size)
    
    return continuous_indices

