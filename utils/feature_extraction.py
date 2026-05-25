"""
特征提取和分析函数
"""

import numpy as np
from scipy.signal import correlate, find_peaks
from .constants import threshold


def fit_circle_kasa(x, y):
    """
    使用 Kasa 方法拟合数据点的圆心 (cx, cy) 和半径 R
    x: I 分量 (Real)
    y: Q 分量 (Imag)
    返回: cx, cy, R
    """
    # 构造矩阵 A = [x, y, 1]
    A = np.column_stack((x, y, np.ones_like(x)))
    # 构造向量 b = x^2 + y^2
    b = x**2 + y**2
    
    # 求解线性方程 A * [2cx, 2cy, R^2 - cx^2 - cy^2]^T = b
    # 使用最小二乘法
    try:
        X, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx = X[0] / 2
        cy = X[1] / 2
        R = np.sqrt(X[2] + cx**2 + cy**2)
        return cx, cy, R
    except Exception as e:
        # 如果拟合失败（例如数据点太少或共线），回退到均值中心
        return np.mean(x), np.mean(y), 0


def calculate_periodicity_score(signal_data, fs):
    """
    计算信号的周期性评分 (基于自相关函数)。
    对应理论：[个体短时自相似性]
    评分越高，说明波形形态在时间轴上重复度越高（是好的脉搏波）。
    """
    # 去直流
    sig = signal_data - np.mean(signal_data)
    
    # 计算自相关
    # mode='full' 返回长度 2N-1
    corr = correlate(sig, sig, mode='full')
    corr = corr[len(corr)//2:] # 取正半轴 lag >= 0
    
    # 归一化
    if corr[0] == 0: return 0
    corr_norm = corr / corr[0]
    
    # 寻找第一个显著峰值 (代表一个心跳周期后的相似度)
    # 假设心率范围 40-180 BPM -> 周期 0.33s - 1.5s
    min_lag = int(0.33 * fs)
    max_lag = int(1.5 * fs)
    
    if max_lag >= len(corr_norm):
        max_lag = len(corr_norm) - 1
        
    # 在合理的心率延迟范围内找最大相关性
    valid_window = corr_norm[min_lag:max_lag]
    if len(valid_window) == 0:
        return 0
        
    score = np.max(valid_window)
    return score


def calculate_spectral_entropy(signal_data, fs_time):
    """
    计算信号的谱熵 (Spectral Entropy)。
    熵越低，说明能量越集中（周期性越好）；熵越高，说明信号越像白噪声。
    """
    # 去直流
    signal_data = signal_data - np.mean(signal_data)
    
    # 加窗 FFT
    window = np.hanning(len(signal_data))
    fft_vals = np.abs(np.fft.rfft(signal_data * window))
    
    # 归一化功率谱密度 (PSD)
    psd = fft_vals**2
    psd_sum = np.sum(psd)
    if psd_sum == 0:
        return 100.0 # 返回大值表示无效
        
    psd_norm = psd / psd_sum
    
    # 计算香农熵 (Shannon Entropy)
    # 避免 log(0)
    entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))
    
    # 归一化熵值 (除以 log2(N))，使其在 0-1 之间
    entropy_norm = entropy / np.log2(len(psd_norm))
    
    return entropy_norm


def fuse_channels_pca(waves):
    """
    使用 PCA (SVD) 融合多个通道的波形。
    提取第一主成分 (PC1) 作为融合后的波形。
    """
    # waves shape: (n_channels, n_time_points)
    
    # 1. Z-score 标准化：消除幅度差异，让 PCA 关注形态
    waves_std = (waves - np.mean(waves, axis=1, keepdims=True)) / (np.std(waves, axis=1, keepdims=True) + 1e-10)
    
    # 2. 计算协方差矩阵
    cov_matrix = np.cov(waves_std)
    
    # 3. 特征值分解
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # 4. 取最大特征值对应的特征向量 (即 PC1 的权重)
    # eigh 返回的是从小到大的顺序，所以取最后一个
    pc1_weights = eigenvectors[:, -1]
    
    # 5. 加权融合
    fused_wave = np.dot(pc1_weights, waves)
    
    # 6. 方向校正 (PCA 的方向是随机的，可能导致波形翻转)
    # 策略：计算融合波形与原始波形平均值的相关系数，如果为负则翻转
    mean_wave = np.mean(waves, axis=0)
    if np.corrcoef(fused_wave, mean_wave)[0, 1] < 0:
        fused_wave = -fused_wave
        
    return fused_wave


def alisased_peaks(peaks, wave_data, freq, threshold=0.2, fs=100.0):
    """
    改进版去歧义算法：
    1. 预处理：剔除幅度小于0的负峰。
    2. 结合峰值幅度和 Softmax 概率进行去歧义。
    
    Args:
        peaks (np.array): 候选峰值的索引列表
        wave_data (np.array): 原始波形数据 (用于获取峰值高度)
        freq (float): 预估的心率频率 (Hz)
        threshold (float): 允许的时间误差比例 (0.2 表示 20%)
        fs (float): 采样率
    """
    if len(peaks) == 0:
        return np.array([]), np.array([])

    # --- 步骤 0: 预过滤 (Pre-filtering) ---
    # 剔除幅度小于等于 0 的峰 (非生理性波峰)
    peak_amps_raw = wave_data[peaks]
    
    # 找出正峰的索引 (在 peaks 数组中的下标)
    positive_mask = peak_amps_raw > 0
    
    # 分离正峰和负峰
    positive_peaks = peaks[positive_mask]
    negative_peaks = peaks[~positive_mask] # 这些直接判定为 invalid
    
    # 如果过滤后没有峰了，直接返回
    if len(positive_peaks) < 2:
        # 如果剩下一个正峰，也算有效；剩下的负峰算无效
        return positive_peaks, negative_peaks

    # 更新后续逻辑使用的 peaks 列表，只处理正峰
    processing_peaks = positive_peaks

    # --- 步骤 1: 基于幅度的 Softmax 概率计算 ---
    # 获取所有候选正峰的幅度
    peak_amps = wave_data[processing_peaks]
    
    # 计算 Softmax 概率 (为了数值稳定性，先减去最大值)
    # P_i = exp(A_i) / sum(exp(A_j))
    if len(peak_amps) > 0:
        exp_vals = np.exp(peak_amps - np.max(peak_amps)) 
        probs = exp_vals / np.sum(exp_vals)
        
        # 找出概率最高的前 3 个峰的索引 (Top 3 Indices in 'processing_peaks' array)
        top_k = min(3, len(processing_peaks))
        # argsort 是从小到大，取最后 top_k 个
        top_indices_local = np.argsort(probs)[-top_k:]
        # 获取这些峰在原始信号中的实际位置
        anchor_peaks_set = set(processing_peaks[top_indices_local])
    else:
        anchor_peaks_set = set()
    
    # --- 步骤 2: 结合时间间隔与幅度权重的筛选 ---
    
    actual_interval = fs / freq  # 理论间隔 (点数)
    min_interval = actual_interval * (1 - threshold) # 最小允许间隔
    
    valid_indices = []
    # 默认先加入第一个正峰
    if len(processing_peaks) > 0:
        valid_indices.append(processing_peaks[0])
        
    for i in range(1, len(processing_peaks)):
        current_peak = processing_peaks[i]
        prev_valid_peak = valid_indices[-1]
        
        # 计算当前峰与上一个有效峰的距离
        dist = current_peak - prev_valid_peak
        
        if dist >= min_interval:
            # 情况 A: 距离足够远，符合心率周期，直接接纳
            valid_indices.append(current_peak)
        else:
            # 情况 B: 距离太近 (冲突)
            curr_amp = wave_data[current_peak]
            prev_amp = wave_data[prev_valid_peak]
            
            is_curr_anchor = current_peak in anchor_peaks_set
            is_prev_anchor = prev_valid_peak in anchor_peaks_set
            
            should_swap = False
            
            # 决策逻辑：
            # 1. 如果当前是 Top 3 锚点，而前一个不是 -> 必须换！
            if is_curr_anchor and not is_prev_anchor:
                should_swap = True
            # 2. 如果都不是锚点(或都是)，但当前峰比前一个显著更高 -> 换！
            elif (is_curr_anchor == is_prev_anchor) and (curr_amp > prev_amp):
                should_swap = True
            
            if should_swap:
                # 回溯：移除上一个误判的峰，加入当前更强的峰
                valid_indices.pop()
                valid_indices.append(current_peak)
            else:
                # 保持原样：当前峰被丢弃
                pass

    # 计算最终结果
    valid_indices = np.array(valid_indices, dtype=int)
    
    # 所有的无效峰 = (一开始被剔除的负峰) + (处理过程中被丢弃的正峰)
    # 这里的 invalid_indices 计算逻辑：原始所有输入 peaks 中，不在 valid_indices 里的都是无效的
    invalid_indices = np.setdiff1d(peaks, valid_indices)
    
    return valid_indices, invalid_indices


def multiscale_peak_detection(data):
    """
    基于多尺度的自动峰值检测算法 (修改为检测波峰 Maxima)
    """
    l = len(data)
    # 限制最大尺度，防止计算量过大。
    # 脉搏波一般宽度有限，不需要搜索到信号长度的一半。
    # 假设最大搜索宽度为 1/4 信号长或 50 个点
    max_k = min(l // 2 - 1, 50) 
    
    if max_k < 1:
        return np.array([])

    m = max_k
    n = l
    
    # 步骤2：初始化LP矩阵
    LP = np.zeros((m, n), dtype=int)
    
    # 步骤3：遍历每一个尺度
    for k in range(1, max_k + 1):
        for i in range(k, l - k):
            window = data[i-k : i+k+1]
            # 修改：寻找局部极大值 (Peaks) 而不是极小值
            if data[i] == np.max(window):
                LP[k-1, i] = 1
                
    # 步骤4：计算代价函数 G(i)
    G = np.sum(LP, axis=1)
    
    # 步骤5：找出最优尺度 ks
    if len(G) == 0:
        return np.array([])
    ks = np.argmax(G)
    
    # 步骤6：在最优尺度ks下提取位置
    peak_indices = np.where(LP[ks, :] == 1)[0]
    return peak_indices


def detect_pulse_peaks(fused_wave, fs_time, threshold=threshold):
    """
    综合峰值检测函数：包含频率估计、多尺度检测、去歧义筛选及回退机制。
    
    Args:
        fused_wave (np.array): 输入的脉搏波信号 (1D 数组)。
        fs_time (float): 信号的采样率 (Hz)。
        threshold (float): 去歧义算法的容忍度阈值 (默认 0.25，即允许 25% 误差)。
        
    Returns:
        peaks (np.array): 检测到的有效波峰索引。
        estimated_freq (float): 估算出的主频 (Hz)。
    """
    
    # --- 步骤 A: 预估主频 (FFT Estimation) ---
    n_points = len(fused_wave)
    # 去直流后做 FFT
    fft_vals = np.abs(np.fft.rfft(fused_wave - np.mean(fused_wave)))
    fft_freqs = np.fft.rfftfreq(n_points, d=1/fs_time)
    
    # 限制在合理心率范围 (0.6 Hz - 3.0 Hz)
    mask = (fft_freqs >= 0.6) & (fft_freqs <= 3.0)
    
    estimated_freq = 1.0  # 默认值
    if np.sum(mask) > 0:
        # 在该范围内找能量最大的频率
        target_idx = np.argmax(fft_vals[mask])
        estimated_freq = fft_freqs[mask][target_idx]

    # --- 步骤 B: 多尺度峰值检测 (Candidate Detection) ---
    candidate_peaks = multiscale_peak_detection(fused_wave)
    
    # --- 步骤 C: 去歧义筛选 (De-aliasing) ---
    peaks, invalid_peaks = alisased_peaks(candidate_peaks, fused_wave, estimated_freq, threshold=threshold, fs=fs_time)
    
    # --- 步骤 D: 兜底回退策略 (Fallback) ---
    # 如果高级算法失败（没找到峰），回退到基础的 find_peaks
    if len(peaks) == 0:
        print("  [PeakDetect] Multiscale detection failed, falling back to basic find_peaks.")
        height_threshold = np.std(fused_wave) * 1.0 
        min_dist = int(fs_time * 0.4) # 最小间隔 0.4s
        peaks, _ = find_peaks(fused_wave, distance=min_dist, prominence=height_threshold)

    return peaks, estimated_freq


def extract_features_from_heatmap(displacement_map, fs_time):
    """
    改进版特征提取函数：
    1. 方差筛选 Top 10
    2. 谱熵筛选 Top 5 (最低熵)
    3. PCA 特征融合
    4. 峰值检测
    """
    from .constants import threshold
    
    n_channels = displacement_map.shape[0]
    
    # --- 步骤 1: 粗筛 (Variance) ---
    # 目的：排除完全没有信号的空气通道
    std_values = np.std(displacement_map, axis=1)
    top_k_variance = min(20, n_channels) # 扩大搜索范围到前20
    candidate_indices = np.argsort(std_values)[-top_k_variance:][::-1]
    
    # --- 步骤 2: 精筛 (Self-Similarity / Periodicity) ---
    # 目的：找到形态最稳定的"种子"通道
    periodicity_scores = []
    
    for idx in candidate_indices:
        row_data = displacement_map[idx, :]
        # 计算周期性评分 (0.0 - 1.0)
        score = calculate_periodicity_score(row_data, fs_time)
        periodicity_scores.append((idx, score))
        
    # 按周期性从高到低排序
    periodicity_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 选出第一名作为"参考锚点" (Reference Anchor)
    # 这是我们认为最像脉搏波的信号
    best_idx = periodicity_scores[0][0]
    best_score = periodicity_scores[0][1]
    reference_wave = displacement_map[best_idx, :]

    # --- 步骤 3: 语义一致性筛选 (Independence check) ---
    # 目的：只有与参考波形"长得像"的通道才参与融合，剔除干扰
    fusion_candidates = []
    fusion_indices = []
    
    # 遍历刚才方差最大的前 20 个通道
    for idx in candidate_indices:
        target_wave = displacement_map[idx, :]
        
        # 计算与参考波形的相关系数 (Pearson Correlation)
        # 范围 [-1, 1]
        corr_coef = np.corrcoef(reference_wave, target_wave)[0, 1]
        
        # 阈值判断：只有相关性大于 0.6 的才认为是有效脉搏
        # 如果是噪声，通常与脉搏波的相关性很低
        if corr_coef > 0.6:
            fusion_candidates.append(target_wave)
            fusion_indices.append(idx)
        # 处理反相信号 (Correlation < -0.6)
        elif corr_coef < -0.6:
            fusion_candidates.append(-target_wave) # 翻转后加入
            fusion_indices.append(idx)
            
    # --- 步骤 4: 特征融合 ---
    if len(fusion_candidates) == 0:
        # 极端情况：没有任何相关信号，只用参考波形
        fused_wave = reference_wave
    elif len(fusion_candidates) == 1:
        fused_wave = fusion_candidates[0]
    else:
        # 将列表转为矩阵 (n_selected, time)
        waves_matrix = np.array(fusion_candidates)
        # 使用 PCA 融合 (提取第一主成分)
        fused_wave = fuse_channels_pca(waves_matrix)

    
    peaks, estimated_freq = detect_pulse_peaks(fused_wave, fs_time, threshold=threshold)

    return fused_wave, peaks, fusion_indices

