"""
信号融合函数
"""

import numpy as np
from sklearn.decomposition import FastICA
from .feature_extraction import calculate_spectral_entropy


def weighted_average_fusion(wave1, wave2, fs=100.0):
    """
    基于信号质量(谱熵)的加权平均融合
    """
    # 1. 计算两个通道的谱熵 (熵越小，信号质量越好)
    entropy1 = calculate_spectral_entropy(wave1, fs)
    entropy2 = calculate_spectral_entropy(wave2, fs)
    
    # 2. 计算权重 (熵越小，权重越大)
    # 使用 Softmax 变体来分配权重
    # 添加 epsilon 防止除以零
    w1 = 1 / (entropy1 + 1e-6)
    w2 = 1 / (entropy2 + 1e-6)
    
    weight1 = w1 / (w1 + w2)
    weight2 = w2 / (w1 + w2)
    
    print(f"Fusion Weights -> Ch0: {weight2:.2f} (Entropy: {entropy2:.2f}), Ch1: {weight1:.2f} (Entropy: {entropy1:.2f})")
    
    # 3. 对齐幅度 (可选，防止幅度差异导致抵消)
    # 将 wave2 缩放到 wave1 的幅度水平
    scale = np.std(wave1) / (np.std(wave2) + 1e-10)
    wave2_scaled = wave2 * scale
    
    # 4. 加权融合
    # 注意：需要处理相位反向问题。如果两通道反相，相加会抵消。
    corr = np.corrcoef(wave1, wave2_scaled)[0, 1]
    if corr < 0:
        print("Detected anti-phase, flipping Ch0.")
        wave2_scaled = -wave2_scaled
        
    fused_wave = weight1 * wave1 + weight2 * wave2_scaled
    
    return fused_wave


def ica_fusion(wave1, wave2):
    """
    使用 ICA (独立成分分析) 融合两个通道的信号
    """
    # 构建观察矩阵 (Samples x Features)
    X = np.c_[wave1, wave2]
    
    # 运行 ICA
    ica = FastICA(n_components=2, random_state=42)
    S_ = ica.fit_transform(X)  # 重构信号
    
    # S_ 包含两个成分，我们需要自动判断哪个是脉搏
    # 判据：谱熵低的那个是脉搏
    entropy_0 = calculate_spectral_entropy(S_[:, 0], 100)
    entropy_1 = calculate_spectral_entropy(S_[:, 1], 100)
    
    if entropy_0 < entropy_1:
        best_component = S_[:, 0]
    else:
        best_component = S_[:, 1]
        
    # 恢复幅度 (ICA 输出是归一化的)
    target_std = np.std(wave1)
    best_component = best_component / np.std(best_component) * target_std
    return best_component

