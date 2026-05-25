"""
Chirp 信号生成函数
"""

import numpy as np
from .constants import len_cycle


def generate_chirp(sample_rate, chirp_duration, start_freq, band_width):
    """
    生成线性调频信号 (上扫频)
    
    Args:
        sample_rate: 采样率
        chirp_duration: Chirp 持续时间
        start_freq: 起始频率
        band_width: 带宽
        
    Returns:
        trans_sw_sin: 正弦分量
        trans_sw_cos: 余弦分量
        t: 时间轴
    """
    amp = 1
    B = band_width
    Tw = chirp_duration
    init_phase = 0.0
    Fc = start_freq
    step = 1.0 / sample_rate
    t = np.arange(0.0, Tw, step, dtype='float')
    trans_sw_sin = amp * np.sin(init_phase + 2 * np.pi * (Fc * t + B / Tw / 2 * t ** 2))
    trans_sw_cos = amp * np.cos(init_phase + 2 * np.pi * (Fc * t + B / Tw / 2 * t ** 2))
    return (trans_sw_sin, trans_sw_cos, t)


def generate_chirp1(sample_rate, chirp_duration, start_freq, band_width):
    """
    生成线性调频信号 (下扫频)
    """
    amp = 1
    B = band_width
    Tw = chirp_duration
    init_phase = 0.0
    Fc = start_freq
    step = 1.0 / sample_rate
    t = np.arange(0.0, Tw, step, dtype='float')
    trans_sw_sin = amp * np.sin(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    trans_sw_cos = amp * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    return (trans_sw_sin, trans_sw_cos, t)


def generate_chirp_bilateral(sample_rate, chirp_duration, start_freq, band_width):
    """
    生成双边调频信号 (先上后下)
    """
    amp = 1
    B = band_width
    Tw = chirp_duration
    init_phase = 0.0
    Fc = start_freq
    step = 1.0 / sample_rate
    t = np.arange(0.0, Tw / 2, step, dtype='float')
    t = t[:len_cycle // 2]
    chirp_sin_up = amp * np.sin(init_phase + 2 * np.pi * (Fc * t + B / Tw * t ** 2))
    chirp_cos_up = amp * np.cos(init_phase + 2 * np.pi * (Fc * t + B / Tw * t ** 2))
    chirp_sin_down = amp * np.sin(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    chirp_cos_down = amp * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    trans_sw_sin = np.hstack((chirp_sin_up, chirp_sin_down))
    trans_sw_cos = np.hstack((chirp_cos_up, chirp_cos_down))
    return (trans_sw_sin, trans_sw_cos, t)


def generate_chirp_bilateral1(sample_rate, chirp_duration, start_freq, band_width):
    """
    生成双边调频信号 (先下后上)
    """
    amp = 1
    B = band_width
    Tw = chirp_duration
    init_phase = 0.0
    Fc = start_freq
    step = 1.0 / sample_rate
    t = np.arange(0.0, Tw / 2, step, dtype='float')
    t = t[:len_cycle // 2]
    chirp_sin_up = amp * np.sin(init_phase + 2 * np.pi * (Fc * t + B / Tw * t ** 2))
    chirp_cos_up = amp * np.cos(init_phase + 2 * np.pi * (Fc * t + B / Tw * t ** 2))
    chirp_sin_down = amp * np.sin(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    chirp_cos_down = amp * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    trans_sw_sin = np.hstack((chirp_sin_down, chirp_sin_up))
    trans_sw_cos = np.hstack((chirp_cos_down, chirp_cos_up))
    return (trans_sw_sin, trans_sw_cos, t)


def generate_chirp_bilateral11(sample_rate, chirp_duration, start_freq, band_width):
    """
    生成双边调频信号 (特殊版本)
    注意：此函数在原代码中引用了未定义的变量，可能需要根据实际需求修复
    """
    amp = 1
    B = band_width
    Tw = chirp_duration
    init_phase = 0.0
    Fc = start_freq
    step = 1.0 / sample_rate
    t = np.arange(0.0, Tw / 3, step, dtype='float')
    t = t[:len_cycle // 2]
    chirp_sin_up = amp * np.sin(init_phase + 2 * np.pi * (Fc * t + B / Tw * t ** 2))
    chirp_cos_up = amp * np.cos(init_phase + 2 * np.pi * (Fc * t + B / Tw * t ** 2))
    chirp_sin_down = amp * np.sin(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    chirp_cos_down = amp * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    chirp_cos_down1 = 0 * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    # 修复：使用定义的变量
    trans_sw_sin = np.hstack((chirp_sin_down, chirp_sin_up, chirp_cos_down1))
    trans_sw_cos = np.hstack((chirp_cos_down, chirp_cos_up, chirp_cos_down1))
    return (trans_sw_sin, trans_sw_cos, t)

