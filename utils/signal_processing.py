"""
信号处理函数
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, lfilter, filtfilt, find_peaks, sosfilt, sosfiltfilt, firwin
from scipy.ndimage import gaussian_filter1d
from .constants import Fc, B, Fs, Tw, len_chirp, len_cycle, dist_min, dist_max


def correlation_lags(in1_len, in2_len, mode='full'):
    """
    计算相关延迟
    """
    if mode == "full":
        lags = np.arange(-in2_len + 1, in1_len)
    elif mode == "same":
        lags = np.arange(-in2_len + 1, in1_len)
        mid = lags.size // 2
        lag_bound = in1_len // 2
        if in1_len % 2 == 0:
            lags = lags[(mid - lag_bound):(mid + lag_bound)]
        else:
            lags = lags[(mid - lag_bound):(mid + lag_bound) + 1]
    elif mode == "valid":
        lag_bound = in1_len - in2_len
        if lag_bound >= 0:
            lags = np.arange(lag_bound + 1)
        else:
            lags = np.arange(lag_bound, 1)
    return lags


def delay_cal(data, ref_sig):
    """
    计算数据和参考信号的延迟
    """
    correlation = signal.correlate(data, ref_sig, mode="full")
    lags = correlation_lags(data.size, ref_sig.size, mode="full")
    lag = lags[np.argmax(correlation)]
    return lag


def butter_bandpass(lowcut, highcut, Fs, order=5):
    """
    设计巴特沃斯带通滤波器（SOS形式）
    返回: sos - 二阶节系数，数值更稳定，特别适合高阶滤波器
    """
    nyq = 0.5 * Fs
    low = lowcut / nyq
    high = highcut / nyq
    sos = butter(order, [low, high], btype='band', output='sos')
    return sos


def butter_bandpass_filter(data, lowcut, highcut, Fs, order=5):
    """
    应用巴特沃斯带通滤波器（使用SOS形式）
    """
    sos = butter_bandpass(lowcut, highcut, Fs, order)
    y = sosfilt(sos, data)
    return y


def bandpass_zero_phase(data, lowcut, highcut, fs, order=4):
    """
    零相位带通滤波（使用SOS形式）
    data: ndarray，任意形状，默认沿最后一维做滤波（time 轴）
    lowcut, highcut: 截止频率 (Hz)
    fs: 采样频率 (Hz)
    order: 巴特沃斯滤波器阶数
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    sos = butter(order, [low, high], btype='band', output='sos')
    # 零相位滤波，沿最后一维（time 维）做
    filtered = sosfiltfilt(sos, data, axis=-1)
    return filtered


# ==================== FIR 滤波器版本 ====================

def fir_bandpass(lowcut, highcut, Fs, numtaps=None, order=5, window='hamming'):
    """
    设计 FIR 带通滤波器
    返回: b - FIR 滤波器系数（分子系数，分母为1）
    
    Args:
        lowcut, highcut: 截止频率 (Hz)
        Fs: 采样频率 (Hz)
        numtaps: FIR 滤波器长度（抽头数）。如果为 None，则根据 order 自动计算
        order: IIR 等效阶数，用于自动计算 numtaps（如果 numtaps 为 None）
        window: 窗函数类型，默认 'hamming'，可选 'hann', 'blackman', 'kaiser' 等
    """
    nyq = 0.5 * Fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # 如果未指定 numtaps，根据等效 IIR 阶数估算
    # FIR 通常需要更多抽头数才能达到类似 IIR 的性能
    # 经验公式：numtaps ≈ 4 * order 或根据过渡带宽计算
    if numtaps is None:
        # 估算过渡带宽（假设通带边缘到阻带边缘的距离）
        transition_width = min(lowcut, highcut - lowcut) / Fs
        if transition_width > 0:
            # 使用经验公式：numtaps ≈ 4 / transition_width
            numtaps = int(4 / transition_width)
            # 确保是奇数（对称滤波器）
            if numtaps % 2 == 0:
                numtaps += 1
            # 设置最小和最大抽头数
            numtaps = max(21, 4*order * 10+1)
        else:
            # 默认值：约为等效 IIR 阶数的 4-8 倍
            numtaps = 4 * order * 2 + 1
    
    # 设计 FIR 带通滤波器
    # pass_zero=False 表示带通滤波器（不是低通或高通）
    # low 和 high 已经是归一化频率（相对于 Nyquist），所以 nyq=1.0（默认）
    b = firwin(numtaps, [low, high], pass_zero=False, window=window)
    return b


def fir_bandpass_filter(data, lowcut, highcut, Fs, numtaps=None, order=5, window='hamming'):
    """
    应用 FIR 带通滤波器
    
    Args:
        data: 输入数据
        lowcut, highcut: 截止频率 (Hz)
        Fs: 采样频率 (Hz)
        numtaps: FIR 滤波器长度（抽头数）。如果为 None，则根据 order 自动计算
        order: IIR 等效阶数，用于自动计算 numtaps
        window: 窗函数类型
    """
    b = fir_bandpass(lowcut, highcut, Fs, numtaps=numtaps, order=order, window=window)
    # FIR 滤波器：y = lfilter(b, [1.0], x)，分母为 [1.0]
    y = lfilter(b, [1.0], data)
    return y


def fir_bandpass_zero_phase(data, lowcut, highcut, fs, numtaps=None, order=4, window='hamming'):
    """
    FIR 零相位带通滤波
    data: ndarray，任意形状，默认沿最后一维做滤波（time 轴）
    lowcut, highcut: 截止频率 (Hz)
    fs: 采样频率 (Hz)
    numtaps: FIR 滤波器长度（抽头数）。如果为 None，则根据 order 自动计算
    order: IIR 等效阶数，用于自动计算 numtaps
    window: 窗函数类型，默认 'hamming'
    
    注意：FIR 滤波器本身具有线性相位，使用 filtfilt 可以实现零相位
    """
    b = fir_bandpass(lowcut, highcut, fs, numtaps=numtaps, order=order, window=window)
    # FIR 零相位滤波，沿最后一维（time 维）做
    # FIR 滤波器：filtfilt(b, [1.0], x)
    filtered = filtfilt(b, [1.0], data, axis=-1)
    return filtered


def get_cycles(original_data, trans_sw_cos):
    """
    计算信号中的 chirp 数量
    """
    interested_signal = original_data
    if interested_signal.dtype == 'int16':
        interested_signal = interested_signal / 32768
    ref_data = trans_sw_cos  # 发射信号
    lag = delay_cal(interested_signal[48000:48000 + len_chirp * 6], ref_data)

    # 过滤接收信号，只取FMCW带宽内的信号
    lowcut = Fc - 500
    highcut = Fc + B + 500
    # interested_signal_filtered = butter_bandpass_filter(interested_signal, lowcut, highcut, Fs, order=5)
    # ref_data_filtered = butter_bandpass_filter(ref_data, lowcut, highcut, Fs, order=5)
    interested_signal_filtered = fir_bandpass_filter(interested_signal, lowcut, highcut, Fs, order=7)
    ref_data_filtered = fir_bandpass_filter(ref_data, lowcut, highcut, Fs, order=7)
    lag2 = delay_cal(ref_data_filtered, ref_data)
    lag = int((lag + lag2) % (Fs * Tw))  # 确定延迟

    # 计算chirp数量
    sig_cycles = int((len(interested_signal_filtered) - (lag)) / len_chirp)
    return sig_cycles


def get_lag(original_data, trans_sw):
    """
    计算信号延迟
    
    改进说明：
    - 对接收信号和参考信号都进行滤波，消除群延时影响
    - 虽然参考信号理论上很干净，但滤波后与接收信号保持一致
    - 如果两者都经过相同滤波器，相对延迟不变，群延时自动抵消
    
    群延时问题：
    - IIR 滤波器（如巴特沃斯）有频率相关的群延时
    - 如果只有接收信号被滤波，而参考信号没有，会导致时间偏移
    - 对两者都滤波可以消除群延时的影响
    """
    interested_signal = original_data
    
    if interested_signal.dtype == 'int16':
        interested_signal = interested_signal / 32768
    
    ref_data = trans_sw  # 发射信号（生成的 chirp）
    
    # 对接收信号和参考信号都进行相同的带通滤波
    # 目的：1. 去除接收信号的带外噪声
    #       2. 消除群延时影响（两者相对延迟不变）
    lowcut = Fc - 500
    highcut = Fc + B + 500
    
    # interested_signal_filtered = butter_bandpass_filter(
    #     interested_signal, lowcut, highcut, Fs, order=5
    # )
    # ref_data_filtered = butter_bandpass_filter(
    #     ref_data, lowcut, highcut, Fs, order=5
    # )
    interested_signal_filtered = fir_bandpass_filter(interested_signal, lowcut, highcut, Fs, order=5)
    ref_data_filtered = fir_bandpass_filter(ref_data, lowcut, highcut, Fs, order=5)
    
    # 用滤波后的信号计算延迟
    # 由于两者都经过相同滤波器，群延时自动抵消
    lag = delay_cal(
        interested_signal_filtered[48000:48000 + len_chirp * 6], 
        ref_data_filtered
    )
    
    # 确保延迟在合理范围内
    lag = int(lag % (Fs * Tw))
    
    return lag


def get_matrix(original_data, lag, fixed_cycles):
    """
    将信号分帧成矩阵
    
    优化：使用 reshape 方法替代循环，大幅提高效率
    由于数据是连续存储的，可以直接切片然后 reshape，避免创建大索引数组
    """
    interested_signal = original_data
    
    if interested_signal.dtype == 'int16':
        interested_signal = interested_signal / 32768

    lowcut = Fc - 500
    highcut = Fc + B + 500
    # 计算chirp数量
    # interested_signal_filtered = butter_bandpass_filter(interested_signal, lowcut, highcut, Fs, order=7)
    interested_signal_filtered = fir_bandpass_filter(interested_signal, lowcut, highcut, Fs, order=5)
    sig_cycles = int((len(interested_signal_filtered) - (lag)) / len_chirp)
    fixed_cycles = sig_cycles if fixed_cycles == None else fixed_cycles
    
    num_cycles = min(fixed_cycles, sig_cycles)
    
    if num_cycles == 0:
        return np.zeros((fixed_cycles, len_chirp))
    
    # 计算需要的总长度
    total_length = num_cycles * len_chirp
    end_idx = lag + total_length
    
    if end_idx <= len(interested_signal_filtered):
        # 如果数据足够，直接切片和reshape（最快的方法）
        # 这是最优方案：连续内存访问，无索引数组开销
        segment = interested_signal_filtered[lag:end_idx]
        matrix_data = segment.reshape(num_cycles, len_chirp)
    else:
        # 如果数据不够，回退到循环方法（边界情况）
        # 这种情况很少见，但需要处理
        matrix_data = np.zeros((num_cycles, len_chirp), dtype=interested_signal_filtered.dtype)
        for i in range(num_cycles):
            start_idx = lag + i * len_cycle
            end_idx_local = min(start_idx + len_chirp, len(interested_signal_filtered))
            if start_idx < len(interested_signal_filtered):
                matrix_data[i, :end_idx_local - start_idx] = interested_signal_filtered[start_idx:end_idx_local]
    
    # 如果有效片段数小于 fixed_cycles，用零填充
    if num_cycles < fixed_cycles:
        padding = np.zeros((fixed_cycles - num_cycles, len_chirp), dtype=matrix_data.dtype)
        matrix_data = np.vstack([matrix_data, padding])
    
    return matrix_data


def mixed_sw(data, trans_sw_cos, trans_sw_sin, dist_min, dist_max, B, C, Tw):
    """
    混频处理
    """
    mix_sw_cos = data * trans_sw_cos
    mix_sw_sin = data * trans_sw_sin
    lowcut_deltaF = 2 * dist_min * B / C / Tw
    highcut_deltaF = 2 * dist_max * B / C / Tw

    mix_sw_cos_bpf = butter_bandpass_filter(mix_sw_cos, lowcut_deltaF, highcut_deltaF, Fs, order=3)
    mix_sw_sin_bpf = butter_bandpass_filter(mix_sw_sin, lowcut_deltaF, highcut_deltaF, Fs, order=3)

    array_mix_sw = mix_sw_cos_bpf + 1j * mix_sw_sin_bpf
    return mix_sw_cos_bpf, mix_sw_sin_bpf, array_mix_sw


def get_corr(data, ref_data):
    """
    计算相关
    """
    corrs = []
    for mtx in data:
        correlation = signal.correlate(mtx, ref_data, mode="full")
        l = len(correlation) // 2
        correlation = correlation[l:l + 240]
        corrs.append(correlation)

    corrs = np.array(corrs)
    corrs = corrs[:, :]

    corrs_diff = np.diff(corrs, axis=0)
    return corrs[:], corrs_diff[:]


def get_corr_complex(matrix_data, trans_sw_complex):
    """
    计算复数相关，保留 I/Q 信息
    matrix_data: (num_chirps, len_cycle)
    trans_sw_complex: 复数参考信号 (cos + j*sin)
    """
    corrs_complex = []
    # 对每个 chirp 进行匹配滤波
    for i in range(matrix_data.shape[0]):
        res = signal.correlate(matrix_data[i], trans_sw_complex, mode='same')
        corrs_complex.append(res)
    return np.array(corrs_complex)  # Shape: (num_chirps, range_bins)
    # return get_corr_complex_vectorized(matrix_data, trans_sw_complex)
# data: (fixed_cycles, len_cycle)

def get_corr_complex_vectorized(matrix_data, trans_sw_complex):
    """
    严格等效于 scipy.signal.correlate(x, h, mode='same') 
    for real x and complex h.
    """
    from scipy import fft

    num_chirps, L = matrix_data.shape
    L_ref = len(trans_sw_complex)
    
    # 关键：互相关 = 卷积 with reversed-conjugated template
    h_conj_rev = np.conj(trans_sw_complex[::-1])
    
    # 使用 FFT 卷积（现在问题转化为标准卷积）
    fft_len = L + L_ref - 1
    
    H = fft.fft(h_conj_rev, n=fft_len)
    X = fft.fft(matrix_data, n=fft_len, axis=1)
    Y = X * H
    conv_full = fft.ifft(Y, axis=1)
    
    # 现在对卷积结果取 'same'
    start = (fft_len - L) // 2
    conv_same = conv_full[:, start:start + L]
    
    return conv_same

def filter(data):
    """
    高斯滤波
    """
    data = data.transpose(1, 0)
    for i in range(data.shape[0]):
        data[i] = gaussian_filter1d(data[i], sigma=3)
    return data.transpose(1, 0)


def normalize(data):
    """
    归一化
    """
    data = data / np.linalg.norm(data)
    data = data / np.median(np.abs(data))
    return data


def padding(raw_data, dlen):
    """
    数据填充
    """
    padding_data = np.zeros((4, 23, dlen), dtype=np.float32)
    if (raw_data.shape[1] <= dlen):
        padding_data[:, :raw_data.shape[-1], :] = raw_data
    else:
        padding_data = raw_data[:, :dlen, :]
    return padding_data


def get_dist_idxs():
    """
    获取距离索引
    """
    from .constants import bi_flag, C, Nfft
    freq_search = np.linspace(0, Fs // 2, Nfft // 2)
    if bi_flag == 0:
        dist_search = freq_search * C * Tw / (2 * B)
    else:
        dist_search = freq_search * C * Tw / (2 * B * 2)
    dist_idx = (dist_search >= dist_min) & (dist_search <= dist_max)
    return dist_idx

