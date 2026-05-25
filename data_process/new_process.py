
import numpy as np
from scipy import signal
from scipy.signal import butter, lfilter
from scipy.fftpack import fft
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import re
import os
from scipy.signal import butter, filtfilt
import csv
import math
from datetime import datetime
from scipy.signal import find_peaks, correlate
# from statsmodels.tsa.seasonal import seasonal_decompose
# import bm3d
from sklearn.decomposition import FastICA
from scipy.stats import skew
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.interpolate import interp1d

C = 343.00
Fc = 18000
Tw = 0.010
Tf = 0.0
PRT1 = 0.0
PRT2 = 0.0
B = 4000
Fs = 48000
Ts = 1 / Fs
k = B / Tw
len_flag = round(Fs * Tf)
len_cycle = round(Fs * (Tw + PRT1))
len_chirp = round(Fs * Tw)
len_blank = round(6 * PRT2 * Fs)
Nfft = 1 * round(Tw * Fs)  # 根据需要确定c
dist_min = 0.01  # 最小距离 m
dist_max = 0.5  # 最大距离 m
bi_flag = 0
cyclemnum = 400
time = 16
threshold = 0.35
window_size = 21

padding_length = 421  # run meta.py to get



def generate_chirp(sample_rate, chirp_duration, start_freq, band_width):
    amp = 1
    B = band_width
    Tw = chirp_duration
    init_phase = 0.0
    Fc = start_freq
    step = 1.0 / sample_rate
    t = np.arange(0.0, Tw, step, dtype='float')
    trans_sw_sin = amp * np.sin(init_phase + 2 * np.pi * (Fc * t + B / Tw / 2 * t ** 2))
    trans_sw_cos = amp * np.cos(init_phase + 2 * np.pi * (Fc * t + B / Tw / 2 * t ** 2))
    # plt.figure()
    # plt.plot(trans_sw_sin)
    return (trans_sw_sin, trans_sw_cos, t)

def generate_chirp1(sample_rate, chirp_duration, start_freq, band_width):
    amp = 1
    B = band_width
    Tw = chirp_duration
    init_phase = 0.0
    Fc = start_freq
    step = 1.0 / sample_rate
    t = np.arange(0.0, Tw, step, dtype='float')
    trans_sw_sin = amp * np.sin(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    trans_sw_cos = amp * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
    # plt.figure()
    # plt.plot(trans_sw_sin)
    return (trans_sw_sin, trans_sw_cos, t)


def generate_chirp_bilateral(sample_rate, chirp_duration, start_freq, band_width):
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
  amp = 1
  B = band_width
  Tw = chirp_duration
  init_phase = 0.0
  Fc = start_freq
  step = 1.0 / sample_rate
  t = np.arange(0.0, Tw / 3, step, dtype='float')
  t = t[:len_cycle // 2]
  chirp_sin_up = amp * np.sin(init_phase + 2 * np.pi * (Fc * t + B / Tw * t ** 2))
  chirp_cos_upn = amp * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
  chirp_cos_down1 = 0 * np.cos(init_phase + 2 * np.pi * ((Fc + B) * t - B / Tw * t ** 2))
  trans_sw_sin = np.hstack((chirp_sin_down, chirp_sin_up, chirp_cos_down1))
  trans_sw_cos = np.hstack(( chirp_cos_down, chirp_cos_up,chirp_cos_down1))
  return (trans_sw_sin, trans_sw_cos, t)


def correlation_lags(in1_len, in2_len, mode='full'):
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


# return data and ref_sig alignment lag
# return data and ref_sig alignment lag
def delay_cal(data, ref_sig):
    correlation = signal.correlate(data, ref_sig,
                                   mode="full")  # calculate corelation of data and ref_sig with shift (-in2_len, in1_len)
    lags = correlation_lags(data.size, ref_sig.size, mode="full")
    lag = lags[np.argmax(correlation)]
    return lag

def butter_bandpass(lowcut, highcut, Fs, order=5):
    nyq = 0.5 * Fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def butter_bandpass_filter(data, lowcut, highcut, Fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, Fs, order)
    y = lfilter(b, a, data)
    return y


def get_cycles(original_data, trans_sw_cos):
    interested_signal = original_data
    if interested_signal.dtype == 'int16':
        interested_signal = interested_signal / 32768
    ref_data = trans_sw_cos  # 发射信号
    lag = delay_cal(interested_signal[48000:48000 + len_chirp * 6], ref_data)  # 求直达信号和发射信号的延迟

    # 过滤接收信号，只取FMCW带宽内的信号
    lowcut = Fc - 10
    highcut = Fc + B + 10
    interested_signal_filtered = butter_bandpass_filter(interested_signal, lowcut, highcut, Fs, order=5)
    ref_data_filtered = butter_bandpass_filter(ref_data, lowcut, highcut, Fs, order=5)
    lag2 = delay_cal(ref_data_filtered, ref_data)
    lag = int((lag + lag2) % (Fs * Tw))  # 确定延迟

    # 计算chirp数量
    sig_cycles = int((len(interested_signal_filtered) - (lag)) / len_chirp)
    return sig_cycles


def get_lag(original_data, trans_sw):
    interested_signal = original_data
    
    if interested_signal.dtype == 'int16':
        interested_signal = interested_signal / 32768
    ref_data = trans_sw  # 发射信号
    lag = delay_cal(interested_signal[48000:48000 + len_chirp * 6], ref_data)  # 求直达信号和发射信号的延迟

    # 过滤接收信号，只取FMCW带宽内的信号
    lowcut = Fc - 10
    highcut = Fc + B + 10
    ref_data_filtered = butter_bandpass_filter(ref_data, lowcut, highcut, Fs, order=5)
    lag2 = delay_cal(ref_data_filtered, ref_data)
    lag = int((lag + lag2) % (Fs * Tw))  # 确定延迟
    return lag


def get_matrix(original_data, lag, fixed_cycles):
    interested_signal = original_data
    
    if interested_signal.dtype == 'int16':
        interested_signal = interested_signal / 32768

    lowcut = Fc - 100
    highcut = Fc + B + 100
    # 计算chirp数量
    interested_signal_filtered = butter_bandpass_filter(interested_signal, lowcut, highcut, Fs, order=5)
    sig_cycles = int((len(interested_signal_filtered) - (lag)) / len_chirp)
    # print(sig_cycles)
    fixed_cycles = sig_cycles if fixed_cycles == None else fixed_cycles
    matrix_data = np.zeros((fixed_cycles, len_cycle))
    for i in range(0, min(fixed_cycles, sig_cycles)):  # 取每个chirp的接收信号
        matrix_data[i] = interested_signal_filtered[i * len_cycle + lag: i * len_cycle + lag + len_chirp]

    return matrix_data


def mixed_sw(data, trans_sw_cos, trans_sw_sin, dist_min, dist_max, B, C, Tw):
    # print(data.shape, trans_sw_sin.shape)
    mix_sw_cos = data * trans_sw_cos
    mix_sw_sin = data * trans_sw_sin
    lowcut_deltaF = 2 * dist_min * B / C / Tw
    highcut_deltaF = 2 * dist_max * B / C / Tw

    mix_sw_cos_bpf = butter_bandpass_filter(mix_sw_cos, lowcut_deltaF, highcut_deltaF, Fs, order=3)
    mix_sw_sin_bpf = butter_bandpass_filter(mix_sw_sin, lowcut_deltaF, highcut_deltaF, Fs, order=3)

    array_mix_sw = mix_sw_cos_bpf + 1j * mix_sw_sin_bpf
    return mix_sw_cos_bpf, mix_sw_sin_bpf, array_mix_sw


def padding(raw_data, dlen):
    padding_data = np.zeros((4, 23, dlen), dtype=np.float32)
    if (raw_data.shape[1] <= dlen):
        padding_data[:, :raw_data.shape[-1], :] = raw_data
    else:
        padding_data = raw_data[:, :dlen, :]
    return padding_data


def get_dist_idxs():
    freq_search = np.linspace(0, Fs // 2, Nfft // 2)
    if bi_flag == 0:
        dist_search = freq_search * C * Tw / (2 * B)
    else:
        dist_search = freq_search * C * Tw / (2 * B * 2)
    dist_idx = (dist_search >= dist_min) & (dist_search <= dist_max)
    return dist_idx


# data: (fixed_cycles, len_cycle)
def get_corr(data, ref_data):
    corrs = []
    for mtx in data:
        correlation = signal.correlate(mtx, ref_data, mode="full")
        l = len(correlation) // 2
        correlation = correlation[l:l + 240]
        corrs.append(correlation)

    corrs = np.array(corrs)
    corrs = corrs[:, :]

    corrs_diff = np.diff(corrs, axis=0)
    # plt.pcolormesh(np.abs(np.transpose(corrs_diff)), vmin = 0, vmax = np.max(np.abs(corrs_diff))/8)
    # plt.show()
    return corrs[:], corrs_diff[:]


def preprocess(pt: str):
    original_data_mc = np.memmap(pt, dtype=np.float32, mode='r')
    # cut first and last
    # original_data_mc = original_data_mc[int(96000 * 2):1]
    print(original_data_mc.shape)
    if bi_flag == 0:  # bi flag
        trans_sw_sin, trans_sw_cos, _ = generate_chirp(Fs, Tw, Fc, B)
    else:
        trans_sw_sin, trans_sw_cos, _ = generate_chirp_bilateral1(Fs, Tw, Fc, B)

    res = []
    # 2 channels
    for i in range(2):
        data = original_data_mc[i::2]
        data = get_matrix(data, get_lag(data, trans_sw_cos), fixed_cycles=425)
        _, _, array_mix_sw = mixed_sw(data, trans_sw_cos, trans_sw_sin, dist_min, dist_max, B, C, Tw)
        res.append(array_mix_sw)
        if (array_mix_sw.shape != res[-1].shape):
            print(pt, "delete it")
    res = np.array(res, dtype=np.complex64)
    return res


def filter(data):
    data = data.transpose(1, 0)
    # print(data.shape)
    for i in range(data.shape[0]):
        data[i] = gaussian_filter1d(data[i], sigma=3)
    return data.transpose(1, 0)


def normalize(data):
    data = data / np.linalg.norm(data)
    data = data / np.median(np.abs(data))
    return data
def load_csv(csv_path):
    """读取 CSV，返回 time_sec 和 value 的 numpy 数组"""
    times = []
    values = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)  # 跳过表头

        for row in reader:
            if len(row) < 2:
                continue
            t_str, v_str = row[0].strip(), row[1].strip()
            if t_str == "":
                continue
            try:
                t = float(t_str)
            except ValueError:
                continue

            if v_str == "":
                # 没有 value 的行，跳过
                continue

            try:
                v = float(v_str)
            except ValueError:
                # 非数字，跳过
                continue

            times.append(t)
            values.append(v)

    times = np.array(times, dtype=float)
    values = np.array(values, dtype=float)
    return times, values


def extract_timestamp_from_filename(filename):
    """
    从文件名中解析时间戳，支持毫秒。
    支持格式：
      1. 20251212_165743_211.pcm (YYYYMMDD_HHMMSS_mmm) -> 精确到毫秒
      2. 20251117_161417.pcm     (YYYYMMDD_HHMMSS)     -> 毫秒默认为0
    """
    base = os.path.basename(filename)
    name, _ = os.path.splitext(base)  # 去掉后缀，例如 "20251212_165743_211"

    try:
        parts = name.split("_")
        
        # --- 情况 1：带毫秒 (3部分: 日期_时间_毫秒) ---
        if len(parts) >= 3:
            date_str = parts[0]  # 20251212
            time_str = parts[1]  # 165743
            ms_str   = parts[2]  # 211
            
            # 1. 解析基础时间
            dt = datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")
            
            # 2. 加上毫秒 (datetime 使用微秒，所以毫秒 * 1000)
            # 注意：如果 ms_str 是 '050'，int转为 50，再乘 1000 = 50000微秒，逻辑正确
            dt = dt.replace(microsecond=int(ms_str) * 1000)
            
        # --- 情况 2：不带毫秒 (2部分: 日期_时间) ---
        elif len(parts) == 2:
            date_str = parts[0]
            time_str = parts[1]
            dt = datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")
            
        else:
            print(f"[跳过] 文件名格式不符合预期: {filename}")
            return None

        # 返回 Unix 时间戳 (float类型，包含小数部分)
        return dt.timestamp()

    except Exception as e:
        print(f"[解析失败] 文件名: {filename}, error={e}")
        return None



def find_segment(times, values, target_ts, start_offset=2.0, end_offset=10.0):
    """找到距离 target_ts 最近的 time_sec，并截取后续 duration 秒的片段"""
    # 找最近时间点
    idx = int(np.argmin(np.abs(times - target_ts)))
    nearest_time = times[idx]
    start_time = nearest_time + start_offset
    end_time = nearest_time + end_offset


    mask = (times >= start_time) & (times <= end_time)
    seg_times = times[mask]
    seg_values = values[mask]

    if seg_times.size == 0:
        return None, None

    # 为了画图好看，把时间改成相对时间（从 0 开始）
    seg_times = seg_times - seg_times[0]
    return seg_times, seg_values




def estimate_main_frequency(signal_data, fs, min_freq=0.5, max_freq=3.0):
    """
    估算信号的主频率 (心率范围 0.5-3.0 Hz)。
    """
    n = len(signal_data)
    # 去直流
    sig_detrend = signal_data - np.mean(signal_data)
    
    # FFT
    fft_vals = np.fft.rfft(sig_detrend)
    fft_freqs = np.fft.rfftfreq(n, d=1.0/fs)
    
    # 限制频率范围
    mask = (fft_freqs >= min_freq) & (fft_freqs <= max_freq)
    
    if np.sum(mask) > 0:
        # 在范围内找最大幅度的频率
        peak_idx = np.argmax(np.abs(fft_vals[mask]))
        main_freq = fft_freqs[mask][peak_idx]
        return main_freq
    else:
        return 0.0
def bandpass_zero_phase(data, lowcut, highcut, fs, order=4):
    """
    data: ndarray，任意形状，默认沿最后一维做滤波（time 轴）
    lowcut, highcut: 截止频率 (Hz)
    fs: 采样频率 (Hz)
    order: 巴特沃斯滤波器阶数
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    # 零相位滤波，沿最后一维（time 维）做
    filtered = filtfilt(b, a, data, axis=-1)
    return filtered



# --- 1. 辅助函数：I/Q 圆心拟合 (Kåsa 算法) ---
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

# --- 2. 辅助函数：获取复数相关结果 ---
def get_corr_complex(matrix_data, trans_sw_complex):
    """
    计算复数相关，保留 I/Q 信息
    matrix_data: (num_chirps, len_cycle)
    trans_sw_complex: 复数参考信号 (cos + j*sin)
    """
    corrs_complex = []
    # 对每个 chirp 进行匹配滤波
    for i in range(matrix_data.shape[0]):
        # 使用 mode='valid' 或 'same' 取决于你的对齐策略，这里假设 full 并截取
        # 注意：这里假设 matrix_data 是实数，与复数参考信号相关得到复数结果
        res = signal.correlate(matrix_data[i], trans_sw_complex, mode='same')
        corrs_complex.append(res)
    return np.array(corrs_complex) # Shape: (num_chirps, range_bins)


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

import numpy as np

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



def detect_pulse_peaks(fused_wave, fs_time, threshold= threshold):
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
    
    if np.sum(mask) > 0:
        # 在该范围内找能量最大的频率
        target_idx = np.argmax(fft_vals[mask])
        estimated_freq = fft_freqs[mask][target_idx]

    # --- 步骤 B: 多尺度峰值检测 (Candidate Detection) ---
    # 注意：需要确保 multiscale_peak_detection 函数已在外部定义
    candidate_peaks = multiscale_peak_detection(fused_wave)
    
    # --- 步骤 C: 去歧义筛选 (De-aliasing) ---
    # 注意：需要确保 alisased_peaks 函数已在外部定义
    peaks, invalid_peaks = alisased_peaks(candidate_peaks, fused_wave, estimated_freq, threshold=threshold, fs=fs_time)
    # peaks = candidate_peaks
    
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
        # print(f"  Ch {idx}: Periodicity Score = {score:.4f}")
        
    # 按周期性从高到低排序
    periodicity_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 选出第一名作为"参考锚点" (Reference Anchor)
    # 这是我们认为最像脉搏波的信号
    best_idx = periodicity_scores[0][0]
    best_score = periodicity_scores[0][1]
    reference_wave = displacement_map[best_idx, :]
    
    # print(f"Step 2: Anchor Channel selected: {best_idx} (Self-Similarity Score: {best_score:.4f})")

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
            
    # print(f"Step 3: Channels selected for fusion (Consistency > 0.6): {fusion_indices}")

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

    
    peaks, estimated_freq = detect_pulse_peaks(fused_wave, fs_time, threshold = threshold)

    return fused_wave, peaks, fusion_indices



def calculate_energy_ratio(signal_data, fs, cardiac_band=(0.6, 3.0)):
    """
    计算心率频段能量占比 (Energy Ratio).
    真正的脉搏波，能量高度集中在 0.6-3.0Hz。
    运动伪影通常会有超低频(<0.5Hz)或高频成分。
    """
    n = len(signal_data)
    # 去直流
    sig = signal_data - np.mean(signal_data)
    
    # FFT
    fft_vals = np.abs(np.fft.rfft(sig))
    fft_freqs = np.fft.rfftfreq(n, d=1/fs)
    
    # 定义频带掩码
    # 目标频带 (心率)
    mask_cardiac = (fft_freqs >= cardiac_band[0]) & (fft_freqs <= cardiac_band[1])
    # 总有效频带 (排除直流，取到 10Hz 左右，包含谐波)
    mask_total = (fft_freqs > 0.1) & (fft_freqs < 10.0)
    
    energy_cardiac = np.sum(fft_vals[mask_cardiac]**2)
    energy_total = np.sum(fft_vals[mask_total]**2) + 1e-10
    
    ratio = energy_cardiac / energy_total
    return ratio

def extract_features_from_heatmap_v2(displacement_map, fs_time, threshold=0.25):
    """
    MobileAF 风格改进版：基于频谱能量比和自相关周期性的双重筛选。
    """
    n_channels = displacement_map.shape[0]
    scores = []
    
    # 1. 遍历所有通道计算综合评分
    for idx in range(n_channels):
        row_data = displacement_map[idx, :]
        
        # 排除完全静止的死通道
        if np.std(row_data) < 1e-6:
            scores.append((idx, 0))
            continue
            
        # A. 计算能量比 (MobileAF metric)
        eta_c = calculate_energy_ratio(row_data, fs_time)
        
        # B. 计算自相关周期性 (Your metric)
        periodicity = calculate_periodicity_score(row_data, fs_time)
        
        # C. 综合评分 (相乘，要求两者都好)
        # 可以加权，例如更看重能量比: score = eta_c * 0.7 + periodicity * 0.3
        final_score = eta_c * periodicity
        
        scores.append((idx, final_score))
    
    # 2. 排序选出 Best Anchor
    scores.sort(key=lambda x: x[1], reverse=True)
    
    # # 打印前 5 名看看情况
    # print("Top 5 Candidate Channels (Idx, Score):")
    # for i in range(5):
    #     print(f"  {scores[i]}")
        
    best_idx = scores[0][0]
    best_score = scores[0][1]
    reference_wave = displacement_map[best_idx, :]
    
    # 3. 语义一致性筛选 (保持不变，这步很好用)
    fusion_candidates = []
    fusion_indices = []
    
    # 我们可以只在 Score 较高的前 50 个通道里找队友，避免遍历全图
    top_50_indices = [x[0] for x in scores[:50]]
    
    for idx in top_50_indices:
        target_wave = displacement_map[idx, :]
        corr_coef = np.corrcoef(reference_wave, target_wave)[0, 1]
        
        if corr_coef > 0.6: # 严格正相关
            fusion_candidates.append(target_wave)
            fusion_indices.append(idx)
        elif corr_coef < -0.6: # 反相
            fusion_candidates.append(-target_wave)
            fusion_indices.append(idx)
            
    print(f"Fusion Channels: {len(fusion_indices)}")

    if len(fusion_candidates) == 0:
        # 情况A: 没有任何相关信号，只用参考波形
        fused_wave = reference_wave
        # 确保 fusion_indices 不为空，方便后续处理
        if len(fusion_indices) == 0: 
            fusion_indices = [best_idx]
            
    elif len(fusion_candidates) == 1:
        # 情况B: 只有一个候选信号，直接使用，不需要做 PCA
        fused_wave = fusion_candidates[0]
        
    else:
        # 情况C: 有多个信号，进行 PCA 融合
        waves_matrix = np.array(fusion_candidates)
        # 调用 PCA 函数
        fused_wave = fuse_channels_pca(waves_matrix)

    # --- 步骤 5: 峰值检测 (保持不变) ---
    peaks, estimated_freq = detect_pulse_peaks(fused_wave, fs_time, threshold=threshold)

    return fused_wave, peaks, fusion_indices

def eliminate_static_component_mobileaf(I, Q, fs, window_sec=2.5, step_sec=0.5, eta=5.0):
    """
    基于 MobileAF 论文实现的静态分量消除算法 (Arc Center Estimation)。
    利用心脏收缩/舒张的速度差异来估计动态圆心。
    
    参数:
        I, Q: 复数信号的实部和虚部
        fs: 采样率 (Hz)
        window_sec: 滑动窗口大小 (论文建议 2.5s)
        step_sec: 滑动步长 (论文建议 0.5s)
        eta: 圆半径调节系数 (论文建议 5)
    
    返回:
        I_corrected, Q_corrected: 去除静态分量后的信号
    """
    n_points = len(I)
    points = np.column_stack((I, Q))
    
    # 窗口参数转换为点数
    win_len = int(window_sec * fs)
    step_len = int(step_sec * fs)
    
    # 如果信号太短，无法进行窗口分析，回退到整体 Kasa 拟合或均值
    if n_points < win_len:
        cx = np.mean(I)
        cy = np.mean(Q)
        return I - cx, Q - cy

    center_indices = []
    center_values = []

    # --- 滑动窗口计算 ---
    # 我们计算每个窗口中心时刻对应的圆心
    for start in range(0, n_points - win_len + 1, step_len):
        end = start + win_len
        # 当前窗口的数据片段
        chunk = points[start:end]
        
        # === Step 1: 确定轨迹主方向 (PCA) ===
        # 计算相邻点的位移向量 v_i (Eq. 10)
        vecs = np.diff(chunk, axis=0)
        
        if len(vecs) < 2:
            continue
            
        # PCA 提取第一主成分 (Eq. 11)
        # 计算协方差矩阵并特征分解
        cov = np.cov(vecs.T)
        eigvals, eigvecs = np.linalg.eig(cov)
        # pc1 是最大特征值对应的特征向量
        pc1 = eigvecs[:, np.argmax(eigvals)]
        
        # === Step 2: 确定舒张期运动方向 ===
        # 将速度向量投影到 pc1 上 (Eq. 12)
        # projection scalar = v . pc1
        projections = np.dot(vecs, pc1)
        
        # 将投影后的向量模长分为两组：正向运动(M+) 和 反向运动(M-)
        # 注意：这里的逻辑是，计算投影到 pc1 正方向和负方向的平均速度
        # 实际计算中，projections 的绝对值代表了在该轴上的速度大小
        
        # M+ 集合: 投影 > 0 的向量的模长
        valid_pos = projections > 0
        if np.sum(valid_pos) > 0:
            # 这里取原始向量的模长，或者投影的模长皆可，论文 imply 投影向量的模长
            m_plus_mean = np.mean(np.linalg.norm(vecs[valid_pos], axis=1))
        else:
            m_plus_mean = float('inf') # 避免选中

        # M- 集合: 投影 < 0 的向量的模长
        valid_neg = projections < 0
        if np.sum(valid_neg) > 0:
            m_minus_mean = np.mean(np.linalg.norm(vecs[valid_neg], axis=1))
        else:
            m_minus_mean = float('inf')

        # 判定舒张期方向 (Eq. 17)
        # 速度慢的方向是舒张期 (Diastole)
        if m_plus_mean < m_minus_mean:
            d_vec = pc1
        else:
            d_vec = -pc1
            
        # === Step 3: 圆心估计 ===
        # 旋转 90 度 (顺时针) 指向圆心 (Eq. 18)
        # 矩阵 [0, 1; -1, 0] 作用于 [x, y] -> [y, -x]
        d_arc = np.array([d_vec[1], -d_vec[0]])
        
        # 计算 d_max (两点间最大距离) (Eq. 19)
        # pdist 计算成对距离，比较耗时，但 2.5s 数据量不大 (几百个点)，可以接受
        if len(chunk) > 1:
            try:
                # 简化计算：只计算投影在 PC1 上最远两点的距离 (近似直径)，速度更快
                # 或者严格按照论文使用 pdist
                d_max = np.max(pdist(chunk)) 
            except:
                d_max = 0
        else:
            d_max = 0
            
        # 估计当前窗口的圆心 C (Eq. 20)
        # C = mean(P) + eta * d_max * d_arc
        chunk_mean = np.mean(chunk, axis=0)
        C = chunk_mean + eta * d_max * d_arc
        
        # 记录时间和圆心位置
        center_indices.append(start + win_len // 2)
        center_values.append(C)

    # --- 后处理：插值平滑圆心轨迹 ---
    if len(center_values) == 0:
        # 如果计算失败，回退到 Kasa
        cx, cy, _ = fit_circle_kasa(I, Q)
        return I - cx, Q - cy

    center_values = np.array(center_values)
    center_indices = np.array(center_indices)

    smooth_cx_points = gaussian_filter1d(center_values[:, 0], sigma=10)
    smooth_cy_points = gaussian_filter1d(center_values[:, 1], sigma=10)   
    f_cx = interp1d(center_indices, smooth_cx_points, kind='linear', fill_value="extrapolate")
    f_cy = interp1d(center_indices, smooth_cy_points, kind='linear', fill_value="extrapolate")
    # # 对圆心轨迹进行插值，使其覆盖整个信号长度 (Eq. 21 的平滑体现)
    # # 使用 'nearest' 填充边界，'linear' 插值中间
    # f_cx = interp1d(center_indices, center_values[:, 0], kind='linear', fill_value="extrapolate")
    # f_cy = interp1d(center_indices, center_values[:, 1], kind='linear', fill_value="extrapolate")
    
    cx_smooth = f_cx(np.arange(n_points))
    cy_smooth = f_cy(np.arange(n_points))
    
    # 去除动态圆心
    I_corrected = I - cx_smooth
    Q_corrected = Q - cy_smooth
    
    return I_corrected, Q_corrected

def plot_displacement(target_complex_data, displacement_map, best_indices, lambda_value):
    """
    绘制 target_complex_data 和 displacement_map 图像

    参数：
    - target_complex_data: 复数数据，二维数组。
    - displacement_map: 位移图，二维数组。
    - best_indices: 需要绘制的索引列表。
    - lambda_value: 波长参数（用于单位转换）。
    """
    # 设置绘图数量
    num_plots = len(best_indices)
    
    # 创建多子图
    fig, axes = plt.subplots(num_plots, 2, figsize=(10, 5 * num_plots))  # 2 列，第一列是相位数据，第二列是位移图

    # 确保axes是二维的，便于索引
    if num_plots == 1:
        axes = np.expand_dims(axes, axis=0)

    # 绘制每个best_indices对应的图
    for idx, best_idx in enumerate(best_indices):
        trace_complex = target_complex_data[best_idx, :]
        I = np.real(trace_complex)
        Q = np.imag(trace_complex)
        
        # A. 圆心拟合
        I_corrected, Q_corrected = eliminate_static_component_mobileaf(
            I, Q, fs=100, window_sec=2.5, step_sec=0.5, eta=5.0
        )
        
        # C. 提取相位
        raw_phase = np.angle(I_corrected + 1j * Q_corrected)
        # raw_phase = np.angle(I + 1j * Q)       
        # # D. 相位解缠
        unwrapped_phase = np.unwrap(raw_phase, period = np.pi * 2)
        # detrend_phase = signal.detrend(unwrapped_phase)
        # unwrapped_phase = raw_phase
        # # E. 单位转换
        # # displacement_m = (unwrapped_phase * lambda_value) / (4 * np.pi)
        # # displacement_um = displacement_m * 1e6
        displacement_map.append(unwrapped_phase)

        filtered_disp = bandpass_zero_phase(displacement_map, 0.7, 3, 100, order=4)
            # 去趋势
        filtered_disp = signal.detrend(filtered_disp, axis=1)

        # filtered_disp = filtered_disp
        # 截取稳定段
        # idx_cut = int(cut_time * fs_time)
        # if idx_cut < filtered_disp.shape[1]:
        #     final_disp = filtered_disp[:, idx_cut:]
        # else:
        #     final_disp = filtered_disp

        # 绘制相位数据
        axes[idx, 0].plot(displacement_map[idx], label='Phase', color='green')
        axes[idx, 0].set_title(f'Phase of Trace at Index {best_idx}')
        axes[idx, 0].set_xlabel('Sample Index')
        axes[idx, 0].set_ylabel('Phase (radians)')
        axes[idx, 0].legend()

        # 绘制位移图
        axes[idx, 1].plot(filtered_disp[idx], label='Displacement (µm)', color='green')
        axes[idx, 1].set_title(f'Filtered Displacement Map at Index {best_idx}')
        axes[idx, 1].set_xlabel('Sample Index')
        axes[idx, 1].set_ylabel('Displacement (µm)')
        axes[idx, 1].legend()

    plt.tight_layout()
    plt.show()


def process_channel_data(data_channel, trans_sw_cos, trans_sw_complex, lowcut, highcut, cut_time, end, cut_start):
    """
    处理单个声道的音频数据，返回位移热力图、最佳波形和峰值
    直接调用全局函数: get_lag, get_matrix, bandpass_zero_phase
    """
    # 物理常数
    C_SOUND = 1540.0 
    FC_CENTER = 20000.0 
    LAMBDA = C_SOUND / FC_CENTER 

    # 获取 Lag 并分帧
    # 直接调用全局的 get_lag
    current_lag = get_lag(data_channel, trans_sw_cos)
    print(f"Lag: {current_lag}")
    
    # 直接调用全局的 get_matrix
    data_matrix = get_matrix(data_channel, current_lag, fixed_cycles=None)
    
    # 获取复数 I/Q 数据 (get_corr_complex 也是全局函数)
    raw_complex_map = get_corr_complex(data_matrix, trans_sw_complex)
    complex_map_T = raw_complex_map.T 
    
    # 截取范围
    # range_start, range_end = 0, 240
    # target_complex_data = complex_map_T[range_start:range_end, :] 
    target_complex_data = complex_map_T
    displacement_map = []

    # 逐通道 I/Q 矫正与相位提取
    for i in range(target_complex_data.shape[0]):
        trace_complex = target_complex_data[i, :]
        I = np.real(trace_complex)
        Q = np.imag(trace_complex)
        
        # # A. 圆心拟合
        # I_corrected, Q_corrected = eliminate_static_component_mobileaf(
        #     I, Q, fs=100, window_sec=2.5, step_sec=0.5, eta=5.0
        # )
        
        # # C. 提取相位
        # raw_phase = np.angle(I_corrected + 1j * Q_corrected)
        raw_phase = np.angle(I + 1j * Q)       
        # # D. 相位解缠
        unwrapped_phase = np.unwrap(raw_phase, period = np.pi * 2)
        # detrend_phase = signal.detrend(unwrapped_phase)
        # unwrapped_phase = raw_phase
        # # E. 单位转换
        displacement_m = (unwrapped_phase * LAMBDA) / (4 * np.pi)
        displacement_um = displacement_m * 1e6
        displacement_map.append(displacement_um)
    #     # E. 单位转换
    #     displacement_m = (unwrapped_phase * LAMBDA) / (4 * np.pi)
    #     displacement_um = displacement_m * 1e6
    #     displacement_map.append(displacement_um)



    displacement_map = np.array(displacement_map)
    # displacement_map = np.angle(target_complex_data)
    # 后处理
    time_len = end - cut_start
    fs_time = displacement_map.shape[1] / time_len
    
    # 带通滤波
    # 直接调用全局的 bandpass_zero_phase
    filtered_disp = bandpass_zero_phase(displacement_map, lowcut, highcut, 100, order=4)
    
    # 去趋势
    filtered_disp = signal.detrend(filtered_disp, axis=1)

    # filtered_disp = filtered_disp
    # 截取稳定段
    idx_cut = int(cut_time * fs_time)
    if idx_cut < filtered_disp.shape[1]:
        final_disp = filtered_disp[:, idx_cut:]
    else:
        final_disp = filtered_disp

    # # 高斯平滑
    # for j in range(final_disp.shape[0]):
    #     final_disp[j] = gaussian_filter1d(final_disp[j], sigma=1.5)
        
    # 提取特征
    best_wave, peaks, best_indices = extract_features_from_heatmap_v2(final_disp, fs_time)
    # plot_displacement(target_complex_data, [], best_indices, LAMBDA)
    return final_disp, best_wave, peaks, best_indices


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
    # if skew(best_component) < 0:
    #     best_component = -best_component
    return best_component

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
    
    # print(f"  [ROI Search] Best Block: {best_start}-{best_start+window_size-1} (Hits: {max_hits}, Center Dist: {min_dist:.2f})")
    
    return continuous_indices




def HK_draw(csv_path, pcm_dir, out_dir, file_name,start_offset, end_offset):
    times, values = load_csv(csv_path)
    start_offset = start_offset
    end_offset = end_offset
    fname = file_name
    ts = extract_timestamp_from_filename(fname)
    if ts is None:
        print(f"[跳过] 无法从文件名解析时间戳: {fname}")
        return

    seg_t, seg_v = find_segment(times, values, ts, start_offset, end_offset)
    if seg_t is None or seg_v is None or seg_t.size == 0:
        print(f"[跳过] 在 CSV 中找不到 {ts} 附近 {duration_sec}s 的数据: {fname}")
        return
    # print(seg_t.shape, seg_v.shape)
    # 画图并保存
    n_points = len(seg_v)
    fs_time = 200.0  # 假设时间序列采样率为 200 Hz
    # 去直流 (减去均值) 后做 FFT
    # seg_v 对应 fused_wave
    fft_vals = np.abs(np.fft.rfft(seg_v - np.mean(seg_v)))
    
    # 生成频率轴
    # d = 1 / 采样率
    fft_freqs = np.fft.rfftfreq(n_points, d=1/fs_time)
    
    # ---------------------------------------------------------
    # 2. 寻找主频 (估算心率)
    # ---------------------------------------------------------
    # 限制在合理心率范围 (0.6 Hz - 3.0 Hz, 即 36 - 180 BPM)
    mask = (fft_freqs >= 0.6) & (fft_freqs <= 3.0)
    
    estimated_freq = 0
    if np.sum(mask) > 0:
        # 在该范围内找能量最大的频率
        target_idx = np.argmax(fft_vals[mask])
        estimated_freq = fft_freqs[mask][target_idx]
        print(f"estimated_freq: {estimated_freq:.2f} Hz")
    else:
        print("未在 0.6-3.0Hz 范围内找到有效信号")
    print(seg_t.shape, seg_v.shape)
    HK_candidate_peaks, _ = find_peaks(seg_v, distance=None, height=None) 

    peaks, invalid_peaks = alisased_peaks(HK_candidate_peaks, seg_v, estimated_freq, threshold=threshold, fs=200)
    out_name_csv = f"{os.path.splitext(fname)[0]}_{start_offset}_{end_offset}.csv"
    out_path_csv = os.path.join(out_dir, out_name_csv)


    if len(peaks) > 0:
        df_peaks = pd.DataFrame({
            # 'Peak_Index': peaks,           # 原始数据中的索引位置
            # 'Time_s': seg_t[peaks],        # 峰值发生的时间(秒)
            'HK_wave': seg_v      # 峰值的幅度
        })
        
        # 3. 保存为 CSV (index=False 表示不保存 DataFrame 自动生成的行号)
        df_peaks.to_csv(out_path_csv, index=False)
        print(f"峰值数据已保存到 CSV: {out_path_csv}")
    else:
        print(f"未检测到峰值，跳过保存 CSV: {out_name_csv}")

    # plt.figure(figsize=(12, 4))
    # plt.plot(seg_t, seg_v)
    # plt.plot(seg_t[peaks], seg_v[peaks], "x", color='red', markersize=8, label='Peaks')
    # # plt.xlabel("Time (s)")
    # # plt.ylabel("Value")
    # plt.title(f"freq={estimated_freq}")

    # out_name = f"{os.path.splitext(fname)[0]}_{start_offset}_{end_offset}.png"
    # out_path = os.path.join(out_dir, out_name)
    # plt.tight_layout()
    # plt.savefig(out_path, dpi=150)
    # plt.close()

    # print(f"[保存] {out_path}  ({len(seg_t)} points)")

    # print("全部处理完成。")

# --- 3. 主处理函数 ---
def process_wav_file(input_file, output_folder, start, end):
    file_name = os.path.splitext(os.path.basename(input_file))[0]
    cut_time = 1
    lowcut = 0.7 # Hz (心率下限)
    highcut = 3.5 # Hz (心率上限)
    cut_start = start - cut_time
    
    # 物理常数定义 (用于单位转换)
    C_SOUND = 1540.0 # 声速 (m/s)，如果是接触式测量软组织可设为 1540
    FC_CENTER = 20000.0 # 中心频率 (Hz)，根据你的实际 Fc 和 B 调整 (e.g., 18k+2k = 20k)
    LAMBDA = C_SOUND / FC_CENTER # 波长 (m)
    
    # 提取文件编号
    pattern = re.compile(r'\d+')
    res = re.findall(pattern, file_name)
    if not res:
        print(f"File name {file_name} does not contain numbers.")
        return
    
    # 读取音频数据
    original_data_mc = np.memmap(input_file, dtype=np.int16, mode='r')
    # 归一化到 [-1, 1]
    original_data_mc_float = original_data_mc.astype(np.float32) / 32768.0 
    
    # 切片
    start_idx = int(96000 * cut_start)
    end_idx = int(96000 * end)
    if start_idx < 0: start_idx = 0
    processing_data = original_data_mc_float[start_idx:end_idx]

    # 生成参考信号 (需要生成复数参考信号用于 I/Q 解调)
    # 注意：你需要确保 generate_chirp 函数存在，且参数 Fs, Tw, Fc, B 是全局定义好的
    if 'bi_flag' in globals() and bi_flag == 1:
        trans_sw_sin, trans_sw_cos, _ = generate_chirp_bilateral1(Fs, Tw, Fc, B)
    else:
        trans_sw_sin, trans_sw_cos, _ = generate_chirp(Fs, Tw, Fc, B)
    
    # 构造复数参考信号 (Analytic Signal of Reference)
    trans_sw_complex = trans_sw_cos + 1j * trans_sw_sin

    # 提取单通道数据 (假设是左声道)
    channels_idx = [0, 1] # 对应切片 0::2 和 1::2
    results = []
    
    for ch_idx in channels_idx:
        print(f"--- Processing Channel {ch_idx} ---")
        data_channel = processing_data[ch_idx::2]
        
        # 调用核心处理函数
        # 注意：这里不再传递函数名了，参数减少了
        final_disp, best_wave, peaks, best_indices = process_channel_data(
            data_channel, trans_sw_cos, trans_sw_complex, 
            lowcut, highcut, cut_time, end, cut_start
        )
        results.append({
            'disp_map': final_disp,
            'wave': best_wave,
            'peaks': peaks,
            'best_idx': best_indices
        })
    
    # 假设两个通道的时间轴是一样的，取第一个通道的数据来计算轴
    pic1 = results[0]['disp_map']

    # print (continuous_indices0)
    # print (continuous_indices1)
    # === 修正这里：在主函数中重新计算 time_len ===
    time_len = end - cut_start 
    plot_time_len = time_len - cut_time
    # ==========================================
    
    num_cols = pic1.shape[1]
    time_axis = np.linspace(0, plot_time_len, num_cols)
    # print(pic1.shape[0])
    continuous_indices0 = find_best_continuous_block(results[0]['best_idx'], total_channels=pic1.shape[0], window_size=window_size)
    continuous_indices1 = find_best_continuous_block(results[1]['best_idx'], total_channels=pic1.shape[0], window_size=window_size)
    # print(continuous_indices0)
    # print(continuous_indices1)  
    # 2. 数据准备：截取并拼接
    # 截取 Channel 0 的数据
    cropped_map0 = results[0]['disp_map'][continuous_indices0, :]
    # 截取 Channel 1 的数据
    cropped_map1 = results[1]['disp_map'][continuous_indices1, :]
    combined_map = np.vstack((cropped_map0, cropped_map1))
    # plt.figure(figsize=(12, 6), dpi=150) # 提高 DPI 让图片更清晰
    # plot_data = combined_map
    # limit_val = np.percentile(np.abs(combined_map), 98) 

    
    # # 绘制热力图
    # # vmin 和 vmax 设为对称值，确保 0 在中间
    # # plt.pcolormesh(time_axis, np.arange(combined_map.shape[0]), plot_data, 
    # #                vmin=-limit_val, vmax=limit_val, 
    # #                cmap='RdBu_r', # 推荐红蓝配色：红色为正，蓝色为负 (或反之)
    # #                shading='auto')
    # plt.imshow(combined_map, 
    #            vmin=-limit_val, vmax=limit_val,
    #            cmap='seismic', 
    #            interpolation='bilinear', 
    #            aspect='auto',
    #            origin='lower', # 确保 0 在下方
    #            extent=[time_axis[0], time_axis[-1], 0, combined_map.shape[0]])
    # # plt.pcolormesh(np.abs(combined_map), vmin=None, vmax=np.max(np.abs(combined_map)) / 1.5)
    
    # # 4. 画中间的白色分割线
    # boundary_y = cropped_map0.shape[0]
    # plt.axhline(y=boundary_y, color='black', linewidth=1.5, linestyle='-')

    # # 5. 去除 Y 轴刻度和标题
    # plt.yticks([])  # 去除 Y 轴刻度
    # # plt.title("") # 不设置标题
    # plt.xlabel('Time (s)') # 保留 X 轴时间标签
    # plt.tight_layout()
    
    # # 保存图片
    # output_heat = os.path.join(output_folder, f'Dual_Stacked_ROI_{file_name}_{start}_{end}.png')
    
    # # 确保文件夹存在
    # os.makedirs(output_folder, exist_ok=True)
    
    # plt.savefig(output_heat)
    # plt.close()
 
  
    wave_ch0 = results[0]['wave'] 
    wave_ch1 = results[1]['wave']
    
    # 假设采样率约为 100Hz (需根据实际 fs_time 调整)
    fs_est = results[0]['disp_map'].shape[1] / (end - start)
    # freq_ch0 = estimate_main_frequency(wave_ch0, 100)
    # freq_ch1 = estimate_main_frequency(wave_ch1, 100)
    # # cleaned_ch1 = weighted_average_fusion(wave_ch1, wave_ch0, fs=fs_est)
    cleaned_ch1 =ica_fusion(wave_ch1, wave_ch0)
    # print(f"freq_ch0: {freq_ch0}, freq_ch1: {freq_ch1}")
    # # 对去噪后的信号重新进行简单的平滑 (可选)
    # cleaned_ch1 = gaussian_filter1d(cleaned_ch1, sigma=1.0)
    

    # peaks_clean, _ = find_peaks(cleaned_ch1, distance=min_dist, prominence=height_th)
    peaks_clean, _ = detect_pulse_peaks(cleaned_ch1, fs_est, threshold = threshold)
    out_name_csv = f"{file_name}_{start}_{end}.csv"
    out_path_csv = os.path.join(output_folder, out_name_csv)
    os.makedirs(output_folder, exist_ok=True)
    # # 2. 组织数据
    # # peaks 是索引，seg_t[peaks] 是对应时间，seg_v[peaks] 是对应数值
    # if len(peaks) > 0:
    #     df_peaks = pd.DataFrame({
    #         'Peak_Index': peaks_clean *2,           # 原始数据中的索引位置
    #         'Time_s': time_axis[peaks_clean],        # 峰值发生的时间(秒)
    #         # 'Amplitude': seg_v[peaks_clean]      # 峰值的幅度
    #     })
        
    #     # 3. 保存为 CSV (index=False 表示不保存 DataFrame 自动生成的行号)
    #     df_peaks.to_csv(out_path_csv, index=False)
    #     print(f"峰值数据已保存到 CSV: {out_path_csv}")
    # else:
    #     print(f"未检测到峰值，跳过保存 CSV: {out_name_csv}")


    if len(peaks) > 0:
        df_peaks = pd.DataFrame({
            'Cleaned_Ch1': cleaned_ch1, # 保存 cleaned_ch1 波形的对应值
            'wave_ch1': wave_ch1
        })
        
        # 3. 保存为 CSV (index=False 表示不保存 DataFrame 自动生成的行号)
        df_peaks.to_csv(out_path_csv, index=False)
        print(f"峰值数据和清理后的波形已保存到 CSV: {out_path_csv}")
    else:
        print(f"未检测到峰值，跳过保存 CSV: {out_path_csv}")


    # ==========================

    # # 2. 绘制双通道脉搏波对比图 (修改为 3 张子图：Ch0, Ch1, Cleaned Ch1)
    # fig_wave, axes_wave = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    
    # # --- 画 Ch0 (参考) ---
    # axes_wave[0].plot(time_axis, wave_ch0, label='Ch 0 (Reference)', color='blue', linewidth=1.5, alpha=0.6)
    # axes_wave[0].set_ylabel('Disp. (μm)')
    # axes_wave[0].set_title(f'ch0')
    # axes_wave[0].legend(loc='upper right')
    # axes_wave[0].grid(True, linestyle='--')

    # # --- 画 Ch1 (原始) ---
    # axes_wave[1].plot(time_axis, wave_ch1, label='Ch 1 (Original)', color='green', linewidth=1.5, alpha=0.6)
    # # 标记原始峰值
    # old_peaks = results[1]['peaks']
    # if len(old_peaks) > 0:
    #     axes_wave[1].plot(time_axis[old_peaks], wave_ch1[old_peaks], "x", color='red', label='Old Peaks')
    # axes_wave[1].set_ylabel('Disp. (μm)')
    # axes_wave[1].set_title(f'ch1')
    # axes_wave[1].legend(loc='upper right')
    # axes_wave[1].grid(True, linestyle='--')

    # # --- 画 Cleaned Ch1 (去噪后) ---
    # axes_wave[2].plot(time_axis, cleaned_ch1, label='Ch 1 (Denoised)', color='purple', linewidth=2.0)
    
    # if len(peaks_clean) > 0:
    #     axes_wave[2].plot(time_axis[peaks_clean], cleaned_ch1[peaks_clean], "x", color='red', markersize=8, label='Peaks')

    # axes_wave[2].set_ylabel('Disp. (μm)')
    # axes_wave[2].set_xlabel('Time (s)')
 
    # axes_wave[2].legend(loc='upper right')
    # axes_wave[2].grid(True, linestyle='--', alpha=0.7)

    # output_wave = os.path.join(output_folder, f'Denoised_Comparison_{file_name}_{start}_{end}.png')
    # fig_wave.savefig(output_wave)
    # plt.close(fig_wave)
    # # plt.show()
    # print(f"Saved denoised comparison to {output_wave}")


def process_all_folders(hk_root, pcm_root, picture_root, duration_sec=8):
    print("="*60)
    print(f"批量处理开始")
    print(f"PCM 源目录: {pcm_root}")
    print(f"HK  源目录: {hk_root}")
    print(f"输出 目录: {picture_root}")
    print("="*60)

    # 遍历 PCM 根目录下所有的子文件夹
    for root, dirs, files in os.walk(pcm_root):
        
        # --- 1. 先找当前目录下的 PCM 文件 ---
        pcm_files = [f for f in files if f.lower().endswith('.pcm')]
        
        # 如果当前文件夹没有 PCM 文件，直接跳过，不创建任何文件夹
        if not pcm_files:
            continue

        # --- 2. 只有确定有 PCM 文件后，才开始设置路径 ---
        
        # 获取相对路径 (例如: "刘聪\w")
        rel_path = os.path.relpath(root, pcm_root)
        # if rel_path == "刘聪1":
        #     continue
        # # if rel_path == 'fakeskin' or :
        #     continue
        # if rel_path == '.': rel_path = ''

        # 设置对应的 HK 路径
        current_hk_dir = os.path.join(hk_root, rel_path)

        # 设置输出路径
        out_us_dir = os.path.join(picture_root, rel_path, "US_picture")
        out_hk_dir = os.path.join(picture_root, rel_path, "HK_draw")

        # --- 3. 现在才真正创建输出文件夹 ---
        os.makedirs(out_us_dir, exist_ok=True)

        # 这里按照你的要求，有PCM文件就创建对应的输出结构
        os.makedirs(out_hk_dir, exist_ok=True)

        # --- 4. 寻找 CSV (逻辑保持不变) ---
        found_csv_path = None
        if os.path.exists(current_hk_dir):
            hk_files = os.listdir(current_hk_dir)
            for hk_f in hk_files:
                if hk_f.lower().endswith('.csv'):
                    found_csv_path = os.path.join(current_hk_dir, hk_f)
                    break 

        print(f"\n📂 处理文件夹: {rel_path if rel_path else '根目录'}")
        print(f"   - 包含 PCM 文件数: {len(pcm_files)}")
        if found_csv_path:
            print(f"   - 匹配到公共 CSV: {os.path.basename(found_csv_path)}")
        else:
            print(f"   - [注意] 无 CSV，跳过 HK_draw")

        # --- 5. 循环处理文件 ---
        for ii, pcm_file in enumerate(pcm_files):
            print(pcm_file, end = "*"*100 + "\n")
            pcm_path = os.path.join(root, pcm_file)
            
            # try:
            # 读取 PCM 数据
            pcm_data = np.memmap(pcm_path, dtype=np.int16, mode='r')
            length = len(pcm_data)
            time_total = length / 96000
            num_segments = int(time_total // duration_sec)

            for i in range(num_segments - 1):
                start = i * duration_sec + 2.5
                end = (i + 1) * duration_sec + 2.5

                # 输出到 US_picture
                process_wav_file(pcm_path, out_us_dir, start, end)

                # 如果有 CSV，输出到 HK_draw
                if found_csv_path:
                    HK_draw(found_csv_path, root, out_hk_dir, pcm_file, start_offset=start, end_offset=end)
            
            # except Exception as e:
            #     print(f"  ❌ 错误: {pcm_file} - {e}")

if __name__ == '__main__':
    PCM_DIR = r"D:\work\lc\yu\dataset\pcm"
    HK_DIR  = r"D:\work\lc\yu\dataset\HK"
    OUT_DIR = r"D:\work\lc\yu\dataset\wave_qujingtai"
    
    DURATION = 8

    process_all_folders(HK_DIR, PCM_DIR, OUT_DIR, duration_sec=DURATION)