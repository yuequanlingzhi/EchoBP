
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
# from scipy.stats import skew
from scipy.signal import find_peaks, detrend
import json
import math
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
window_size = 10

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


def find_segment(times, values, sbp, dbp, target_ts, start_offset=2.0, end_offset=10.0):
    """
    找到距离 target_ts 最近的时间点作为锚点，提取锚点处的血压作为真值，
    并截取锚点后 [start_offset, end_offset] 时间段的波形数据。
    """
    times = np.array(times, dtype=float)
    values = np.array(values, dtype=float)
    sbp = np.array(sbp, dtype=float)
    dbp = np.array(dbp, dtype=float)
    # 0. 安全检查：防止传入空数组
    if len(times) == 0:
        return None, None, None, None

    # 1. 找最近时间点 (Anchor Point) 的索引
    # idx 是文件名时间戳在 CSV 中对应的行号
    idx = int(np.argmin(np.abs(times - target_ts)))
    
    # 2. 获取该时刻的血压真值 (Ground Truth)
    # 假设 sbp 和 dbp 数组长度与 times 一致
    GT_sbp = sbp[idx]
    GT_dbp = dbp[idx]

    # 3. 计算截取的时间窗口
    nearest_time = times[idx]
    start_time = nearest_time + start_offset
    end_time = nearest_time + end_offset

    # 4. 截取波形片段
    mask = (times >= start_time) & (times <= end_time)
    seg_times = times[mask]
    seg_values = values[mask]

    # 5. 检查截取结果是否为空
    if seg_times.size == 0:
        # 注意：必须返回 4 个 None，与成功时的返回值数量保持一致
        return None, None, None, None

    # 6. 为了画图好看，把时间改成相对时间（从 0 开始）
    seg_times = seg_times - seg_times[0]

    return seg_times, seg_values, GT_sbp, GT_dbp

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



def correct_polarity_by_slope(wave):
    """
    基于上升/下降斜率的极性校正。
    原理：脉搏波的上升沿(Systolic upstroke)通常是最陡峭的部分。
    """
    # 计算一阶差分（速度）
    diff = np.diff(wave)
    
    # 找到最大的正向跳变（最大上升速度）
    max_rise = np.max(diff)
    # 找到最大的负向跳变（最大下降速度的绝对值）
    max_fall = np.abs(np.min(diff))
    
    # 如果下降速度显著大于上升速度，说明波形反了（因为倒置后，陡峭的上升沿变成了陡峭的下降沿）
    if max_fall > max_rise * 1.2: 
        return -wave
    else:
        return wave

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
    
    target_complex_data = complex_map_T
    displacement_map = []

    # 逐通道 I/Q 矫正与相位提取
    for i in range(target_complex_data.shape[0]):
        trace_complex = target_complex_data[i, :]
        I = np.real(trace_complex)
        Q = np.imag(trace_complex)
        
     
        raw_phase = np.angle(I + 1j * Q)       
        # # D. 相位解缠
        unwrapped_phase = np.unwrap(raw_phase, period = np.pi * 2)
        displacement_m = (unwrapped_phase * LAMBDA) / (4 * np.pi)
        displacement_um = displacement_m * 1e6
        displacement_map.append(displacement_um)


    displacement_map = np.array(displacement_map)

    time_len = end - cut_start
    fs_time = displacement_map.shape[1] / time_len

    # 直接调用全局的 bandpass_zero_phase
    filtered_disp = bandpass_zero_phase(displacement_map, lowcut, highcut, fs_time, order=4)
    
    # 去趋势
    filtered_disp = signal.detrend(filtered_disp, axis=1)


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
    corrected_final_disp = np.apply_along_axis(correct_polarity_by_slope, axis=1, arr=final_disp)

    return corrected_final_disp





def get_nearest_data_from_json(json_path, target_ts):
    """
    核心功能：读取JSON并找到与 target_ts 时间差最小的记录
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
    except Exception as e:
        print(f"[Error] 无法读取JSON文件: {e}")
        return None, None, None

    if not data_list:
        return None, None, None

    # 使用 min 函数和 lambda 表达式，找到 abs(记录时间 - 目标时间) 最小的那一条
    closest_record = min(data_list, key=lambda x: abs(x['time'] - target_ts))

    # 提取需要的字段
    dbp = closest_record['GT']['dbp']
    sbp = closest_record['GT']['sbp']
    GT = np.array([sbp, dbp], dtype=float)
    info = closest_record['information']

    # 打印一下调试信息，看看匹配的时间差是多少
    time_diff = abs(closest_record['time'] - target_ts)
    # print(f"匹配成功: 目标时间 {target_ts}, 匹配时间 {closest_record['time']}, 误差 {time_diff:.4f}秒")

    return GT, info

def HK_draw(json_path, file_name):
    """
    修改后的函数：
    输入：json文件路径, 当前处理的文件名(用于提取时间戳)
    输出：GT_sbp, GT_dbp, information
    """
    # 1. 从文件名提取时间戳 (保持你原有的工具函数不变)
    ts = extract_timestamp_from_filename(file_name)
    
    if ts is None:
        print(f"[跳过] 无法从文件名解析时间戳: {file_name}")
        # 返回默认值或抛出异常，视你后续代码逻辑而定
        return None, None, None

    # 2. 从JSON文件中找到最近的标签和信息
    GT, information = get_nearest_data_from_json(json_path, ts)

    return GT, information

# --- 3. 主处理函数 ---
def process_wav_file(input_file, start, end):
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
        final_disp= process_channel_data(
            data_channel, trans_sw_cos, trans_sw_complex, 
            lowcut, highcut, cut_time, end, cut_start
        )
        results.append({
            'disp_map': final_disp,
        })
    

    return results[0]['disp_map'],results[1]['disp_map']


def process_all_folders(hk_root, pcm_root, picture_root, duration_sec=8):
    print("="*60)
    print(f"批量处理开始")
    print(f"PCM 源目录: {pcm_root}")
    print(f"HK  源目录: {hk_root}")
    print(f"输出 目录: {picture_root}")
    print("="*60)
    os.makedirs(picture_root, exist_ok=True)
    # 遍历 PCM 根目录下所有的子文件夹
    for root, dirs, files in os.walk(pcm_root):
        
        # --- 1. 先找当前目录下的 PCM 文件 ---
        pcm_files = [f for f in files if f.lower().endswith('.pcm')]
        
        # 如果当前文件夹没有 PCM 文件，直接跳过，不创建任何文件夹
        if not pcm_files:
            continue

        # --- 2. 只有确定有 PCM 文件后，才开始设置路径 ---
        global_data_dict = {}
  
        # 获取相对路径 (例如: "刘聪\w")
        rel_path = os.path.relpath(root, pcm_root)
        # if rel_path != "朱晨旭1" :
        #     continue
        current_hk_dir = os.path.join(hk_root, rel_path)
        # --- 4. 寻找 CSV (逻辑保持不变) ---
        found_csv_path = None
        if os.path.exists(current_hk_dir):
            hk_files = os.listdir(current_hk_dir)
            for hk_f in hk_files:
                if hk_f.lower().endswith('.csv'):
                    found_csv_path = os.path.join(current_hk_dir, hk_f)
                    break 
                elif hk_f.lower().endswith('.json'):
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
            print(f"   - PCM 文件时长: {time_total:.2f} 秒")
            num_segments = int(time_total // duration_sec)
            file_name = os.path.splitext(os.path.basename(pcm_path))[0]
            # print(file_name)
            file_data_dict = {}
            for i in range(num_segments):
                start = i * duration_sec + 2.5
                end = (i + 1) * duration_sec + 2.5

                # 输出到 US_picture
                cropped_map0,cropped_map1 = process_wav_file(pcm_path, start, end)


                # 如果有 CSV，输出到 HK_draw
            
                if  found_csv_path:
                    GT_BP, info = HK_draw(found_csv_path, pcm_file)

                if cropped_map0 is not None and cropped_map1 is not None:
                    # 1. 组合两个矩阵，形成 shape (2, 10, 800)
                    # axis=0 表示在第一个维度堆叠
                    stacked_maps = np.stack([cropped_map0, cropped_map1], axis=0)
                    # GT_bP = np.stack([GT_sbp, GT_dbp], axis=0)
                    # 2. 生成名称字符串
                    # 格式: 文件名_开始时间_结束时间
                    seg_name = f"{file_name}_{start:.1f}_{end:.1f}"
                    global_data_dict[seg_name] = {
                        'data': stacked_maps,       # 保存 stacked_maps 数据
                        'GT': GT_BP,                # 保存 GT_bP 数据
                        'information': info

                    }



        
        if len(global_data_dict) > 0:
            print("正在保存全局字典数据...")
            
            # 设定保存路径
            save_path_data = os.path.join(picture_root, f"{rel_path}_data.npz")
            

            # 使用 **kwargs 语法解包字典保存
            # 这样 .npz 文件内部，每一个 seg_name 就是一个数组的文件名
            np.savez_compressed(save_path_data, **global_data_dict)
          


            print(f"✅ 保存成功: {save_path_data}")
            print(f"   总样本数 (Keys): {len(global_data_dict)}")
        else:
            print("⚠️ 未收集到数据")
                # except Exception as e:
                #     print(f"  ❌ 错误: {pcm_file} - {e}")

if __name__ == '__main__':
    PCM_DIR = r"D:\UltrasonicBP\Dataset\pcm_test"
    HK_DIR  = r"D:\UltrasonicBP\Dataset\HK_test"
    OUT_DIR = r"D:\UltrasonicBP\Dataset\HK_test\data120"
    
    DURATION = 8

    process_all_folders(HK_DIR, PCM_DIR, OUT_DIR, duration_sec=DURATION)