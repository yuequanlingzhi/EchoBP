"""
主处理文件：处理音频信号并提取脉搏波特征
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import re
from scipy import signal

# 从 utils 模块导入所有需要的函数和常量
from utils import (
    # 常量
    C, Fc, Tw, Tf, PRT1, PRT2, B, Fs, Ts, k,
    len_flag, len_cycle, len_chirp, len_blank, Nfft,
    dist_min, dist_max, bi_flag, cyclemnum, time,
    threshold, window_size, padding_length,
    # Chirp 生成
    generate_chirp, generate_chirp1,
    generate_chirp_bilateral, generate_chirp_bilateral1,
    # 信号处理
    get_lag, get_matrix, bandpass_zero_phase, get_corr_complex, fir_bandpass_zero_phase,
    # 文件处理
    load_csv, extract_timestamp_from_filename, find_segment,
    # 特征提取
    fit_circle_kasa, extract_features_from_heatmap, detect_pulse_peaks,
    # 融合
    ica_fusion,
    # ROI
    find_best_continuous_block,
)


def process_channel_data(data_channel, trans_sw_cos, trans_sw_complex, lowcut, highcut, cut_time, end, cut_start):
    """
    处理单个声道的音频数据，返回位移热力图、最佳波形和峰值
    """
    # 物理常数
    C_SOUND = 1540.0  # 声速 (m/s)，软组织声速
    
    # 获取 Lag 并分帧
    current_lag = get_lag(data_channel, trans_sw_cos)
    print(f"Lag: {current_lag}")
    
    # 分帧
    data_matrix = get_matrix(data_channel, current_lag, fixed_cycles=None)
    
    # 获取复数 I/Q 数据
    raw_complex_map = get_corr_complex(data_matrix, trans_sw_complex)
    complex_map_T = raw_complex_map.T 
    
    target_complex_data = complex_map_T
    num_range_bins = target_complex_data.shape[0]
    
    # 计算每个距离bin对应的频率和波长
    # get_corr_complex 使用 mode='same' 的卷积，返回长度与输入相同 (len_chirp)
    # 在FMCW匹配滤波中，每个bin索引对应一个频率
    # 对于 mode='same'，索引范围是 [0, len_chirp-1]
    # 频率bin索引 i 对应的差频：需要考虑FFT的频率分辨率
    # 由于是匹配滤波（相关），频率bin对应关系：
    # - 索引 0 到 len_chirp//2: 对应正频率，f_beat = i * Fs / len_chirp
    # - 索引 len_chirp//2 到 len_chirp-1: 对应负频率（或折叠频率）
    
    # 计算每个bin对应的差频（beat frequency）
    # 对于 mode='same'，中心对齐，索引0对应延迟为0的位置
    # 频率分辨率：df = Fs / len_chirp
    freq_resolution = Fs / len_chirp  # 频率分辨率 (Hz)
    
    # 计算每个bin对应的差频
    # 对于上扫频chirp，差频范围大致在 [0, B] 之间
    # 索引i对应的差频：f_beat = i * freq_resolution（对于前一半）
    # 但需要考虑频率折叠，实际应该使用：f_beat = (i - len_chirp//2) * freq_resolution 的绝对值
    # 简化处理：假设前一半是正频率
    freq_bins = np.arange(num_range_bins) * freq_resolution  # 差频 (Hz)
    
    # 限制差频范围在合理区间 [0, B]
    freq_bins = np.clip(freq_bins, 0, B)
    
    # 对于上扫频chirp，载波频率 = 起始频率 + 差频
    # 在chirp扫频过程中，瞬时频率从Fc到Fc+B变化
    # 每个距离bin对应的载波频率：f_carrier = Fc + f_beat
    carrier_freqs = Fc + freq_bins  # 载波频率 (Hz)
    
    # 计算每个bin对应的波长
    lambdas = C_SOUND / carrier_freqs  # 波长 (m)
    
    displacement_map = []

    # 逐通道 I/Q 矫正与相位提取
    for i in range(num_range_bins):
        trace_complex = target_complex_data[i, :]
        I = np.real(trace_complex)
        Q = np.imag(trace_complex)
        
        # A. 圆心拟合
        cx, cy, R = fit_circle_kasa(I, Q)
        # B. 去直流
        I_corrected = I - cx
        Q_corrected = Q - cy
        
        # C. 提取相位
        if i == 200:
            pass
        raw_phase = np.angle(I_corrected + 1j * Q_corrected)
        
        # D. 相位解缠
        unwrapped_phase = np.unwrap(raw_phase)
        
        # E. 单位转换（使用该通道对应的波长）
        lambda_i = lambdas[i]
        displacement_m = (unwrapped_phase * lambda_i) / (4 * np.pi)
        displacement_um = displacement_m * 1e6
        displacement_map.append(displacement_um)

    displacement_map = np.array(displacement_map)

    # 后处理
    # 使用理论采样率：每个chirp周期为Tw=0.010秒，采样率=1/Tw=100Hz
    # 注意：不应使用 displacement_map.shape[1] / time_len 计算，因为：
    # 1. 实际周期数可能因lag和整数除法截断而略少于理论值
    # 2. 理论值100Hz是chirp的设计参数，更准确
    fs_time = 1.0 / Tw  # 100 Hz
    
    # 带通滤波
    # filtered_disp = bandpass_zero_phase(displacement_map, lowcut, highcut, fs_time, order=7)
    filtered_disp = fir_bandpass_zero_phase(displacement_map, lowcut, highcut, fs_time, order=5)
    
    # 去趋势
    filtered_disp = signal.detrend(filtered_disp, axis=1)

    # 截取稳定段
    idx_cut = int(cut_time * fs_time)
    if idx_cut < filtered_disp.shape[1]:
        final_disp = filtered_disp[:, idx_cut:]
    else:
        final_disp = filtered_disp
        
    # 提取特征
    best_wave, peaks, best_indices = extract_features_from_heatmap(final_disp, fs_time)
    
    return final_disp, best_wave, peaks, best_indices


def HK_draw(csv_path, pcm_dir, out_dir, file_name, start_offset, end_offset):
    """
    绘制 HK 数据图
    """
    times, values = load_csv(csv_path)
    fname = file_name
    ts = extract_timestamp_from_filename(fname)
    if ts is None:
        print(f"[跳过] 无法从文件名解析时间戳: {fname}")
        return

    seg_t, seg_v = find_segment(times, values, ts, start_offset, end_offset)
    if seg_t is None or seg_v is None or seg_t.size == 0:
        print(f"[跳过] 在 CSV 中找不到 {ts} 附近的数据: {fname}")
        return
    
    # 画图并保存
    plt.figure(figsize=(12, 4))
    plt.plot(seg_t, seg_v)

    out_name = f"{os.path.splitext(fname)[0]}_{start_offset}_{end_offset}.png"
    out_path = os.path.join(out_dir, out_name)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def process_wav_file(input_file, output_folder, start, end):
    """
    处理单个 WAV 文件
    """
    file_name = os.path.splitext(os.path.basename(input_file))[0]
    cut_time = 1
    lowcut = 0.7  # Hz (心率下限)
    highcut = 2  # Hz (心率上限)
    cut_start = start - cut_time
    
    # 物理常数定义 (用于单位转换)
    C_SOUND = 1540.0  # 声速 (m/s)，如果是接触式测量软组织可设为 1540
    FC_CENTER = 20000.0  # 中心频率 (Hz)，根据你的实际 Fc 和 B 调整 (e.g., 18k+2k = 20k)
    LAMBDA = C_SOUND / FC_CENTER  # 波长 (m)
    
    # 提取文件编号
    pattern = re.compile(r'\d+')
    res = re.findall(pattern, file_name)
    if not res:
        print(f"File name {file_name} does not contain numbers.")
        return
    # 切片
    start_idx = int(96000 * cut_start)
    end_idx = int(96000 * end)
    if start_idx < 0: start_idx = 0

    # 读取音频数据
    original_data_mc = np.memmap(input_file, dtype=np.int16, mode='r')[start_idx:end_idx]
    # 归一化到 [-1, 1]
    processing_data = original_data_mc.astype(np.float32) / 32768.0 

    # 生成参考信号 (需要生成复数参考信号用于 I/Q 解调)
    if bi_flag == 1:
        trans_sw_sin, trans_sw_cos, _ = generate_chirp_bilateral1(Fs, Tw, Fc, B)
    else:
        trans_sw_sin, trans_sw_cos, _ = generate_chirp(Fs, Tw, Fc, B)
    
    # 构造复数参考信号 (Analytic Signal of Reference)
    trans_sw_complex = trans_sw_cos + 1j*trans_sw_sin

    # 提取单通道数据 (假设是左声道)
    channels_idx = [0, 1]  # 对应切片 0::2 和 1::2
    results = []
    
    for ch_idx in channels_idx:
        print(f"--- Processing Channel {ch_idx} ---")
        data_channel = processing_data[ch_idx::2]
        
        # 调用核心处理函数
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

    # 计算时间轴
    time_len = end - cut_start 
    plot_time_len = time_len - cut_time
    
    num_cols = pic1.shape[1]
    time_axis = np.linspace(0, plot_time_len, num_cols)
    
    continuous_indices0 = find_best_continuous_block(
        results[0]['best_idx'], 
        total_channels=pic1.shape[0], 
        window_size=window_size
    )
    continuous_indices1 = find_best_continuous_block(
        results[1]['best_idx'], 
        total_channels=pic1.shape[0], 
        window_size=window_size
    )
    print(continuous_indices0)
    print(continuous_indices1)  
    
    # 数据准备：截取并拼接
    cropped_map0 = results[0]['disp_map'][continuous_indices0, :]
    cropped_map1 = results[1]['disp_map'][continuous_indices1, :]
    combined_map = np.vstack((cropped_map0, cropped_map1))
    
    plt.figure(figsize=(12, 6), dpi=150)
    
    plot_data = combined_map
    limit_val = np.percentile(np.abs(combined_map), 98) 
    
    # 绘制热力图
    plt.imshow(combined_map, 
               vmin=-limit_val, vmax=limit_val,
               cmap='seismic', 
               interpolation='bilinear', 
               aspect='auto',
               origin='lower',
               extent=[time_axis[0], time_axis[-1], 0, combined_map.shape[0]])
    
    # 画中间的分割线
    boundary_y = cropped_map0.shape[0]
    plt.axhline(y=boundary_y, color='black', linewidth=1.5, linestyle='-')

    # 去除 Y 轴刻度和标题
    plt.yticks([])
    plt.xlabel('Time (s)')
    plt.tight_layout()
    
    # 保存图片
    output_heat = os.path.join(output_folder, f'Dual_Stacked_ROI_{file_name}_{start}_{end}.png')
    
    # 确保文件夹存在
    os.makedirs(output_folder, exist_ok=True)
    
    plt.savefig(output_heat)
    plt.close()

    wave_ch0 = results[0]['wave'] 
    wave_ch1 = results[1]['wave']
    
    # 使用理论采样率：100Hz (每个chirp周期为Tw=0.010秒)
    fs_est = 1.0 / Tw  # 100 Hz
    
    cleaned_ch1 = ica_fusion(wave_ch1, wave_ch0)
    
    peaks_clean, _ = detect_pulse_peaks(cleaned_ch1, fs_est, threshold=threshold)

    # 绘制双通道脉搏波对比图 (修改为 3 张子图：Ch0, Ch1, Cleaned Ch1)
    fig_wave, axes_wave = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    
    # --- 画 Ch0 (参考) ---
    axes_wave[0].plot(time_axis, wave_ch0, label='Ch 0 (Reference)', color='blue', linewidth=1.5, alpha=0.6)
    axes_wave[0].set_ylabel('Disp. (μm)')
    axes_wave[0].set_title(f'Channel 0: Reference Signal')
    axes_wave[0].legend(loc='upper right')
    axes_wave[0].grid(True, linestyle='--')

    # --- 画 Ch1 (原始) ---
    axes_wave[1].plot(time_axis, wave_ch1, label='Ch 1 (Original)', color='green', linewidth=1.5, alpha=0.6)
    # 标记原始峰值
    old_peaks = results[1]['peaks']
    if len(old_peaks) > 0:
        axes_wave[1].plot(time_axis[old_peaks], wave_ch1[old_peaks], "x", color='red', label='Old Peaks')
    axes_wave[1].set_ylabel('Disp. (μm)')
    axes_wave[1].set_title(f'Channel 1: Original Signal')
    axes_wave[1].legend(loc='upper right')
    axes_wave[1].grid(True, linestyle='--')

    # --- 画 Cleaned Ch1 (去噪后) ---
    axes_wave[2].plot(time_axis, cleaned_ch1, label='Ch 1 (Denoised)', color='purple', linewidth=2.0)
    
    if len(peaks_clean) > 0:
        axes_wave[2].plot(time_axis[peaks_clean], cleaned_ch1[peaks_clean], "x", color='red', markersize=8, label='Peaks')
        
        # 计算去噪后的心率
        if len(peaks_clean) > 1:
            peak_times = time_axis[peaks_clean]
            rr_intervals = np.diff(peak_times)
            valid_rr = rr_intervals[(rr_intervals > 0.3) & (rr_intervals < 1.5)]
            if len(valid_rr) > 0:
                avg_hr = 60 / np.mean(valid_rr)
                hr_str = f"HR: {avg_hr:.1f} BPM"
            else:
                hr_str = "HR: Unstable"
        else:
            hr_str = "HR: N/A"
    else:
        hr_str = "No Peaks"

    axes_wave[2].set_ylabel('Disp. (μm)')
    axes_wave[2].set_xlabel('Time (s)')
    axes_wave[2].set_title(f'Channel 1: Adaptive Denoised Signal (LMS) - {hr_str}')
    axes_wave[2].legend(loc='upper right')
    axes_wave[2].grid(True, linestyle='--', alpha=0.7)

    output_wave = os.path.join(output_folder, f'Denoised_Comparison_{file_name}_{start}_{end}.png')
    fig_wave.savefig(output_wave)
    plt.close(fig_wave)


def process_all_folders(hk_root, pcm_root, picture_root, duration_sec=8):
    """
    批量处理所有文件夹
    """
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
        if rel_path == 'fakeskin':
            continue
        if rel_path == '.': rel_path = ''

        # 设置对应的 HK 路径
        current_hk_dir = os.path.join(hk_root, rel_path)

        # 设置输出路径
        out_us_dir = os.path.join(picture_root, rel_path, "US_picture")
        out_hk_dir = os.path.join(picture_root, rel_path, "HK_draw")

        # --- 3. 现在才真正创建输出文件夹 ---
        os.makedirs(out_us_dir, exist_ok=True)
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
            print(pcm_file, end="*"*100 + "\n")
            pcm_path = os.path.join(root, pcm_file)
            
            try:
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
            
            except Exception as e:
                print(f"  ❌ 错误: {pcm_file} - {e}")


if __name__ == '__main__':
    PCM_DIR = r"D:\work\lc\yu\data\pcm"
    HK_DIR  = r"D:\work\lc\yu\data\HK"
    OUT_DIR = r"D:\work\lc\yu\data\picture"
    
    DURATION = 8

    process_all_folders(HK_DIR, PCM_DIR, OUT_DIR, duration_sec=DURATION)
