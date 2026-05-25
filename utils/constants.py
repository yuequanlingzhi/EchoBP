"""
全局常量定义
"""

# 物理常数
C = 343.00  # 声速 (m/s)
Fc = 18000  # 起始频率 (Hz)
Tw = 0.010  # Chirp 持续时间 (s)
Tf = 0.0    # 标志长度 (s)
PRT1 = 0.0  # 脉冲重复时间1 (s)
PRT2 = 0.0  # 脉冲重复时间2 (s)
B = 4000    # 带宽 (Hz)
Fs = 48000  # 采样率 (Hz)
Ts = 1 / Fs  # 采样周期 (s)
k = B / Tw  # 调频斜率

# 计算长度参数
len_flag = round(Fs * Tf)
len_cycle = round(Fs * (Tw + PRT1))
len_chirp = round(Fs * Tw)
len_blank = round(6 * PRT2 * Fs)
Nfft = 1 * round(Tw * Fs)  # FFT 点数

# 距离范围
dist_min = 0.01  # 最小距离 (m)
dist_max = 0.5   # 最大距离 (m)

# 处理参数
bi_flag = 0
cyclemnum = 400
time = 16
threshold = 0.35
window_size = 21
padding_length = 421  # run meta.py to get

