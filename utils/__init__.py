"""
工具函数模块
"""

from . import constants
from . import chirp_generation
from . import signal_processing
from . import file_utils
from . import feature_extraction
from . import fusion
from . import roi

# 导出常量
from .constants import (
    C, Fc, Tw, Tf, PRT1, PRT2, B, Fs, Ts, k,
    len_flag, len_cycle, len_chirp, len_blank, Nfft,
    dist_min, dist_max, bi_flag, cyclemnum, time,
    threshold, window_size, padding_length,
)

# 导出 Chirp 生成函数
from .chirp_generation import (
    generate_chirp, generate_chirp1,
    generate_chirp_bilateral, generate_chirp_bilateral1, generate_chirp_bilateral11,
)

# 导出信号处理函数
from .signal_processing import (
    correlation_lags, delay_cal, butter_bandpass, butter_bandpass_filter,
    bandpass_zero_phase, fir_bandpass_zero_phase, get_cycles, get_lag, get_matrix, mixed_sw,
    get_corr, get_corr_complex, filter, normalize, padding, get_dist_idxs,
)

# 导出文件处理函数
from .file_utils import (
    load_csv, extract_timestamp_from_filename, find_segment,
)

# 导出特征提取函数
from .feature_extraction import (
    fit_circle_kasa, calculate_periodicity_score, calculate_spectral_entropy,
    fuse_channels_pca, alisased_peaks, multiscale_peak_detection,
    detect_pulse_peaks, extract_features_from_heatmap,
)

# 导出融合函数
from .fusion import (
    weighted_average_fusion, ica_fusion,
)

# 导出 ROI 函数
from .roi import (
    find_best_continuous_block,
)

__all__ = [
    # Constants
    'C', 'Fc', 'Tw', 'Tf', 'PRT1', 'PRT2', 'B', 'Fs', 'Ts', 'k',
    'len_flag', 'len_cycle', 'len_chirp', 'len_blank', 'Nfft',
    'dist_min', 'dist_max', 'bi_flag', 'cyclemnum', 'time',
    'threshold', 'window_size', 'padding_length',
    # Chirp generation
    'generate_chirp', 'generate_chirp1',
    'generate_chirp_bilateral', 'generate_chirp_bilateral1', 'generate_chirp_bilateral11',
    # Signal processing
    'correlation_lags', 'delay_cal', 'butter_bandpass', 'butter_bandpass_filter',
    'bandpass_zero_phase', 'get_cycles', 'get_lag', 'get_matrix', 'mixed_sw',
    'get_corr', 'get_corr_complex', 'filter', 'normalize', 'padding', 'get_dist_idxs',
    # File utils
    'load_csv', 'extract_timestamp_from_filename', 'find_segment',
    # Feature extraction
    'fit_circle_kasa', 'calculate_periodicity_score', 'calculate_spectral_entropy',
    'fuse_channels_pca', 'alisased_peaks', 'multiscale_peak_detection',
    'detect_pulse_peaks', 'extract_features_from_heatmap',
    # Fusion
    'weighted_average_fusion', 'ica_fusion',
    # ROI
    'find_best_continuous_block',
]

