"""
文件处理工具函数
"""

import os
import csv
import numpy as np
from datetime import datetime


def load_csv(csv_path):
    """
    读取 CSV，返回 time_sec 和 value 的 numpy 数组
    """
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
    """
    找到距离 target_ts 最近的 time_sec，并截取后续 duration 秒的片段
    """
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

