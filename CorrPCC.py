import os
import numpy as np
import matplotlib.pyplot as plt
from sympy import false

class CorrPCC:
    DATA = [
    218.0, 220.0, 223.0, 225.0, 232.0, 236.0, 248.0, 277.0, 319.0, 370.0, 434.0, 498.0, 563.0, 623.0, 671.0, 713.0, 745.0, 
    772.0, 796.0, 815.0, 835.0, 850.0, 865.0, 870.0,
    870.0, 872.0, 870.0, 870.0, 865.0, 862.0, 857.0, 851.0, 849.0, 843.0, 841.0, 836.0, 833.0, 827.0, 824.0, 820.0, 
    817.0, 814.0, 811.0, 809.0, 806.0, 805.0, 803.0, 803.0, 801.0, 797.0, 792.0, 785.0, 776.0, 766.0, 754.0, 741.0, 
    725.0, 711.0, 694.0, 681.0, 665.0, 653.0, 640.0, 631.0, 623.0, 617.0, 610.0, 606.0, 602.0, 599.0, 600.0, 600.0, 
    601.0, 600.0, 600.0, 597.0, 597.0, 595.0, 593.0, 589.0, 586.0, 581.0, 577.0, 572.0, 568.0, 563.0, 559.0, 555.0, 
    549.0, 544.0, 539.0, 532.0, 529.0, 520.0, 515.0, 507.0, 499.0, 490.0, 481.0, 474.0, 465.0, 460.0, 452.0, 445.0, 
    439.0, 432.0, 427.0, 423.0, 418.0, 413.0, 409.0, 405.0, 402.0, 398.0, 394.0, 388.0, 383.0, 376.0, 371.0, 363.0, 
    358.0, 350.0, 342.0, 337.0, 329.0, 323.0, 317.0, 310.0, 304.0, 298.0, 292.0, 287.0, 283.0, 279.0, 277.0, 277.0, 
    276.0, 277.0, 277.0, 277.0, 277.0, 278.0, 277.0, 277.0, 276.0, 274.0, 272.0, 271.0, 268.0, 267.0, 266.0, 265.0, 
    265.0, 265.0, 265.0, 264.0, 264.0, 262.0, 260.0, 257.0, 257.0, 255.0, 255.0, 253.0, 251.0, 248.0, 247.0, 244.0, 
    242.0, 241.0, 239.0, 237.0, 236.0, 232.0, 232.0, 230.0, 230.0, 230.0, 228.0, 228.0, 227.0, 226.0, 226.0, 226.0, 
    227.0, 225.0, 226.0, 224.0, 223.0, 222.0, 222.0, 222.0, 221.0, 220.0, 220.0, 218.0, 218.0, 217.0, 217.0, 216.0, 
    ]
    def __init__(self):
        self.data = self.DATA
        self.freq_ref = 1
    
    def _recover_signal_from_template(self, freq_ref, ref, num_points, peaks, freq_target):
        """
        从参考信号恢复目标频率的信号
        
        参数:
        - fps: 参考信号的采样率 (Hz)
        - freq_ref: 参考信号的主频 (Hz)，理论上应该等于 len(ref)/fps
        - ref: 参考信号数组
        - num_points: 恢复信号的总长度
        - peaks: 恢复信号的峰值对应的索引（可以是单个值或列表）
        - freq_target: 恢复信号的主频 (Hz)
        
        返回:
        - recovered_signal: 恢复后的信号，长度为 num_points
        """
        # 1. 频率缩放：通过freq_target和freq_ref将参考信号ref拉长或伸缩到对应的频率
        # 计算缩放比例
        scale_factor = freq_ref / freq_target  # 如果freq_target < freq_ref，信号需要拉长（scale_factor > 1）
        
        # 计算目标长度（缩放后的参考信号长度）
        ref_length = len(ref)
        target_ref_length = int(ref_length * scale_factor)
        
        # 使用插值进行频率缩放
        if scale_factor != 1.0:
            # 创建原始索引
            original_indices = np.arange(ref_length)
            # 创建目标索引
            target_indices = np.linspace(0, ref_length - 1, target_ref_length)
            # 使用线性插值
            ref_scaled = np.interp(target_indices, original_indices, ref)
        else:
            ref_scaled = ref.copy()
        
        # 2. 将ref左右延拓到num_points，并将峰值对齐到peaks指定的位置
        # 找到缩放后信号的峰值位置
        t_peak_scaled = np.argmax(ref_scaled)
        
        target_peak_index = num_points//2
        
        # 计算左侧延拓长度
        left_extend = target_peak_index - t_peak_scaled
        
        # 归一化参考信号（避免负值）
        ref_normalized = ref_scaled - np.min(ref_scaled) + 10
        
        # 计算基线（用于延拓）
        baseline = np.mean(ref_normalized[-20:]) if len(ref_normalized) >= 20 else np.min(ref_normalized)
        
        # 左侧延拓：从ref_normalized[0]向前指数衰减
        if left_extend > 0:
            left_tail = ref_normalized[0] * np.exp(np.linspace(-5, 0, left_extend))
        else:
            # 如果峰值位置已经超过中点，需要截断左侧
            left_tail = np.array([])
            ref_normalized = ref_normalized[-left_extend:] if left_extend < 0 else ref_normalized
            t_peak_scaled = t_peak_scaled + abs(left_extend) if left_extend < 0 else t_peak_scaled
            left_extend = 0
        
        # 右侧延拓：从ref_normalized[-1]向后指数衰减
        right_extend = num_points - len(ref_normalized) - left_extend
        if right_extend > 0:
            decay = np.exp(-np.linspace(0, 5, right_extend))
            right_tail = ref_normalized[-1] * decay
        else:
            # 如果信号太长，需要截断
            ref_normalized = ref_normalized[:len(ref_normalized) + right_extend]
            right_tail = np.array([])
            right_extend = 0
        
        # 拼接得到延拓后的模板
        wide_template = np.concatenate([left_tail, ref_normalized, right_tail])
        
        # 确保长度正确
        if len(wide_template) != num_points:
            if len(wide_template) > num_points:
                wide_template = wide_template[:num_points]
            else:
                # 如果还差一点，用右侧延拓补齐
                additional = num_points - len(wide_template)
                if additional > 0:
                    additional_tail = ref_normalized[-1] * np.exp(-np.linspace(0, 5, additional))
                    wide_template = np.concatenate([wide_template, additional_tail])
        
        # 归一化模板（去除最小值）
        wide_template = wide_template - np.min(wide_template)
        
        target = np.zeros(num_points)
        for peak in peaks:
            target[peak] = 1
        recovered_signal = np.convolve(wide_template, target, mode='same')
        
        return recovered_signal
    
    def _estimate_distance_from_fft(self, signal, fps):
        """使用FFT估计信号的主频，返回用于find_peaks的distance"""
        if len(signal) < 4:
            return max(1, len(signal) // 20)
        
        # 去除直流分量
        signal_ac = signal - np.mean(signal)
        
        # FFT
        fft_vals = np.fft.rfft(signal_ac)
        fft_freqs = np.fft.rfftfreq(len(signal_ac), 1/fps)
        magnitudes = np.abs(fft_vals)
        
        # 排除直流分量（频率为0）
        valid = fft_freqs > 0.5
        if not np.any(valid):
            return max(1, len(signal) // 20)
        # 找到主频（交流分量的最大幅值对应的频率）
        dominant_idx = np.argmax(magnitudes[valid])
        dominant_freq = fft_freqs[valid][dominant_idx]
        
        if dominant_freq <= 0:
            return max(1, len(signal) // 20)
        
        # 计算周期（样本点数）
        # dominant_freq 的单位是Hz，周期（样本点数）= fps / dominant_freq
        period_samples = fps / dominant_freq
        # 使用周期的80%作为distance
        distance = max(int(period_samples * 0.8), 1)
        
        return distance
    
    def _estimate_dominant_freq(self, signal, fps):
        """使用FFT估计信号的主频，返回频率值（Hz）"""
        if len(signal) < 4:
            return None
        
        # 去除直流分量
        signal_ac = signal - np.mean(signal)
        
        # FFT
        fft_vals = np.fft.rfft(signal_ac)
        fft_freqs = np.fft.rfftfreq(len(signal_ac), 1/fps)
        magnitudes = np.abs(fft_vals)
        
        # 排除直流分量（频率为0）
        valid = fft_freqs > 0.5
        if not np.any(valid):
            return None
        
        # 找到主频（交流分量的最大幅值对应的频率）
        dominant_idx = np.argmax(magnitudes[valid])
        dominant_freq = fft_freqs[valid][dominant_idx]
        
        if dominant_freq <= 0:
            return None
        
        return dominant_freq

    def peak_similarity(self, x, y, fps=200, width=None, mode='auto', show=False, **peak_kwargs):
        """
        计算两个信号的峰值相似度
        
        参数:
            x, y: 两个原始信号数组
            width: sinc函数的宽度参数，默认None（auto模式下自动通过平均峰间隔计算，raw模式下使用默认值10）
            mode: 计算模式，可选'auto'或'raw'
                - 'auto': 自动检测峰值，然后计算相似度（默认）
                - 'raw': 直接使用原始信号计算互相关，不进行峰值检测
            show: 是否绘制结果图，默认False
            **peak_kwargs: 传递给find_peaks的额外参数（仅在mode='auto'时有效），如distance, height, prominence等
                        默认distance使用FFT主频计算
        
        返回:
            similarity: 归一化的峰值相似度（0-1之间），已应用归一化系数消除边界效应
            offset: x和y的偏移量（整数），正数表示y相对于x向右偏移，负数表示向左偏移
        """
        from scipy.signal import find_peaks
        
        assert len(x) == len(y)
        assert mode in ['auto', 'raw'], "mode must be 'auto' or 'raw'"
        
        # 确保输入是一维数组
        x = np.array(x).flatten()
        y = np.array(y).flatten()
        
        if mode == 'raw':
            # raw模式：直接使用原始信号计算互相关
            n = len(x)
            # 计算互相关和自相关
            corr_xy = np.correlate(x, y, mode='same')
            corr_xx = np.correlate(x, x, mode='same')
            corr_yy = np.correlate(y, y, mode='same')

            max_corr_xy = np.max(corr_xy)
            max_corr_xx = np.max(corr_xx)
            max_corr_yy = np.max(corr_yy)

            if max_corr_xy > 0:
                similarity = max_corr_xy / np.sqrt(max_corr_yy*max_corr_xx)
                similarity = float(np.clip(similarity, 0.0, 1.0))
            else:
                similarity = 0.0


            if similarity > 0.9:
                pass
            # 计算x和y的偏移量（找到互相关最大值的位置）
            max_idx = np.argmax(corr_xy)
            center_idx = n // 2
            offset = max_idx - center_idx  # 正数表示y相对于x向右偏移
            
            return similarity, offset
        
        else:  # mode == 'auto'
            # 估计主频
            freq_x = self._estimate_dominant_freq(x, fps)
            freq_y = self._estimate_dominant_freq(y, fps)
            
            # 如果无法估计主频，使用默认值
            if freq_x is None:
                freq_x = fps / len(x)  # 使用信号长度估计
            if freq_y is None:
                freq_y = fps / len(y)
            
            # 使用平均主频来估计distance用于峰值检测
            avg_freq = (freq_x + freq_y) / 2
            if 'distance' not in peak_kwargs:
                period_samples = fps / avg_freq if avg_freq > 0 else len(x) // 10
                default_distance = max(1, int(period_samples * 0.8))
            else:
                default_distance = peak_kwargs['distance']
            
            default_kwargs = {
                'height': None,
                'distance': default_distance,
                'prominence': None,
                'threshold': None
            }
            default_kwargs.update(peak_kwargs)
            
            # 检测峰值
            peaks_x, _ = find_peaks(x, **default_kwargs)
            peaks_y, _ = find_peaks(y, **default_kwargs)
            
            # 确保峰值索引在有效范围内
            peaks_x = peaks_x[peaks_x < len(x)]
            peaks_y = peaks_y[peaks_y < len(y)]
            
            # 如果没有检测到峰值，使用raw模式
            if len(peaks_x) == 0 or len(peaks_y) == 0:
                # 回退到raw模式
                n = len(x)
                corr_xy = np.correlate(x, y, mode='same')
                corr_xx = np.correlate(x, x, mode='same')
                corr_yy = np.correlate(y, y, mode='same')
                
                max_corr_xy = np.max(corr_xy)
                max_corr_xx = np.max(corr_xx)
                max_corr_yy = np.max(corr_yy)
                
                if max_corr_xy > 0:
                    similarity = max_corr_xy / np.sqrt(max_corr_yy*max_corr_xx)
                    similarity = float(np.clip(similarity, 0.0, 1.0))
                else:
                    similarity = 0.0
                
                max_idx = np.argmax(corr_xy)
                center_idx = n // 2
                offset = max_idx - center_idx
                return similarity, offset
            
            # 使用主频和峰值恢复信号
            n = len(x)
            ref = self.DATA
            freq_ref = self.freq_ref
            
            # 恢复x和y的信号
            x_recovered = self._recover_signal_from_template(freq_ref, ref, n, peaks_x, freq_x)
            y_recovered = self._recover_signal_from_template(freq_ref, ref, n, peaks_y, freq_y)
            
            # 计算恢复后信号的互相关和自相关
            corr_xy = np.correlate(x_recovered, y_recovered, mode='same')
            corr_xx = np.correlate(x_recovered, x_recovered, mode='same')
            corr_yy = np.correlate(y_recovered, y_recovered, mode='same')
            
            max_corr_xy = np.max(corr_xy)
            max_corr_xx = np.max(corr_xx)
            max_corr_yy = np.max(corr_yy)

            if max_corr_xy > 0:
                similarity = max_corr_xy / np.sqrt(max_corr_yy*max_corr_xx)
                similarity = float(np.clip(similarity, 0.0, 1.0))
            else:
                similarity = 0.0
            
            if similarity > 0.9:
                pass
            
            # 计算x和y的偏移量（找到互相关最大值的位置）
            max_idx = np.argmax(corr_xy)
            center_idx = n // 2
            offset = max_idx - center_idx  # 正数表示y相对于x向右偏移
            
            return similarity, offset

    def get_similarity_by_path(self, path, fps, freq_target, num_points, cut_off_thr = 0.7, show = False, show_thr = 0.9):
        dic = {}
        dir_path = path
        for name in os.listdir(dir_path):
            # 如果name不是文件夹，跳过
            file_path = os.path.join(dir_path, name)
            if not os.path.isdir(file_path):
                continue
            file_path = os.path.join(dir_path, name)
            if name not in dic:
                dic[name] = {}
            for state in os.listdir(file_path):
                if state not in dic[name]:
                    dic[name][state] = {}
                file_path_2 = os.path.join(file_path, state)
                for file in os.listdir(file_path_2):
                    if not file.endswith(".csv"):
                        continue
                    with open(os.path.join(file_path_2, file), "r") as f:
                        data = f.read()
                        dic[name][state][file] = [int(x.split(",")[0]) for x in data.split("\n")[1:-1]]

        name_list = list(dic.keys())   
        state_list = list(dic[name_list[0]].keys())
        ref = self.DATA
        sim_dic = {}
        pearson_dic = {}
        for name in name_list:
            if name not in sim_dic:
                sim_dic[name] = []
                pearson_dic[name] = []
            for state in state_list:
                for file in dic[name][state].keys():
                    hk = dic[name][state_list[0]][file]
                    pcm = dic[name][state_list[1]][file]
                    hk = np.array(hk)
                    pcm = np.array(pcm)
                    hk = hk[(hk>200)&(hk<1400)]
                    pcm = pcm[(pcm>200)&(pcm<1400)]
                    hk_wave = self._recover_signal_from_template(self.freq_ref, ref, num_points, hk, freq_target)
                    pcm_wave = self._recover_signal_from_template(self.freq_ref, ref, num_points, pcm, freq_target)
                    
                    pearson = np.corrcoef(hk_wave, pcm_wave)[0, 1]
                    hk_peak = np.zeros(num_points)
                    pcm_peak = np.zeros(num_points)
                    for p in hk:
                        hk_peak[p] = 1
                    for p in pcm:
                        pcm_peak[p] = 1
                    corr_sim, offset = self.peak_similarity(hk_wave, pcm_wave, fps, mode='raw')
                    a = hk_wave-np.min(hk_wave)
                    a = a/np.max(a)
                    b = pcm_wave-np.min(pcm_wave)
                    b = b/np.max(b)
                    if offset > 0:
                        # offset > 0: b在a的右边，a向右移动offset，b向左移动offset
                        a_aligned = a[offset:]
                        b_aligned = b[:len(b)-offset]
                    elif offset < 0:
                        # offset < 0: b在a的左边，a向左移动|offset|，b向右移动|offset|
                        a_aligned = a[:len(a)+offset]  # offset是负数，所以+offset实际上是减去
                        b_aligned = b[-offset:]
                    else:
                        # offset == 0: 无需对齐
                        a_aligned = a
                        b_aligned = b
                    pearson_aligned = np.corrcoef(a_aligned, b_aligned)[0, 1]
                    if show and corr_sim > show_thr:
                        plt.figure(figsize=(12, 4))
                        plt.plot(a_aligned, label='HK Wave (Aligned)')
                        plt.plot(b_aligned, label='PCM Wave (Aligned)')
                        plt.legend()
                        plt.title(f'Aligned Signals (offset={offset}, similarity={corr_sim:.4f}, pearson={pearson_aligned:.4f})')
                        plt.xlabel('Sample')
                        plt.show()
                    sim_dic[name].append(corr_sim)
                    pearson_dic[name].append(pearson_aligned)
        # 设置字体为SimHei（黑体）
        plt.rcParams['font.sans-serif'] = ['SimHei']
        # 解决坐标轴负号显示问题
        plt.rcParams['axes.unicode_minus'] = False
        if show:
            for name in name_list:
                plt.scatter(np.arange(len(sim_dic[name])), sim_dic[name], label=f"{name} similarity")
                plt.scatter(np.arange(len(pearson_dic[name])), pearson_dic[name], label=f"{name} pearson")
            plt.legend(loc='best')
            plt.show()
        for name in name_list:
            sim = np.array(sim_dic[name])
            pearson = np.array(pearson_dic[name])
            print(name, f"similarity: {np.mean(sim[sim>cut_off_thr])}, pearson: {np.mean(pearson[pearson>cut_off_thr])}")

    def get_wave_similarity_by_path(self, path, cut_off_thr = 0.7, show = False, show_thr = 0.9):
        dic = {}
        dir_path = path
        for name in os.listdir(dir_path):
            # 如果name不是文件夹，跳过
            file_path = os.path.join(dir_path, name)
            if not os.path.isdir(file_path):
                continue
            file_path = os.path.join(dir_path, name)
            if name not in dic:
                dic[name] = {}
            for state in os.listdir(file_path):
                if state not in dic[name]:
                    dic[name][state] = {}
                file_path_2 = os.path.join(file_path, state)
                for file in os.listdir(file_path_2):
                    if not file.endswith(".csv"):
                        continue
                    with open(os.path.join(file_path_2, file), "r") as f:
                        data = f.read()
                        if "HK" in state:
                            dic[name][state][file] = np.array([float(x) for x in data.split("\n")[1:-1]])
                        else:
                            dic[name][state][file] = np.array([float(x.split(",")[1]) for x in data.split("\n")[1:-1]])

        name_list = list(dic.keys())   
        state_list = list(dic[name_list[0]].keys())
        ref = self.DATA
        sim_dic = {}
        pearson_dic = {}
        for name in name_list:
            if name not in sim_dic:
                sim_dic[name] = []
                pearson_dic[name] = []
            for state in state_list:
                for file in dic[name][state].keys():
                    hk = dic[name][state_list[0]][file][::2]
                    pcm = dic[name][state_list[1]][file]

                    min_len = min(len(hk), len(pcm))
                    hk = hk[:min_len]
                    pcm = pcm[:min_len]
                    a = hk-np.min(hk)
                    a = a/np.max(a)
                    b = pcm-np.min(pcm)
                    b = b/np.max(b)
                    
                    # 获取偏移量（offset正数表示b相对于a向右偏移）
                    similarity, offset = self.peak_similarity(a, b, mode='raw')
                    if similarity > 0.95:
                        pass
                    if offset > 0:
                        # offset > 0: b在a的右边，a向右移动offset，b向左移动offset
                        a_aligned = a[offset:]
                        b_aligned = b[:len(b)-offset]
                    elif offset < 0:
                        # offset < 0: b在a的左边，a向左移动|offset|，b向右移动|offset|
                        a_aligned = a[:len(a)+offset]  # offset是负数，所以+offset实际上是减去
                        b_aligned = b[-offset:]
                    else:
                        # offset == 0: 无需对齐
                        a_aligned = a
                        b_aligned = b
                    
                    # 确保两个数组长度一致
                    final_len = min(len(a_aligned), len(b_aligned))
                    a_aligned = a_aligned[:final_len]
                    b_aligned = b_aligned[:final_len]
                    
                    # 计算皮尔逊相关性
                    pearson = np.corrcoef(a_aligned, b_aligned)[0, 1]
                    if np.isnan(similarity):
                        similarity = 0.0
                    
                    if show and similarity > show_thr:
                        plt.figure(figsize=(12, 4))
                        plt.plot(a_aligned, label='HK Wave (Aligned)')
                        plt.plot(b_aligned, label='PCM Wave (Aligned)')
                        plt.legend()
                        plt.title(f'Aligned Signals (offset={offset}, similarity={similarity:.4f}, pearson={pearson:.4f})')
                        plt.xlabel('Sample')
                        plt.show()
                    sim_dic[name].append(similarity)
                    pearson_dic[name].append(pearson)
        # 设置字体为SimHei（黑体）
        plt.rcParams['font.sans-serif'] = ['SimHei']
        # 解决坐标轴负号显示问题
        plt.rcParams['axes.unicode_minus'] = False
        if show:
            for name in name_list:
                plt.scatter(np.arange(len(sim_dic[name])), sim_dic[name], label=f"{name} similarity")
                plt.scatter(np.arange(len(pearson_dic[name])), pearson_dic[name], label=f"{name} pearson")
            plt.legend(loc='best')
            plt.show()

        for name in name_list:
            sim = np.array(sim_dic[name])
            pearson = np.array(pearson_dic[name])
            print(name, f"similarity: {np.mean(sim[sim>cut_off_thr])}, pearson: {np.mean(pearson[pearson>cut_off_thr])}")

if __name__ == "__main__":
    corr_pcc = CorrPCC()
    # corr_pcc.get_similarity_by_path(
    #     path = r"D:\work\lc\yu\new_peak", 
    #     fps = 200, # 采样率
    #     freq_target = 0.875, # 目标频率
    #     num_points = 1700, # 信号长度点数
    #     show=True, # 是否绘制结果图
    #     show_thr=1, # 绘制结果图的阈值
    #     cut_off_thr=0.7 # 截断低相似度点的阈值
    #     )
    # 假设有两个波形x,y, 还可以直接计算它们的相似度
    # similarity, offset = corr_pcc.peak_similarity(x, y, fps, mode='raw') # similarity: 0-1, offset: 偏移量
    corr_pcc.get_wave_similarity_by_path(
        path = r"D:\work\lc\yu\wave", 
        cut_off_thr=0.6,
        show=True,
        show_thr=1,
        )
    