"""Time, spectral and nonlinear descriptors of EEG epochs in volts."""

import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import spectrogram, welch
from scipy.stats import kurtosis, skew


# 五个 EEG 频带，单位 Hz；实际积分使用左闭右开区间 [lo, hi)。
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


# ==================== 特征提取：辅助函数 ====================
def hjorth_features(x):
    """输入单通道分段，返回 Hjorth 活动性、移动性和复杂度。"""
    # 一阶、二阶差分刻画相邻采样点的变化；这里没有除以采样间隔。
    dx = np.diff(x)
    ddx = np.diff(dx)
    # 添加极小量，避免常量信号导致后面的比值除以零。
    var0 = np.var(x) + 1e-15
    var1 = np.var(dx) + 1e-15
    var2 = np.var(ddx) + 1e-15
    # 活动性：原信号方差，反映幅度波动强度。
    activity = var0
    # 移动性：一阶差分与原信号的方差比开方，反映相邻采样点变化快慢。
    mobility = np.sqrt(var1 / var0)
    mobility_dx = np.sqrt(var2 / var1)
    # 复杂度：一阶差分的移动性 / 原信号的移动性，反映波形变化复杂程度。
    complexity = mobility_dx / (mobility + 1e-15)
    return activity, mobility, complexity


def permutation_entropy(x, order=3, delay=1):
    """归一化排列熵：用局部采样值的排序模式衡量序列的不规则程度。

    默认每组取 3 个相邻采样点；delay 为组内采样点间隔（采样点数）。
    用 log(order!) 归一化，值通常在 0～1 之间，越大表示排序模式越多样。
    """
    # 可构造的延迟嵌入窗口数；数据不足时返回 NaN，交给后续流程处理。
    n = len(x) - delay * (order - 1)
    if n <= 1:
        return np.nan
    patterns = np.empty((n, order), dtype=float)
    for j in range(order):
        patterns[:, j] = x[j * delay:j * delay + n]
    # 每行按数值排序得到一种模式，再统计各模式的出现概率。
    ranks = np.argsort(patterns, axis=1)
    _, counts = np.unique(ranks, axis=0, return_counts=True)
    probs = counts / counts.sum()
    entropy = -np.sum(probs * np.log(probs + 1e-15))
    max_entropy = np.log(math.factorial(order))
    return float(entropy / max_entropy) if max_entropy > 0 else np.nan


# ==================== 特征提取：核心函数 ====================
def extract_epoch_features(epoch, sfreq, channel_names):
    """将一个 EEG 分段转换为一行特征（以字典形式返回）。

    参数：epoch 为“通道数 × 采样点数”的数组，主流程传入的幅值单位为 V；
    sfreq 为采样率（Hz）；channel_names 与 epoch 的通道顺序一致。
    输出：键名为“通道名_特征名”，例如 Fp1_alpha_relative_power。
    每通道共 32 项：7 个时域统计量、3 个 Hjorth 参数、1 个排列熵、
    10 个频带功率指标、10 个短时频带功率指标和 1 个谱熵。
    """
    features = {}
    n_channels, n_samples = epoch.shape
    # 1. Welch 功率谱密度（PSD）：对整个分段估计频率上的功率分布。
    # 子窗最长 2 秒，且不超过当前分段；返回 psd 的形状为“通道 × 频率”。
    nperseg = min(n_samples, max(8, int(sfreq * 2)))
    freqs, psd = welch(epoch, fs=sfreq, nperseg=nperseg, axis=-1)
    # 2. 短时功率谱：子窗最长 1 秒，约 50% 重叠，保留段内时间变化。
    # tf_psd 的形状为“通道 × 频率 × 时间窗”。
    tf_nperseg = min(n_samples, max(8, int(sfreq)))
    tf_noverlap = tf_nperseg // 2
    tf_freqs, _, tf_psd = spectrogram(
        epoch, fs=sfreq, nperseg=tf_nperseg, noverlap=tf_noverlap,
        axis=-1, mode="psd",
    )

    for ci, ch in enumerate(channel_names):
        x = epoch[ci].astype(float)
        # 3. 时域统计特征（7 项），分别描述幅度、分布形状及过零情况。
        # mean：均值，反映直流偏移；std：标准差，反映幅度离散程度（均为 V）。
        features[f"{ch}_mean"] = float(np.mean(x))
        features[f"{ch}_std"] = float(np.std(x))
        # rms：均方根，反映信号的有效幅度（V）。
        features[f"{ch}_rms"] = float(np.sqrt(np.mean(x ** 2)))
        # skew：偏度，反映分布不对称性；kurtosis：超额峰度（正态分布为 0）。
        features[f"{ch}_skew"] = float(skew(x, bias=False)) if n_samples > 2 else np.nan
        features[f"{ch}_kurtosis"] = float(kurtosis(x, bias=False)) if n_samples > 3 else np.nan
        # ptp：最大值减最小值，即峰峰值（V）。
        features[f"{ch}_ptp"] = float(np.ptp(x))
        # zero_crossing：相邻采样点符号改变的比例，并非每秒过零次数。
        features[f"{ch}_zero_crossing"] = float(np.mean(np.diff(np.signbit(x)) != 0))
        # 4. Hjorth 参数（3 项）与排列熵（1 项），具体定义见上方辅助函数。
        act, mob, comp = hjorth_features(x)
        features[f"{ch}_hjorth_activity"] = float(act)
        features[f"{ch}_hjorth_mobility"] = float(mob)
        features[f"{ch}_hjorth_complexity"] = float(comp)
        features[f"{ch}_permutation_entropy"] = permutation_entropy(x)

        # 5. 频域特征：逐通道对 PSD 积分，将频率密度转换为功率（V²）。
        p = psd[ci]
        # 分母是 Welch 返回的全部频率点上的总功率，包含滤波后的残余功率；
        # 不是下方五个频带功率的简单相加。极小量用于避免除以零。
        total_power = float(trapezoid(p, freqs)) + 1e-20
        for band, (lo, hi) in BANDS.items():
            # 每个频带上限不超过奈奎斯特频率；高频截止由前面的预处理滤波控制。
            upper = min(hi, sfreq / 2.0)
            mask = (freqs >= lo) & (freqs < upper)
            # 至少需要两个频率点才能进行梯形积分，不足时该频带功率记为 0。
            if mask.sum() >= 2:
                band_power = float(trapezoid(p[mask], freqs[mask]))
            else:
                band_power = 0.0
            # 每频带 2 项：绝对功率（V²）及其占总功率的比例（无量纲）。
            features[f"{ch}_{band}_power"] = band_power
            features[f"{ch}_{band}_relative_power"] = band_power / total_power

            # 6. 短时频域特征：先在每个时间窗内对频带 PSD 积分，
            # 再沿时间计算均值 tf_mean 和标准差 tf_std（均为 V²）。
            # 五个频带各 2 项，共 10 项，反映当前分段内频带功率的水平和波动。
            tf_mask = (tf_freqs >= lo) & (tf_freqs < upper)
            if tf_mask.sum() >= 2:
                band_time_power = trapezoid(
                    tf_psd[ci, tf_mask, :], tf_freqs[tf_mask], axis=0
                )
                features[f"{ch}_{band}_tf_mean"] = float(np.mean(band_time_power))
                features[f"{ch}_{band}_tf_std"] = float(np.std(band_time_power))
            else:
                features[f"{ch}_{band}_tf_mean"] = 0.0
                features[f"{ch}_{band}_tf_std"] = 0.0

        # 7. 谱熵（1 项）：把各频率点 PSD 归一化为概率分布，计算 Shannon 熵，
        # 再除以 log(频率点数)。越大表示功率分布越分散，越小表示越集中。
        ps = p / (np.sum(p) + 1e-20)
        features[f"{ch}_spectral_entropy"] = float(
            -np.sum(ps * np.log(ps + 1e-20)) / np.log(len(ps))
        ) if len(ps) > 1 else np.nan

    return features
