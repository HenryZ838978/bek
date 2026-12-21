"""因果韵律特征（v1.10）：每帧拖尾窗 log-RMS + 自相关 F0。

依据：v1.1–v1.9b 消融已证 SenseVoice 特征 + 能量/延迟余弦在「附和 vs 打断」
（bc_stop 44.9%，KPI <2%）上排序能力耗尽；两类事件的声学差异主要在韵律
（音高/能量轮廓、时长结构——附和低能量、音区常平/降；真打断能量高、常升调）。

设计约束：
- 严格因果：第 j 帧只用 [center-160ms, center] 的拖尾窗（帧中心定义同
  model_v1：chunk c 帧 i 中心 = c*192 + i*60+35 ms），无未来泄漏。
- 尺度鲁棒：RMS 取 log；F0 用归一化自相关（对电平不敏感）。
- 便宜：93 帧 × 2 流，纯 numpy FFT，worker 里 <2ms/窗，不碰 GPU。

特征 (T, 4)：
  0 log_rms   log10(rms)，clip [-4,0] 后 +2 → [-2,2]
  1 conf      归一化自相关峰值（周期性强度 0–1）
  2 f0_log    voiced 时 log2(f0/110)/2（clip ±1.5），否则 0
  3 f0_soft   f0_log × conf（软 voiced 音高）
"""
from __future__ import annotations

import numpy as np

from model_v1 import CHUNK_SAMPLES, FRAME_CENTERS_MS, FRAMES_PER_CHUNK

SR = 16000
WIN_MS = 160                       # 拖尾窗长
WIN = int(WIN_MS / 1000 * SR)      # 2560
DEC = 2                            # F0 在 8k 域算
WIN8 = WIN // DEC                  # 1280
LAG_MIN, LAG_MAX = 20, 114         # 8k 采样域：70–400 Hz
VOICED_CONF = 0.45
RMS_FLOOR_LOG = -3.0               # rms < 1e-3 不判 voiced

# 拖尾窗重叠掩码的三角卷积核（8k 域低通防混叠）
_AA = np.array([0.25, 0.5, 0.25], np.float32)


def _frame_f0(w8: np.ndarray, r0: float) -> tuple[float, float]:
    """w8: 8k 域拖尾窗（去均值后）。返回 (conf, f0)。r0 = 8k 域能量（判静音用）。"""
    if r0 < 1e-9:
        return 0.0, 0.0
    n = len(w8)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(w8, nfft)
    ac = np.fft.irfft(F * np.conj(F), nfft)[: LAG_MAX + 1]
    lags = np.arange(LAG_MIN, LAG_MAX + 1)
    # 偏差修正（无偏归一化自相关）：
    # nc(L) = Σ x_i x_{i+L} / sqrt(Σ_{i<n-L} x_i² · Σ_{i≥L} x_i²)
    cs = np.concatenate([[0.0], np.cumsum(w8 * w8)])
    e = np.sqrt(np.maximum(cs[n - lags] * (cs[n] - cs[lags]), 1e-12))
    nc = ac[LAG_MIN: LAG_MAX + 1] / (e + 1e-12)
    m = float(nc.max())
    # 倍频程消歧：周期信号在 k·T 处 nc 近似相等（整数化后长滞后甚至略高），
    # 取「达到峰值 95% 的最小滞后」——真基频滞后。
    ok = np.where(nc >= 0.95 * m)[0]
    k = int(ok[0]) if len(ok) else int(np.argmax(nc))
    return float(m), 8000.0 / lags[k]


def _one_window(w: np.ndarray) -> tuple[float, float, float, float]:
    """一个拖尾窗（恰 WIN 样本）→ (log_rms, conf, f0_log, f0_soft)。"""
    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)) + 1e-12)
    lr = np.clip(np.log10(rms), -4.0, 0.0) + 2.0
    w8 = np.convolve(w[::DEC], _AA, "same").astype(np.float32)
    w8 = w8 - w8.mean()
    r0 = float(np.dot(w8, w8))
    conf, f0 = _frame_f0(w8, r0)
    voiced = conf > VOICED_CONF and np.log10(rms) > RMS_FLOOR_LOG
    f0_log = float(np.clip(np.log2(max(f0, 1e-3) / 110.0) / 2.0, -1.5, 1.5)) if voiced else 0.0
    return lr, conf, f0_log, f0_log * conf


def prosody_frames_at(wav: np.ndarray, centers_s: list[float]) -> np.ndarray:
    """指定时刻（秒，相对 wav 起点）的拖尾窗韵律特征 → (len(centers_s), 4)。
    流式增量用：传「历史+当前块」波形与块内 3 个帧中心时刻。"""
    out = np.zeros((len(centers_s), 4), np.float32)
    for j, t in enumerate(centers_s):
        end = int(t * SR)
        if end <= 0:
            continue
        s = max(0, end - WIN)
        w = wav[s:end]
        if len(w) < WIN:
            w = np.concatenate([np.zeros(WIN - len(w), np.float32), w])
        out[j] = _one_window(w)
    return out


def prosody_frames(wav: np.ndarray, n_chunk: int | None = None) -> np.ndarray:
    """整段波形 → (n_chunk*3, 4) 因果韵律特征（帧网格同 model_v1）。"""
    if n_chunk is None:
        n_chunk = len(wav) // CHUNK_SAMPLES
    T = n_chunk * FRAMES_PER_CHUNK
    centers = [c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
               for j in range(T) for c, i in [divmod(j, FRAMES_PER_CHUNK)]]
    return prosody_frames_at(wav, centers)
