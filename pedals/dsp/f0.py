"""单音音高检测（YIN 的 numpy 向量化版本）。

吉他单音场景下够用：窗口 1024 + lag 到 685（对应 70Hz）→ FFT 长度 4096，
每次调用约 40µs，5.3ms 调一次完全不是瓶颈。
"""
from __future__ import annotations

import numpy as np


class PitchDetector:
    def __init__(self, sr: int = 48000, hop: int = 256, win: int = 1024,
                 fmin: float = 70.0, fmax: float = 1500.0, threshold: float = 0.15):
        self.sr = sr
        self.hop = hop
        self.win = win
        self.fmin = fmin
        self.fmax = fmax
        self.threshold = threshold

        self.tau_min = max(2, int(sr / fmax))
        self.tau_max = int(sr / fmin)
        self.len = win + self.tau_max

        self.buf = np.zeros(self.len)
        self.n_fft = 1
        while self.n_fft < 2 * self.len:
            self.n_fft <<= 1
        self._tau = np.arange(self.tau_max + 1)
        self._tau_scale = np.maximum(self._tau, 1)
        self.last_f0 = 0.0
        self.last_conf = 0.0

    def push(self, x: np.ndarray) -> None:
        h = x.shape[0]
        if h >= self.len:
            self.buf[:] = x[-self.len:]
            return
        self.buf[:-h] = self.buf[h:]
        self.buf[-h:] = x

    def detect(self) -> tuple[float, float]:
        """返回 (f0_hz, confidence)。confidence < 0.5 视为没有稳定音高。"""
        x = self.buf
        W = self.win
        tmax = self.tau_max

        sq = x * x
        cs = np.empty(self.len + 1)
        cs[0] = 0.0
        np.cumsum(sq, out=cs[1:])
        e1 = cs[W]
        if e1 / W < 1e-7:                       # 静音
            self.last_f0, self.last_conf = 0.0, 0.0
            return 0.0, 0.0

        # CC(tau) = sum_{j<W} x[tau+j] * x[j]
        A = np.fft.rfft(x, self.n_fft)
        B = np.fft.rfft(x[:W], self.n_fft)
        cc = np.fft.irfft(A * np.conj(B), self.n_fft)[:tmax + 1]

        e2 = cs[W:tmax + 1 + W] - cs[:tmax + 1]
        d = e1 + e2 - 2.0 * cc
        np.maximum(d, 0.0, out=d)

        # cumulative mean normalized difference
        cum = np.cumsum(d[1:])
        den = cum / self._tau_scale[1:]
        dprime = np.ones(tmax + 1)
        mask = den > 1e-12
        idx_dp = np.nonzero(mask)[0] + 1
        dprime[idx_dp] = d[1:][mask] / den[mask]

        seg = dprime[self.tau_min:tmax + 1]
        if seg.size < 3:
            self.last_f0, self.last_conf = 0.0, 0.0
            return 0.0, 0.0

        cand = np.nonzero(
            (seg[1:-1] < seg[:-2]) & (seg[1:-1] <= seg[2:]) & (seg[1:-1] < self.threshold)
        )[0]
        if cand.size:
            t = self.tau_min + int(cand[0]) + 1
        else:
            t = self.tau_min + int(np.argmin(seg))

        conf = float(1.0 - dprime[t])
        if conf < 0.45:
            # 退一步：取全局最小，看是否还能救
            t2 = self.tau_min + int(np.argmin(seg))
            c2 = float(1.0 - dprime[t2])
            if c2 > conf:
                t, conf = t2, c2

        # 抛物线插值到亚采样精度
        t_ref = float(t)
        if 0 < t < tmax:
            a, b, c = dprime[t - 1], dprime[t], dprime[t + 1]
            denom = a - 2.0 * b + c
            if abs(denom) > 1e-12:
                delta = 0.5 * (a - c) / denom
                delta = max(-1.0, min(1.0, delta))
                t_ref = t + delta

        f0 = self.sr / t_ref
        if conf < 0.35 or not np.isfinite(f0):
            self.last_f0, self.last_conf = 0.0, max(conf, 0.0)
            return 0.0, max(conf, 0.0)
        self.last_f0, self.last_conf = float(f0), conf
        return float(f0), conf


# ---------------------------------------------------------------- 音阶量化
SCALES: dict[str, tuple[int, ...]] = {
    "chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "pentatonic": (0, 2, 4, 7, 9),
}


def quantize_freq(f0: float, scale: str = "chromatic", a4: float = 440.0) -> float:
    """把频率吸附到音阶上，返回吸附后的频率。"""
    if f0 <= 0:
        return 0.0
    degrees = SCALES.get(scale, SCALES["chromatic"])
    midi = 69.0 + 12.0 * np.log2(f0 / a4)
    base = int(np.floor(midi))
    frac = midi - base
    pc = base % 12
    # 候选：本八度内的音阶音 + 上下相邻音阶音
    cands: list[float] = []
    for octave in (-1, 0, 1):
        for deg in degrees:
            m = base - pc + deg + octave * 12
            cands.append(m)
    cands_arr = np.array(cands, dtype=np.float64)
    nearest = cands_arr[np.argmin(np.abs(cands_arr - midi))]
    return float(a4 * 2.0 ** ((nearest - 69.0) / 12.0))
