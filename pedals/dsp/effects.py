"""外围效果：噪声门、合唱、数码感（bitcrush）、Schroeder 混响、限幅器。

全部按块处理、纯向量化，不写逐样本 Python 循环 —— 这样 256 采样的块在
音频回调里有充足的时间预算。
"""
from __future__ import annotations

from collections import deque

import numpy as np

TWO_PI = 2.0 * np.pi


def db2lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


class RampGain:
    """块级增益平滑（块内线性插值，避免阶梯噪声）。"""

    def __init__(self, blocks: int, init: float = 1.0):
        self.coef = 1.0 - np.exp(-1.0 / max(blocks, 1))
        self.g = float(init)

    def next(self, target: float, block: int) -> np.ndarray:
        g0 = self.g
        self.g = g0 + (target - g0) * self.coef
        return np.linspace(g0, self.g, block, endpoint=False)


class NoiseGate:
    """块 RMS 检测的噪声门，带迟滞，防静音时发出变声器怪声。"""

    def __init__(self, block: int = 256, sr: int = 48000,
                 attack_ms: float = 1.0, release_ms: float = 90.0):
        self.block = block
        self.a = 1.0 - np.exp(-block / (sr * attack_ms / 1000.0))
        self.r = 1.0 - np.exp(-block / (sr * release_ms / 1000.0))
        self.open = 0.0            # 0 = 关, 1 = 开
        self.g = 0.0

    def process(self, x: np.ndarray, threshold_db: float) -> np.ndarray:
        rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
        lvl_db = 20.0 * np.log10(rms)
        target = 1.0 if lvl_db > threshold_db else 0.0
        coef = self.a if target > self.open else self.r
        self.open += (target - self.open) * coef
        g0 = self.g
        self.g = self.open
        ramp = np.linspace(g0, self.g, x.shape[0], endpoint=False)
        return x * ramp


class Chorus:
    """分数延迟合唱（LFO 调制延迟线），给初音那类"宽+合成"感。"""

    def __init__(self, sr: int = 48000, block: int = 256,
                 base_ms: float = 12.0, depth_ms: float = 4.0, max_ms: float = 40.0):
        self.sr = sr
        self.block = block
        self.base = base_ms * sr / 1000.0
        self.depth = depth_ms * sr / 1000.0
        self.size = 1 << int(np.ceil(np.log2(max_ms * sr / 1000.0 + block + 8)))
        self.buf = np.zeros(self.size)
        self.ptr = 0
        self.phase = 0.0

    def process(self, x: np.ndarray, mix: float, rate_hz: float) -> np.ndarray:
        if mix <= 1e-4:
            # 仍然把数据写进延迟线，保证下次开启时是连续的
            n = len(x)
            self._write(x)
            self.ptr = int((self.ptr + n) % self.size)
            self.phase = (self.phase + n * rate_hz / self.sr) % 1.0
            return x
        n = x.shape[0]
        pos = self.ptr + np.arange(n, dtype=np.float64)
        lfo = np.sin(TWO_PI * (self.phase + np.arange(n) * rate_hz / self.sr))
        self.phase = (self.phase + n * rate_hz / self.sr) % 1.0
        delay = self.base + self.depth * lfo
        self._write(x)
        read = pos - delay
        i = np.floor(read)
        frac = read - i
        i0 = i.astype(np.int64) % self.size
        i1 = (i0 + 1) % self.size
        wet = self.buf[i0] * (1.0 - frac) + self.buf[i1] * frac
        self.ptr = int((self.ptr + n) % self.size)
        return x * (1.0 - mix * 0.5) + wet * mix

    def _write(self, x: np.ndarray) -> None:
        n = x.shape[0]
        idx = (self.ptr + np.arange(n, dtype=np.int64)) % self.size
        self.buf[idx] = x


class Crusher:
    """比特 + 采样率压缩，初音/机械味。"""

    def __init__(self, block: int = 256):
        self.block = block

    def process(self, x: np.ndarray, amount: float) -> np.ndarray:
        if amount <= 1e-3:
            return x
        a = min(1.0, max(0.0, amount))
        bits = 16.0 - 12.0 * a                     # 16 -> 4 bit
        q = 2.0 ** (bits - 1.0)
        y = np.round(x * q) / q
        k = 1 << int(round(3.0 * a))               # 1 / 2 / 4 / 8 倍降采样
        if k > 1 and self.block % k == 0:
            idx = (np.arange(x.shape[0]) // k) * k
            y = y[idx]
        return y


class _Comb:
    """反馈梳状滤波（延迟按整块计时，所以反馈可以整块闭式完成）。"""

    def __init__(self, delay_blocks: int, block: int):
        self.q: deque[np.ndarray] = deque(
            [np.zeros(block) for _ in range(max(1, delay_blocks))],
            maxlen=max(1, delay_blocks),
        )

    def process(self, x: np.ndarray, fb: float) -> np.ndarray:
        delayed = self.q[0]
        self.q.append(x + delayed * fb)
        return delayed


class _Allpass:
    def __init__(self, delay_blocks: int, block: int, g: float = 0.5):
        self.g = g
        self.q: deque[np.ndarray] = deque(
            [np.zeros(block) for _ in range(max(1, delay_blocks))],
            maxlen=max(1, delay_blocks),
        )

    def process(self, x: np.ndarray) -> np.ndarray:
        d = self.q[0]
        v = x + d * self.g
        self.q.append(v)
        return d - v * self.g


class Reverb:
    """Schroeder 混响：4 并行 comb + 2 串联 allpass。

    延迟量化到整块（5.33ms 一档），因为延迟都 > block，所以反馈可以在块级别闭式完成。
    """

    COMB_BLOCKS = (7, 9, 11, 13)      # ≈ 37 / 48 / 59 / 69 ms @48k, block=256
    ALLPASS_BLOCKS = (2, 3)

    def __init__(self, block: int = 256, sr: int = 48000):
        self.block = block
        self.sr = sr
        self.combs = [_Comb(b, block) for b in self.COMB_BLOCKS]
        self.aps = [_Allpass(b, block, 0.5) for b in self.ALLPASS_BLOCKS]

    def process(self, x: np.ndarray, mix: float, size: float) -> np.ndarray:
        if mix <= 1e-4:
            for c in self.combs:
                c.process(x * 0.0, 0.0)
            for a in self.aps:
                a.process(x * 0.0)
            return x

        size = min(1.0, max(0.0, size))
        fb = 0.55 + 0.38 * size           # 0.55 .. 0.93

        acc = np.zeros(self.block)
        for comb in self.combs:
            acc += comb.process(x * 0.6, fb)
        y = acc * 0.25
        for ap in self.aps:
            y = ap.process(y)
        return x * (1.0 - mix) + y * mix


class Limiter:
    """输出保护：峰值限幅 + 软削波，防止变声后突然爆音伤耳朵/音箱。"""

    def __init__(self, block: int = 256, sr: int = 48000,
                 ceiling: float = 0.92, release_ms: float = 120.0):
        self.block = block
        self.ceiling = ceiling
        self.coef = 1.0 - np.exp(-block / (sr * release_ms / 1000.0))
        self.g = 1.0

    def process(self, x: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(x))) + 1e-12
        target = min(1.0, self.ceiling / peak)
        if target < self.g:
            g0 = target            # 立刻压下去（避免延迟/过冲）
            self.g = target
        else:
            g0 = self.g
            self.g = g0 + (target - g0) * self.coef
        ramp = np.linspace(g0, self.g, x.shape[0], endpoint=False)
        y = x * ramp
        # 软削波兜底
        over = np.abs(y) > 0.99
        if np.any(over):
            y = np.tanh(y * 1.05) / 1.05
        return y
