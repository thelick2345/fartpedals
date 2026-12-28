"""多音（双音）音高检测。

YIN 是单音检测器：弹双音时它只给一个"组合周期"，所以只出一个人声。
这里用谐波求和 + 扣减把第二个音找出来：

  1. 第一个音直接信 YIN（它很准，实测 ±4 cents）；
  2. 把这个音的 1~8 次谐波附近的谱清掉（扣减）；
  3. 剩下的谱再做「谐波和」= Σ w_h·|X(h·f0)|，取最高分当第二个音；
  4. 要求第二个音跟第一个音不是谐波关系（f/g 接近整数或其倒数），
     否则丢弃 —— 不然单音会被误判成双音（谐波本身也会得高分）。

两个实测坑：
  * 不加权重的话，低频候选（70Hz 这种）谐波多、天然得分高 → 会瞎报 70Hz。
    所以给基频更高的权重 w_h = 1/sqrt(h)。
  * 候选网格只有半个 bin（11.7Hz）的精度 → 必须做抛物线插值，
    否则 220Hz 会检出 222.3Hz（19 cents 的误差）。
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _is_harmonic(f: float, g: float, tol: float = 0.08) -> bool:
    """f 和 g 是不是同一个音的谐波关系（含半频/倍频）。"""
    if f <= 0 or g <= 0:
        return False
    r = f / g
    if round(r) >= 1 and abs(r - round(r)) < tol:
        return True
    ir = g / f
    if round(ir) >= 1 and abs(ir - round(ir)) < tol:
        return True
    return False


class PolyPitchDetector:
    def __init__(self, sr: int = 48000, n_fft: int = 2048,
                 fmin: float = 70.0, fmax: float = 1400.0,
                 n_harm: int = 8, min_score: float = 0.10,
                 rel_threshold: float = 0.25, growth_lag: int = 12):
        self.sr = sr
        self.n = n_fft
        self.nbins = n_fft // 2 + 1
        self.win = np.hanning(n_fft)
        self.min_score = min_score
        self.rel_threshold = rel_threshold
        self.growth_lag = growth_lag          # 起音判据：跟多少块之前的谱比
        self.mag_hist: deque = deque(maxlen=growth_lag + 8)

        self.step = sr / n_fft / 2.0
        self.freqs = np.arange(fmin, fmax, self.step)
        h = np.arange(1, n_harm + 1, dtype=np.float64)
        self.harm_bins = np.clip(
            np.rint(np.outer(self.freqs, h) * n_fft / sr).astype(np.int64),
            0, self.nbins - 1,
        )
        self.weights = 1.0 / np.sqrt(h)
        self.buf = np.zeros(n_fft)

    def push(self, x: np.ndarray) -> None:
        h = x.shape[0]
        if h >= self.n:
            self.buf[:] = x[-self.n:]
        else:
            self.buf[:-h] = self.buf[h:]
            self.buf[-h:] = x
        # 每块都留一份幅度谱：起音判据要跟"若干块之前"比
        self.mag_hist.append(np.abs(np.fft.rfft(self.buf * self.win)))

    # ------------------------------------------------------------ 内部工具
    def _scores(self, work: np.ndarray) -> np.ndarray:
        return work[self.harm_bins] @ self.weights

    def _subtract(self, work: np.ndarray, f0: float) -> None:
        """把 f0 的 1..8 次谐波附近的谱清掉。"""
        for h in range(1, 9):
            b = int(round(h * f0 * self.n / self.sr))
            if 0 <= b < self.nbins:
                work[max(0, b - 2):min(self.nbins, b + 3)] = 0.0

    def _refine(self, mag: np.ndarray, f_guess: float) -> float:
        """在谐波幅度上做抛物线插值，把 11.7Hz 的网格精度提上来。"""
        b = int(round(f_guess * self.n / self.sr))
        if b <= 0 or b >= self.nbins - 1:
            return f_guess
        a, mid, c = mag[b - 1], mag[b], mag[b + 1]
        denom = a - 2.0 * mid + c
        if abs(denom) < 1e-12:
            return f_guess
        delta = 0.5 * (a - c) / denom
        delta = max(-1.0, min(1.0, delta))
        return float((b + delta) * self.sr / self.n)

    # ---------------------------------------------------------------- 主接口
    def detect_all(self, x: np.ndarray | None = None,
                   max_voices: int = 2, min_growth: float = 0.0) -> list[float]:
        """返回检测到的 f0 列表（按强度降序）。

        为什么要迭代而不是靠 YIN：双音时 YIN 给的是"组合周期"，
        实测 220+330 会报 110、220+277 会报 70 —— 完全不是任何一个音。
        所以这里自己从谱上找，每找到一轮就把它的谐波扣掉再找下一个。
        """
        if x is not None:
            self.push(x)
        if float(np.max(np.abs(self.buf))) < 1e-5 or not self.mag_hist:
            return []
        mag = self.mag_hist[-1]
        peak = float(mag.max()) + 1e-12
        work = mag / peak
        norm = mag / peak
        # 起音判据用的参照谱（growth_lag 块之前）
        ref = self.mag_hist[-1 - self.growth_lag] if len(self.mag_hist) > self.growth_lag else None

        found: list[float] = []
        first_score: float | None = None
        for _ in range(max_voices * 2):
            if len(found) >= max_voices:
                break
            score = self._scores(work)
            idx = int(np.argmax(score))
            s = float(score[idx])
            if first_score is None:
                if s < self.min_score:
                    break
                first_score = s
            elif s < first_score * self.rel_threshold:
                # 关键：用「相对第一音的分数」而不是绝对阈值。
                # 实测单音扣减后第二音只剩 0.01 倍（噪底），
                # 真双音是 0.39~0.71 倍 —— 0.25 这条线分得很干净。
                break
            # 起音判据：跟前一块（growth_lag 块之前）比，谐波能量必须在涨。
            # 这一条专门排掉「前一个音的尾音还在响」—— 它在衰减，growth < 1；
            # 真双音两个音都在 attack，growth 都很大。
            if ref is not None and min_growth > 0.0:
                b = self.harm_bins[idx]
                num = float(mag[b] @ self.weights)
                den = float(ref[b] @ self.weights) + 1e-12
                if num / den < min_growth:
                    self._subtract(work, float(self.freqs[idx]))
                    continue
            f = self._refine(norm, float(self.freqs[idx]))
            ok = all(not _is_harmonic(f, g) for g in found)
            self._subtract(work, f)          # 不管接不接受都要扣掉，否则会反复选到同一个
            if ok:
                found.append(f)
        return found
