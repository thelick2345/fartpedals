"""采样播放器：把真人音节按吉他音高「变调播放」。

和 vocoder 的区别：这里是纯粹的重采样（resample），**不引入任何相位伪影**，
所以声音就是真人录音本身，只是音高跟着吉他走 —— 这是"真实音源"不假的关键。

两个关键行为（都是用户实测反馈后加的）：

  * **loop 循环**：采样只有 0.3 秒，但吉他可以延音好几秒。
    所以每个音节带 loop_start/loop_end（元音稳态段，接缝已做交叉淡化），
    播到 loop_end 就回绕到 loop_start —— 延音多长就唱多长。
  * **release 释放**：吉他一停（Engine 判定没信号就调 stop_all），
    声部按 release_coef 指数淡出。不加这个的话，松手后还要响 2 秒多。

八度折叠：吉他低音区（82Hz）比女声基频（220Hz）低得多，直接算变调比会得到
0.37 这种数字 -> 采样被拉长三倍、听着很怪。所以把比值折回 [0.55, 2.05]，
必要时整体乘 2 的幂（音程关系不变，只是整体高/低八度）。
"""
from __future__ import annotations

import numpy as np


class _Voice:
    __slots__ = ("data", "pos", "ratio", "gain", "amp", "attack_left",
                 "releasing", "loop_start", "loop_end")

    def __init__(self, data: np.ndarray, ratio: float, amp: float, attack: int,
                 loop_start: int = 0, loop_end: int = 0, start: float = 0.0):
        self.data = data
        self.pos = float(start)
        self.ratio = float(ratio)
        self.gain = 1.0
        self.amp = float(amp)
        self.attack_left = int(attack)
        self.releasing = False
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)


class SamplePlayer:
    def __init__(self, sr: int = 48000, max_voices: int = 6,
                 release_coef: float = 0.78, attack_ms: float = 4.0):
        self.sr = sr
        self.max_voices = max_voices
        self.release_coef = release_coef      # 每块的幅度衰减（0.78 ≈ 20ms 时间常数）
        self.attack = max(1, int(attack_ms / 1000.0 * sr))
        self.voices: list[_Voice] = []

    # ------------------------------------------------------------ 触发
    def trigger(self, data: np.ndarray, ratio: float, amp: float = 1.0,
                loop_start: int = 0, loop_end: int = 0,
                release_others: bool = True, start: float = 0.0) -> _Voice:
        """触发一个声部，返回它（方便之后单独跟音高）。

        release_others=False 用于双音：第二个音不能把第一个音释放掉。
        start 是初始播放位置：TTS 音节的辅音送气段（ha 的 h、chi 的 ch）很长
        且几乎听不见，快弹时占掉大半个音 —— 从 start 起播可以跳过它。
        """
        if release_others:
            for v in self.voices:            # 旧声部进 release，避免硬切咔哒
                v.releasing = True
        v = _Voice(data, ratio, amp, self.attack, loop_start, loop_end, start)
        self.voices.append(v)
        while len(self.voices) > self.max_voices:
            self.voices.pop(0)
        return v

    def set_ratio(self, ratio: float) -> None:
        """跟随音高（推弦 / 颤音 / 滑音）时更新播放速度。"""
        for v in self.voices:
            if not v.releasing:
                v.ratio = float(ratio)

    def stop_all(self) -> None:
        for v in self.voices:
            v.releasing = True

    @property
    def busy(self) -> bool:
        return any(not v.releasing for v in self.voices)

    @property
    def n_active(self) -> int:
        return sum(1 for v in self.voices if not v.releasing)

    # ------------------------------------------------------------ 播放
    def process(self, n: int) -> np.ndarray:
        out = np.zeros(n)
        if not self.voices:
            return out
        alive: list[_Voice] = []
        ar = np.arange(n, dtype=np.float64)
        for v in self.voices:
            m = len(v.data)
            if m < 4:
                continue
            idx = v.pos + ar * v.ratio

            if v.loop_end > v.loop_start + 8:
                # 回绕：超过 loop_end 的部分折回 loop 区（可以绕多圈）
                over = idx >= v.loop_end
                if over.any():
                    loop_len = float(v.loop_end - v.loop_start)
                    idx = np.where(over, v.loop_start + np.mod(idx - v.loop_end, loop_len), idx)
                k = n
            else:
                k = int(np.searchsorted(idx, m - 1, side="left"))
                if k <= 0:
                    if v.releasing:
                        continue
                    alive.append(v)
                    continue
                idx = idx[:k]

            i0 = np.clip(idx.astype(np.int64), 0, m - 2)
            frac = idx - i0
            s = v.data[i0] * (1.0 - frac) + v.data[i0 + 1] * frac

            env = np.ones(k)
            if v.attack_left > 0:
                a = min(k, v.attack_left)
                env[:a] = np.linspace(0.0, 1.0, a, endpoint=False)
                v.attack_left -= a
            if v.releasing:
                v.gain *= self.release_coef
                env *= v.gain
                if v.gain < 0.002:
                    continue
            out[:k] += s * env * v.amp
            v.pos = float(idx[k - 1]) + v.ratio
            alive.append(v)
        self.voices = alive
        return out


def pitch_ratio_for(target_f0: float, base_f0: float,
                    octave_fold: bool = True,
                    lo: float = 0.55, hi: float = 2.05) -> float:
    """吉他音高 / 采样固有音高 = 播放速度倍率；必要时折回合适区间。"""
    if base_f0 <= 0 or target_f0 <= 0:
        return 1.0
    r = target_f0 / base_f0
    if octave_fold:
        while r < lo:
            r *= 2.0
        while r > hi:
            r /= 2.0
    return float(max(0.2, min(4.0, r)))
