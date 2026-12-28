"""合成一段"电吉他"测试信号，不插琴也能听效果。"""
from __future__ import annotations

import numpy as np

SR = 48000

# 一句「はちみー はちみー はちみー / はちみーをなめると」气质的短句（MIDI 音高）
# 用半音阶附近的一些音，方便你直接听出 autotune 有没有把音拽准
MELODY: list[tuple[float, float]] = [
    (57.0, 0.30), (57.0, 0.30), (57.0, 0.30), (60.0, 0.28), (62.0, 0.28),
    (64.0, 0.55),                       # はちみーをなめると
    (64.0, 0.28), (62.0, 0.28), (60.0, 0.28), (57.0, 0.28), (60.0, 0.55),
    (62.0, 0.30), (64.0, 0.30), (67.0, 0.30), (69.0, 0.70),
    (69.0, 0.26), (67.0, 0.26), (64.0, 0.26), (62.0, 0.26), (60.0, 0.26),
    (57.0, 0.90),
]


def midi_to_freq(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def guitar_note(freq: float, dur: float, sr: int = SR, amp: float = 0.45,
                detune_cents: float = 0.0, vibrato: float = 0.0) -> np.ndarray:
    """模拟 clean 电吉他单音：谐波衰减 + 拨弦起音 + 指数衰减 + 轻微颤音。"""
    n = max(int(dur * sr), 64)
    t = np.arange(n) / sr
    f = freq * 2.0 ** (detune_cents / 1200.0)
    if vibrato > 0.0:
        f_t = f * (1.0 + vibrato * 0.004 * np.sin(2 * np.pi * 5.3 * t))
        phase = 2 * np.pi * np.cumsum(f_t) / sr
    else:
        phase = 2 * np.pi * f * t

    y = np.zeros(n)
    for h in range(1, 14):
        if f * h > sr / 2.2:
            break
        y += (1.0 / h ** 1.15) * np.sin(h * phase + 0.3 * h)
    # 拨弦瞬态
    click = np.random.default_rng(7).normal(0, 1, n) * np.exp(-t / 0.004)
    y += 0.06 * click

    attack = np.minimum(1.0, t / 0.006)
    decay = np.exp(-t / (0.45 + 0.9 * dur))
    rel = np.minimum(1.0, (n - np.arange(n)) / (0.02 * sr))
    return amp * y * attack * decay * rel


def demo_signal(sr: int = SR, detune: float = 0.0) -> np.ndarray:
    """把 MELODY 拼成一条 mono 信号。detune 让每个音故意偏几十 cent 以测试 autotune。"""
    total = int(sum(d for _, d in MELODY) * sr) + sr // 4
    y = np.zeros(total)
    rng = np.random.default_rng(1234)
    pos = 0
    for midi, dur in MELODY:
        f = midi_to_freq(midi)
        off = detune * rng.uniform(-1.0, 1.0) if detune else 0.0
        note = guitar_note(f, dur, sr, amp=0.115, detune_cents=off, vibrato=0.8)
        end = min(pos + len(note), total)
        y[pos:end] += note[:end - pos]
        pos += int(dur * sr)
    return y


if __name__ == "__main__":
    from .wavio import write_wav

    sig = demo_signal()
    write_wav("out/demo_dry.wav", sig, SR)
    print(f"wrote out/demo_dry.wav  ({len(sig)/SR:.1f}s)")
