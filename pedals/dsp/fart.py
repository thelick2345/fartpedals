"""放屁音色：真实屁声采样库（freesound 预览）+ 合成兜底。

采样库在 `voices/fart/`（bank.npz + meta.json），每个采样带一个 wetness 值
（由 时长/气泡感/标题 估出来）。弹一个音 → 按「干湿度」旋钮加权随机挑一个播放。

  * wetness 0（干）：短促清脆的屁
  * wetness 1（湿/拉稀）：拉长、带气泡咕噜的屁

旋钮只是改「加权」，所以每次仍然是随机的 —— 调到很干时会一直出干屁，
但具体哪一发是随机的。没有采样库时退回 `synth_fart` 合成。
"""
from __future__ import annotations

import json
import os

import numpy as np

_FART_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "voices", "fart")


def load_fart_bank(sr: int = 48000) -> list[tuple[np.ndarray, float]]:
    """加载真实屁声采样库，返回 [(data, wetness)]；没有就返回 []。"""
    npz_path = os.path.join(_FART_DIR, "bank.npz")
    meta_path = os.path.join(_FART_DIR, "meta.json")
    if not (os.path.isfile(npz_path) and os.path.isfile(meta_path)):
        return []
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        npz = np.load(npz_path)
        out: list[tuple[np.ndarray, float]] = []
        for m in meta.get("samples", []):
            key = m["key"]
            if key in npz:
                out.append((np.asarray(npz[key], dtype=np.float64),
                            float(m.get("wetness", 0.5))))
        return out
    except Exception:  # noqa: BLE001
        return []


def pick_fart(bank: list[tuple[np.ndarray, float]], wetness: float,
              rng: np.random.Generator) -> np.ndarray | None:
    """按干湿度加权随机挑一个屁声（高斯核：离目标湿度越近权重越大）。"""
    if not bank:
        return None
    w = np.array([b[1] for b in bank], dtype=np.float64)
    sigma = 0.28
    wt = np.exp(-((float(wetness) - w) / sigma) ** 2)
    s = wt.sum()
    if not np.isfinite(s) or s <= 0:
        wt = np.ones_like(w) / len(bank)
    else:
        wt = wt / s
    i = int(rng.choice(len(bank), p=wt))
    return bank[i][0]


def synth_fart(sr: int, wetness: float, rng: np.random.Generator) -> np.ndarray:
    """合成一个屁声。返回 float64 一维数组（已归一化到峰值 0.9）。

    wetness: 0.0 = 干，1.0 = 湿（拉稀）。
    rng:     随机源，每次调用会前进 → 每个屁都不一样。
    """
    wet = float(np.clip(wetness, 0.0, 1.0))

    # 时长：干 ~60ms，湿 ~500ms（带随机）
    dur = 0.06 + 0.50 * wet * rng.uniform(0.7, 1.4)
    n = max(int(dur * sr), int(0.03 * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # 共振频率：干 ~290Hz（清脆"噗"），湿 ~100Hz（低沉"咕"）
    f = (290.0 - 190.0 * wet) * rng.uniform(0.85, 1.15)

    # 低频音调（基频 + 两个谐波 → 屁的"体感"）
    p1 = rng.uniform(0.0, 2.0 * np.pi)
    p2 = rng.uniform(0.0, 2.0 * np.pi)
    tone = (np.sin(2.0 * np.pi * f * t + p1)
            + 0.5 * np.sin(2.0 * np.pi * 2.0 * f * t + p2)
            + 0.25 * np.sin(2.0 * np.pi * 3.0 * f * t))

    # 气流噪声（低通，用滑动平均近似）
    noise = rng.standard_normal(n)
    klen = max(4, int(0.004 * sr))
    hiss = np.convolve(noise, np.ones(klen) / klen, mode="same")

    # 混合：干 = 噪声（气声）主导，湿 = 音调（泡声）主导
    tone_amt = 0.30 + 0.45 * wet
    y = tone_amt * tone + (1.0 - tone_amt) * hiss * 1.6

    # 包络：快起音 + 指数衰减（湿衰减慢 → 拖长）
    attack = max(1, int(0.008 * sr))
    env = np.ones(n)
    env[:attack] = np.linspace(0.0, 1.0, attack)
    tau = 0.02 + 0.30 * wet
    env[attack:] = np.exp(-np.arange(n - attack, dtype=np.float64) / (sr * tau))
    y *= env

    # 湿的"气泡/拉稀"：低频颤音 + 断续"啵啵"
    if wet > 0.12:
        lfo = 14.0 + rng.uniform(0.0, 12.0)
        trem = 1.0 + 0.8 * wet * np.sin(2.0 * np.pi * lfo * t + rng.uniform(0.0, 6.0))
        y *= trem
        if wet > 0.4:
            g = np.sin(2.0 * np.pi * (6.0 + rng.uniform(0.0, 8.0)) * t + rng.uniform(0.0, 6.0))
            y *= np.clip(g * 1.5, 0.0, 1.0)   # 半波整流 → 断续气泡

    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float64)
