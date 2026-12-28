"""极简 WAV 读写（只依赖标准库 wave + numpy）。"""
from __future__ import annotations

import wave

import numpy as np


def write_wav(path: str, x: np.ndarray, sr: int = 48000, mono: bool = False) -> None:
    """把 float 数组写成 16-bit PCM wav。x: (n,) 或 (n, ch)。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if mono and x.shape[1] > 1:
        x = x.mean(axis=1, keepdims=True)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """读 wav，返回 (float64 数组 (n, ch), sr)。"""
    with wave.open(path, "rb") as w:
        nch = w.getnchannels()
        width = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    if width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        a = v.astype(np.float64) / 8388608.0
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        a = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 128.0 - 1.0
    a = a.reshape(-1, nch)
    return a, sr
