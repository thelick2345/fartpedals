"""离线渲染：把预设跑在一段音频上，输出 wav 给你听。

用法:
    python -m pedals.render --list
    python -m pedals.render --preset hakimi --demo
    python -m pedals.render --preset miku --in take.wav --out out/miku.wav
    python -m pedals.render --all --demo
    python -m pedals.render --preset hakimi --demo --param pitch_semitones=12 --param crush_amount=0.3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from .demo import SR, demo_signal
from .engine import Engine, process_offline
from .params import SPECS, coerce
from .presets import DEFAULT_PRESET, PRESET_MAP, preset_list, preset_params
from .wavio import read_wav, write_wav

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


def _resample_to(sig: np.ndarray, sr_from: int, sr_to: int = SR) -> np.ndarray:
    if sr_from == sr_to:
        return sig
    n_out = int(round(len(sig) * sr_to / sr_from))
    x_old = np.linspace(0.0, 1.0, len(sig), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, sig)


def load_input(path: str) -> np.ndarray:
    data, sr = read_wav(path)
    mono = data.mean(axis=1)
    mono = _resample_to(mono, sr)
    peak = float(np.max(np.abs(mono))) or 1.0
    return mono / peak * 0.7          # 归一化到 -3dB 左右，模拟正常输入电平


def render_one(name: str, sig: np.ndarray, overrides: dict, out_path: str) -> dict:
    params = preset_params(name)
    params.update(overrides)
    eng = Engine(SR, 256)
    out = process_offline(eng, sig, params)
    write_wav(out_path, np.clip(out, -1, 1), SR)
    rms = float(np.sqrt(np.mean(out ** 2)))
    peak = float(np.max(np.abs(out)))
    # 谱质心：判断"变亮了还是变暗了"
    seg = out[len(out) // 3: len(out) // 3 + 32768]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / SR)
    centroid = float(np.sum(spec * freqs) / max(np.sum(spec), 1e-9))
    return dict(peak=peak, rms=rms, centroid=centroid, f0=eng._last_f0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="离线渲染预设到 wav")
    ap.add_argument("--preset", default=DEFAULT_PRESET)
    ap.add_argument("--all", action="store_true", help="渲染全部预设")
    ap.add_argument("--list", action="store_true", help="列出预设")
    ap.add_argument("--demo", action="store_true", help="用内置合成吉他 demo 当输入")
    ap.add_argument("--in", dest="inp", default=None, help="输入 wav 文件")
    ap.add_argument("--out", default=None)
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)

    if args.list:
        for p in preset_list():
            print(f"{p['name']:12s} {p['label']}  — {p['blurb']}")
        return 0

    os.makedirs(OUT_DIR, exist_ok=True)

    overrides: dict = {}
    for kv in args.param:
        if "=" not in kv:
            ap.error(f"--param 需要 KEY=VALUE，收到 {kv!r}")
        k, v = kv.split("=", 1)
        if k not in SPECS:
            ap.error(f"未知参数 {k!r}；可用: {', '.join(sorted(SPECS))}")
        overrides[k] = coerce(k, v)

    if args.inp:
        sig = load_input(args.inp)
        src_desc = args.inp
    else:
        sig = demo_signal()
        src_desc = "内置 demo"

    names = [p["name"] for p in PRESET_MAP.values()] if args.all else [args.preset]
    for name in names:
        if name not in PRESET_MAP:
            ap.error(f"未知预设 {name!r}；用 --list 查看")
        out_path = args.out if (args.out and not args.all) else os.path.join(OUT_DIR, f"{name}.wav")
        stats = render_one(name, sig, overrides, out_path)
        print(
            f"{name:12s} -> {out_path}  "
            f"peak={stats['peak']:.3f} rms={stats['rms']:.3f} "
            f"centroid={stats['centroid']:.0f}Hz "
            f"(输入: {src_desc} {len(sig)/SR:.1f}s)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
