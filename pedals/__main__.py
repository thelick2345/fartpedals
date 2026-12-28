"""主入口：启动实时音频 + 浏览器控制面板。

    python -m pedals                    # 自动挑设备（优先 Scarlett/QC）
    python -m pedals --list-devices
    python -m pedals --in-dev 2 --out-dev 2 --channel 0 --port 8765
    python -m pedals --no-live          # 只开面板，不连声卡（调参/离线用）
"""
from __future__ import annotations

import argparse
import sys
import time
import webbrowser

from .audio import LiveRig, guess_devices, list_devices
from .params import ParamStore
from .presets import DEFAULT_PRESET, preset_params
from .server import AppState, Server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pedals", description="はちみー Pedal · 电吉他变声效果器")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--in-dev", type=int, default=None, help="输入设备编号")
    ap.add_argument("--out-dev", type=int, default=None, help="输出设备编号")
    ap.add_argument("--channel", type=int, default=0, help="输入通道（0 = 第 1 路）")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--n-fft", dest="n_fft", type=int, default=512)
    ap.add_argument("--low-latency", action="store_true",
                    help="等价于 --block 128 --n-fft 512（现在这就是默认值，保留兼容）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--preset", default=DEFAULT_PRESET)
    ap.add_argument("--no-live", action="store_true", help="不打开音频流")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args(argv)

    if args.low_latency:
        args.block, args.n_fft = 128, 512
    if args.n_fft != 4 * args.block:
        ap.error("必须 n_fft == 4 * block（OLA 归一化依赖这个比例）")
    if args.n_fft > 1024:
        ap.error("n_fft 最大 1024（更大的窗口相位锁不稳，音高会跑偏）")

    if args.list_devices:
        g_in, g_out = guess_devices()
        for d in list_devices():
            mark = []
            if d["index"] == g_in:
                mark.append("← 推荐输入")
            if d["index"] == g_out:
                mark.append("← 推荐输出")
            print(f"{d['index']:>3}  {d['name'][:44]:44s} "
                  f"in={d['in_ch']} out={d['out_ch']} sr={d['sr']} {' '.join(mark)}")
        return 0

    store = ParamStore(preset_params(args.preset))
    rig = LiveRig(store, sr=args.sr, block=args.block, n_fft=args.n_fft,
                  input_channel=args.channel)
    app = AppState(store, rig)
    srv = Server(app, port=args.port)
    srv.start_background()

    url = f"http://127.0.0.1:{args.port}/"
    print(f"\n  控制面板: {url}")

    if not args.no_live:
        try:
            info = rig.start(in_dev=args.in_dev, out_dev=args.out_dev, input_channel=args.channel)
            rig._in_dev = info["in_dev"]
            rig._out_dev = info["out_dev"]
            print(f"  已连接: 输入 #{info['in_dev']} ({info['in_ch']}ch)  "
                  f"输出 #{info['out_dev']} ({info['out_ch']}ch)  @ {info['sr']} Hz")
            eng_lat = rig.engine.latency_for(store.snapshot())
            print(f"  缓冲 {info['block']} 采样 = {info['latency_ms']:.1f} ms, "
                  f"引擎延迟 {1000.0 * eng_lat / rig.sr:.1f} ms "
                  f"(sampler 模式是 0，vocoder 模式 16ms)")
        except Exception as exc:  # noqa: BLE001
            print(f"  ✗ 音频流没起来: {exc}")
            print("    检查是否被别的 app 占用声卡，或用 --no-live 先看面板。")
    else:
        print("  (--no-live：没有打开音频流)")
    print(f"  预设: {args.preset}    Ctrl+C 退出\n")

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass

    try:
        while True:
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("\n  收工。")
    finally:
        rig.stop()
        srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
