"""实时音频：把 Engine 挂到 sounddevice（PortAudio）的流上。"""
from __future__ import annotations

import os
import queue
import threading
import time
import wave

import numpy as np
import sounddevice as sd

from .engine import Engine

# 用户这台机器上要优先认的设备名（Scarlett 2i2 4th Gen = 现在的默认输出）
PREFERRED_HINTS = ("scarlett", "focusrite", "quad cortex", "neural dsp", "2i2")


def list_devices() -> list[dict]:
    out: list[dict] = []
    for i, d in enumerate(sd.query_devices()):
        out.append(dict(
            index=i,
            name=d["name"],
            in_ch=int(d["max_input_channels"]),
            out_ch=int(d["max_output_channels"]),
            sr=int(round(d["default_samplerate"])),
            api=sd.query_hostapis(d["hostapi"])["name"],
        ))
    return out


def guess_devices() -> tuple[int | None, int | None]:
    """挑一个合理的输入/输出设备：优先名字匹配 PREFERRED_HINTS 的。"""
    devs = list_devices()
    in_dev = out_dev = None
    for d in devs:
        low = d["name"].lower()
        if any(h in low for h in PREFERRED_HINTS):
            if in_dev is None and d["in_ch"] > 0:
                in_dev = d["index"]
            if out_dev is None and d["out_ch"] > 0:
                out_dev = d["index"]
    if in_dev is None:
        try:
            in_dev = sd.default.device[0]
        except Exception:  # noqa: BLE001
            in_dev = None
    if out_dev is None:
        try:
            out_dev = sd.default.device[1]
        except Exception:  # noqa: BLE001
            out_dev = None
    return in_dev, out_dev


class LiveRig:
    """一个实时效果器实例：音频流 + 引擎 + 参数快照。"""

    def __init__(self, store, sr: int = 48000, block: int = 256, n_fft: int = 1024,
                 input_channel: int = 0):
        self.store = store
        self.sr = sr
        self.block = block
        self.n_fft = n_fft
        self.input_channel = input_channel
        self.engine = Engine(sr, block, n_fft)
        self.stream: sd.Stream | None = None
        self.running = False
        self._live_params = self.store.snapshot()   # 音频线程只读这个引用，不加锁
        self._stop_ctl = threading.Event()
        self._ctl_thread: threading.Thread | None = None
        self.xruns = 0
        self.cpu_load = 0.0
        self._last_status: str = ""
        self.input_peak = 0.0
        self.output_peak = 0.0
        # ---- 录音（把效果器输出写成 wav，直接拖进 Logic）----
        self._rec_q: queue.Queue | None = None
        self._rec_thread: threading.Thread | None = None
        self._rec_path: str | None = None
        self._rec_frames = 0

    # ------------------------------------------------------------ 参数搬运
    def _control_loop(self) -> None:
        """每 20ms 把 ParamStore 的快照搬给音频线程（避免在回调里拿锁）。"""
        while not self._stop_ctl.wait(0.02):
            try:
                self._live_params = self.store.snapshot()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ 音频回调
    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        if status:
            self._last_status = str(status)
            if getattr(status, "input_overflow", False) or getattr(status, "output_underflow", False):
                self.xruns += 1
        t0 = time.perf_counter()
        try:
            ch = self.input_channel
            if indata.shape[1] <= ch:
                ch = 0
            x = indata[:, ch].astype(np.float64, copy=True)
            if x.shape[0] != self.block:
                outdata[:] = 0.0
                return
            self.input_peak = float(np.max(np.abs(x))) if x.size else 0.0
            y = self.engine.process_block(x, self._live_params)
            self.output_peak = float(np.max(np.abs(y))) if y.size else 0.0
            y32 = y.astype(np.float32)
            n_out = outdata.shape[1]
            if n_out >= 1:
                outdata[:, 0] = y32
            if n_out >= 2:
                outdata[:, 1] = y32
            for c in range(2, n_out):
                outdata[:, c] = 0.0
            # 录音：丢给写线程，回调里不做文件 IO（会卡出 xrun）
            q = self._rec_q
            if q is not None:
                try:
                    q.put_nowait(y32)
                except queue.Full:
                    pass
        except Exception as exc:  # noqa: BLE001
            self._last_status = f"callback error: {exc!r}"
            outdata[:] = 0.0
        finally:
            dt = time.perf_counter() - t0
            budget = frames / self.sr if frames else 0.0
            if budget > 0:
                self.cpu_load = 0.9 * self.cpu_load + 0.1 * (dt / budget)

    # ------------------------------------------------------------- 生命周期
    def start(self, in_dev: int | None = None, out_dev: int | None = None,
              sr: int | None = None, input_channel: int | None = None) -> dict:
        self.stop()
        if input_channel is not None:
            self.input_channel = int(input_channel)
        if sr is not None and sr != self.sr:
            self.sr = int(sr)
            self.engine = Engine(self.sr, self.block, self.n_fft)
        if in_dev is None or out_dev is None:
            g_in, g_out = guess_devices()
            in_dev = in_dev if in_dev is not None else g_in
            out_dev = out_dev if out_dev is not None else g_out

        dev_info_in = sd.query_devices(in_dev)
        in_ch = max(1, min(int(dev_info_in["max_input_channels"]), 4))
        dev_info_out = sd.query_devices(out_dev)
        out_ch = max(1, min(int(dev_info_out["max_output_channels"]), 2))

        self.stream = sd.Stream(
            device=(in_dev, out_dev),
            samplerate=self.sr,
            blocksize=self.block,
            channels=(in_ch, out_ch),
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self.stream.start()
        self.running = True
        self._stop_ctl.clear()
        self._ctl_thread = threading.Thread(target=self._control_loop, daemon=True)
        self._ctl_thread.start()
        return dict(in_dev=in_dev, out_dev=out_dev, sr=self.sr, block=self.block,
                    in_ch=in_ch, out_ch=out_ch,
                    latency_ms=1000.0 * self.block / self.sr)

    def stop(self) -> None:
        self._stop_ctl.set()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None
        self.running = False
        self.stop_record()

    # ------------------------------------------------------------ 录音
    def start_record(self, path: str | None = None) -> str:
        """把效果器的输出写成一个 wav（单声道 16-bit 48k）。"""
        if self._rec_q is not None:
            return self._rec_path or ""
        if path is None:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            outdir = os.path.join(root, "out")
            os.makedirs(outdir, exist_ok=True)
            path = os.path.join(outdir, time.strftime("rec-%Y%m%d-%H%M%S.wav"))
        q: queue.Queue = queue.Queue(maxsize=600)
        self._rec_q = q
        self._rec_path = path
        self._rec_frames = 0

        def writer() -> None:
            n = 0
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(self.sr)
                while True:
                    item = q.get()
                    if item is None:
                        break
                    pcm = (np.clip(item, -1.0, 1.0) * 32767.0).astype("<i2")
                    w.writeframes(pcm.tobytes())
                    n += len(item)
            self._rec_frames = n

        self._rec_thread = threading.Thread(target=writer, daemon=True)
        self._rec_thread.start()
        return path

    def stop_record(self) -> dict:
        q, path, th = self._rec_q, self._rec_path, self._rec_thread
        self._rec_q = None
        if q is not None:
            try:
                q.put_nowait(None)
            except queue.Full:
                # 队列满了就直接丢标记（较少见）
                pass
        if th is not None:
            th.join(timeout=2.0)
        self._rec_thread = None
        self._rec_path = None
        return dict(path=path, seconds=self._rec_frames / self.sr if self.sr else 0.0,
                    frames=self._rec_frames)

    # ------------------------------------------------------------ 遥测/状态
    def telemetry(self) -> dict:
        t = self.engine.telemetry()
        io_ms = 0.0
        if self.stream is not None:
            try:
                io_ms = float(sum(self.stream.latency)) * 1000.0
            except Exception:  # noqa: BLE001
                io_ms = 0.0
        t.update(
            running=self.running,
            cpu=self.cpu_load,
            xruns=self.xruns,
            in_peak=self.input_peak,
            out_peak=self.output_peak,
            status=self._last_status,
            sr=self.sr,
            block=self.block,
            input_channel=self.input_channel,
            io_latency_ms=io_ms,
            total_latency_ms=io_ms + float(t.get("latency_ms", 0.0)),
            recording=self._rec_q is not None,
            record_path=self._rec_path or "",
        )
        return t
