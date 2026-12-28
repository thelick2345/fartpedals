"""本地 HTTP 服务：给浏览器控制面板提供 API + 静态文件。"""
from __future__ import annotations

import json
import mimetypes
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .audio import list_devices
from .params import GROUPS, PARAM_SPECS, SPECS, ParamStore
from .presets import DEFAULT_PRESET, PRESET_MAP, preset_list, preset_params

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
USER_PRESET_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "user_presets.json"
)


class AppState:
    def __init__(self, store: ParamStore, rig):
        self.store = store
        self.rig = rig
        self.preset = DEFAULT_PRESET
        self.user_presets: dict[str, dict] = self._load_user_presets()

    # -- 自定义预设持久化 --
    @staticmethod
    def _load_user_presets() -> dict[str, dict]:
        try:
            with open(USER_PRESET_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _save_user_presets(self) -> None:
        try:
            with open(USER_PRESET_FILE, "w", encoding="utf-8") as f:
                json.dump(self.user_presets, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    # -- 视图 --
    def state_payload(self) -> dict:
        rig = self.rig
        return dict(
            params=self.store.snapshot(),
            specs=PARAM_SPECS,
            groups=GROUPS,
            presets=preset_list() + [
                dict(name=n, label=v.get("label", n), blurb=v.get("blurb", "自定义预设"),
                     user=True)
                for n, v in self.user_presets.items()
            ],
            preset=self.preset,
            devices=list_devices(),
            rig=self._rig_info(),
            telemetry=rig.telemetry() if rig else {},
        )

    def _rig_info(self) -> dict:
        rig = self.rig
        if rig is None:
            return {}
        return dict(
            running=rig.running,
            sr=rig.sr,
            block=rig.block,
            n_fft=rig.n_fft,
            input_channel=rig.input_channel,
            stream_in=getattr(rig, "_in_dev", None),
            stream_out=getattr(rig, "_out_dev", None),
            latency_ms=1000.0 * rig.engine.latency_for(self.store.snapshot()) / rig.sr,
        )

    # -- 动作 --
    def apply_preset(self, name: str) -> dict:
        if name in PRESET_MAP:
            vals = preset_params(name)
        elif name in self.user_presets:
            vals = self.user_presets[name]["params"]
        else:
            raise KeyError(f"未知预设 {name}")
        self.store.update(vals)
        self.preset = name
        return self.store.snapshot()

    def save_user_preset(self, name: str, label: str | None = None) -> str:
        safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_ ").strip().replace(" ", "_")
        if not safe:
            raise ValueError("预设名不能为空")
        self.user_presets[safe] = dict(
            label=label or name, params=self.store.snapshot()
        )
        self._save_user_presets()
        return safe


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HakimiPedal/0.1"

    # ------------------------------------------------------------- 基础工具
    def log_message(self, fmt, *args):  # 静音
        pass

    @property
    def app(self) -> AppState:
        return self.server.app  # type: ignore[attr-defined]

    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", code)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            return {}

    # ------------------------------------------------------------------ GET
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/state":
            return self._json(self.app.state_payload())
        if path == "/api/telemetry":
            return self._json(self.app.rig.telemetry() if self.app.rig else {})
        if path in ("/", "/index.html"):
            return self._static("index.html")
        return self._static(path.lstrip("/"))

    def _static(self, rel: str) -> None:
        if ".." in rel or rel.startswith("/"):
            return self._json({"error": "bad path"}, 400)
        full = os.path.join(WEB_DIR, rel)
        if not os.path.isfile(full):
            return self._json({"error": f"not found: {rel}"}, 404)
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        with open(full, "rb") as f:
            self._send(f.read(), ctype)

    # ----------------------------------------------------------------- POST
    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        body = self._read_json()
        try:
            if path == "/api/param":
                if "params" in body:
                    applied = self.app.store.update(body["params"])
                else:
                    applied = {body["key"]: self.app.store.set(body["key"], body["value"])}
                return self._json(dict(ok=True, params=applied))
            if path == "/api/preset":
                return self._json(dict(ok=True, params=self.app.apply_preset(body["name"]),
                                       preset=body["name"]))
            if path == "/api/preset/save":
                name = self.app.save_user_preset(body["name"], body.get("label"))
                return self._json(dict(ok=True, name=name))
            if path == "/api/reset":
                self.app.store.update(preset_params(DEFAULT_PRESET))
                self.app.preset = DEFAULT_PRESET
                return self._json(dict(ok=True, params=self.app.store.snapshot()))
            if path == "/api/record":
                rig = self.app.rig
                if rig is None:
                    return self._json({"ok": False, "error": "no rig"}, 400)
                if body.get("action") == "start":
                    p = rig.start_record(body.get("path"))
                    return self._json(dict(ok=True, recording=True, path=p))
                info = rig.stop_record()
                return self._json(dict(ok=True, recording=False, **info))
            if path == "/api/devices":
                rig = self.app.rig
                if rig is None:
                    return self._json({"ok": False, "error": "no rig"}, 400)
                info = rig.start(
                    in_dev=body.get("in_dev"),
                    out_dev=body.get("out_dev"),
                    sr=body.get("sr"),
                    input_channel=body.get("input_channel"),
                )
                rig._in_dev = info["in_dev"]      # 记录，方便面板回显
                rig._out_dev = info["out_dev"]
                return self._json(dict(ok=True, rig=info))
            return self._json({"error": f"unknown endpoint {path}"}, 404)
        except (KeyError, ValueError) as exc:
            return self._json({"ok": False, "error": str(exc)}, 400)


class Server:
    def __init__(self, app: AppState, host: str = "127.0.0.1", port: int = 8765):
        self.app = app
        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.app = app            # type: ignore[attr-defined]
        self.httpd.daemon_threads = True
        self.port = port

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def start_background(self) -> threading.Thread:
        t = threading.Thread(target=self.serve_forever, daemon=True)
        t.start()
        return t

    def shutdown(self) -> None:
        self.httpd.shutdown()
