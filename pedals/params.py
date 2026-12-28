"""参数定义 + 线程安全参数存储。

参数值都是 float（enum 用字符串）。UI 通过 SPECS 自动生成旋钮，所以新增一个参数
只要在 PARAM_SPECS 里加一行，面板会自己长出新旋钮。
"""
from __future__ import annotations

import threading
from typing import Any

from .voices import VOICE_SET_NAMES

# --------------------------------------------------------------------------
# 参数表
# --------------------------------------------------------------------------
# kind: "knob" 旋钮 | "switch" 开关 | "enum" 选项
PARAM_SPECS: list[dict[str, Any]] = [
    # ---- 主控 ----
    dict(key="bypass", label="直通(Bypass)", kind="switch", default=False, group="main",
         hint="关掉所有处理，直接听原声"),
    dict(key="source", label="音源模式", kind="enum", options=["sampler", "vocoder", "fart"],
         default="sampler", group="main",
         hint="sampler = 真实人声采样 / vocoder = 纯 DSP 变声 / fart = 放屁（随机+干湿度）"),
    dict(key="output_db", label="输出音量", kind="knob", min=-24.0, max=12.0, step=0.5,
         default=0.0, unit="dB", group="main"),

    # ---- 真实人声音源（sampler）----
    dict(key="voice_set", label="人声音源", kind="enum", options=VOICE_SET_NAMES,
         default="hakimi_jp", group="source",
         hint="真人录音的音节库（macOS say 的真实女声）"),
    dict(key="sampler_gain_db", label="人声音量", kind="knob", min=-24.0, max=12.0,
         step=0.5, default=0.0, unit="dB", group="source"),
    dict(key="sampler_dry_mix", label="吉他原声余量", kind="knob", min=0.0, max=1.0,
         step=0.01, default=0.10, unit="", group="source",
         hint="推大一点会听到“人声 + 吉他”合唱，而不是纯人声"),
    dict(key="sampler_advance", label="自动翻词", kind="switch", default=True,
         group="source", hint="每弹一个音前进到下一个音节 → 弹旋律就能唱完整句"),
    dict(key="sampler_poly", label="双音识别", kind="switch", default=True,
         group="source", hint="弹双音时出两个声部（谐波求和找第二个音）"),

    # ---- 放屁（fart）----
    dict(key="fart_wetness", label="干湿度", kind="knob", min=0.0, max=1.0, step=0.01,
         default=0.25, unit="", group="fart",
         hint="0 = 干（短促清脆的噗），1 = 湿/拉稀（拉长的咕噜咕噜带气泡）"),
    dict(key="fart_gain_db", label="屁声音量", kind="knob", min=-24.0, max=12.0, step=0.5,
         default=0.0, unit="dB", group="fart"),
    dict(key="fart_pitch_follow", label="音高跟随", kind="knob", min=0.0, max=1.0, step=0.01,
         default=0.25, unit="", group="fart",
         hint="0 = 不变调（纯随机屁），1 = 完全跟吉他音高（高音更尖）；默认 0.25 只跟一点点"),

    # ---- 变声：音高 ----
    dict(key="pitch_semitones", label="音高", kind="knob", min=-12.0, max=24.0, step=0.5,
         default=10.0, unit="半音", group="pitch",
         hint="上移把吉他推到人声/幼声频区。+12 = 高八度"),
    dict(key="formant_ratio", label="共振峰", kind="knob", min=0.6, max=1.8, step=0.02,
         default=1.0, unit="x", group="pitch",
         hint=">1 更幼更奶，<1 更成熟。1.0 = 共振峰跟着音高一起走（sped-up 味）"),

    # ---- 变声：音准 ----
    dict(key="autotune_amount", label="电音量化", kind="knob", min=0.0, max=1.0, step=0.01,
         default=0.95, unit="", group="tune",
         hint="把音高硬拉到最近的音阶音。1.0 = 最硬最电音"),
    dict(key="autotune_scale", label="量化音阶", kind="enum",
         options=["chromatic", "major", "minor", "pentatonic"], default="chromatic",
         group="tune", hint="chromatic=半音阶(最锁)，pentatonic=五声音阶(最悦耳)"),
    dict(key="vibrato_depth", label="颤音深度", kind="knob", min=0.0, max=1.5, step=0.01,
         default=0.18, unit="半音", group="tune"),
    dict(key="vibrato_rate", label="颤音速率", kind="knob", min=0.5, max=12.0, step=0.1,
         default=5.8, unit="Hz", group="tune"),

    # ---- 输入 ----
    dict(key="input_gain_db", label="输入增益", kind="knob", min=-24.0, max=36.0, step=0.5,
         default=6.0, unit="dB", group="input"),
    dict(key="gate_threshold_db", label="噪声门", kind="knob", min=-90.0, max=0.0, step=1.0,
         default=-58.0, unit="dB", group="input",
         hint="低于这个电平不处理，防止静音时发出怪声"),
    dict(key="trigger_threshold_db", label="音符触发阈值", kind="knob", min=-70.0, max=0.0,
         step=1.0, default=-45.0, unit="dB", group="input",
         hint="sampler 模式：电平过这个值就当作“弹了一个新音”。QC 开失真就调低一点"),

    # ---- 频域 EQ（在变声器内部完成，零延迟）----
    dict(key="hpf_freq", label="低切", kind="knob", min=60.0, max=900.0, step=5.0,
         default=200.0, unit="Hz", group="eq",
         hint="清唱人声没有吉他那种低频，切掉更干净"),
    dict(key="body_db", label="厚度", kind="knob", min=-12.0, max=12.0, step=0.5,
         default=-3.0, unit="dB", group="eq"),
    dict(key="presence_db", label="甜度/亮", kind="knob", min=-12.0, max=12.0, step=0.5,
         default=5.0, unit="dB", group="eq"),

    # ---- 空间 ----
    dict(key="reverb_mix", label="混响", kind="knob", min=0.0, max=1.0, step=0.01,
         default=0.14, unit="", group="space"),
    dict(key="reverb_size", label="空间大小", kind="knob", min=0.0, max=1.0, step=0.01,
         default=0.3, unit="", group="space"),
    dict(key="chorus_mix", label="合唱", kind="knob", min=0.0, max=1.0, step=0.01,
         default=0.0, unit="", group="space"),
    dict(key="chorus_rate", label="合唱速率", kind="knob", min=0.05, max=4.0, step=0.05,
         default=0.6, unit="Hz", group="space"),

    # ---- 电子味 ----
    dict(key="crush_amount", label="数码感", kind="knob", min=0.0, max=1.0, step=0.01,
         default=0.06, unit="", group="color",
         hint="比特压缩：初音/机械感就靠它"),
]

SPECS: dict[str, dict[str, Any]] = {s["key"]: s for s in PARAM_SPECS}

# 分组元数据（UI 用）
GROUPS: list[dict[str, str]] = [
    dict(key="main", label="主控"),
    dict(key="source", label="真实人声音源"),
    dict(key="fart", label="放屁"),
    dict(key="pitch", label="音高 / 变声"),
    dict(key="tune", label="音准（电音）"),
    dict(key="input", label="输入"),
    dict(key="eq", label="频响"),
    dict(key="space", label="空间"),
    dict(key="color", label="电子味"),
]


def default_values() -> dict[str, Any]:
    return {s["key"]: s["default"] for s in PARAM_SPECS}


def coerce(key: str, value: Any) -> Any:
    """把外部传入的值收进合法范围。非法值抛 ValueError。"""
    spec = SPECS[key]
    kind = spec.get("kind", "knob")
    if kind == "switch":
        return bool(value)
    if kind == "enum":
        if value not in spec["options"]:
            raise ValueError(f"{key}: {value!r} 不在 {spec['options']}")
        return value
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key}: 需要数字，收到 {value!r}") from None
    lo, hi = spec["min"], spec["max"]
    if v != v:  # NaN
        raise ValueError(f"{key}: NaN")
    return max(lo, min(hi, v))


class ParamStore:
    """音频线程每块读一次 snapshot，HTTP 线程写。用锁保护，读开销极小。"""

    def __init__(self, values: dict[str, Any] | None = None):
        self._lock = threading.Lock()
        self._v = default_values()
        if values:
            for k, val in values.items():
                if k in SPECS:
                    self._v[k] = coerce(k, val)

    # -- 读 --
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._v)

    def get(self, key: str) -> Any:
        with self._lock:
            return self._v[key]

    # -- 写 --
    def set(self, key: str, value: Any) -> Any:
        if key not in SPECS:
            raise KeyError(key)
        v = coerce(key, value)
        with self._lock:
            self._v[key] = v
        return v

    def update(self, mapping: dict[str, Any]) -> dict[str, Any]:
        """整体更新，返回实际生效的值。"""
        out: dict[str, Any] = {}
        with self._lock:
            for k, val in mapping.items():
                if k in SPECS:
                    self._v[k] = coerce(k, val)
                    out[k] = self._v[k]
        return out

    def reset(self) -> None:
        with self._lock:
            self._v = default_values()
