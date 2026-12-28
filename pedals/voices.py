"""真实人声音源库。

为什么走这条路：纯 DSP 变声器再怎么调也是"算出来的人声"，缺的是真人录音里的
辅音、气声、共振峰细节。这里改成 **sampler 思路**——拿真人录音的单个音节做素材，
吉他弹一个音就触发一个音节，并用"变调播放"（resample）而不是 vocoder 去匹配吉他音高。
变调播放不引入相位伪影，所以听起来就是真人声音，只是音高跟着吉他走。

素材来源用 macOS 自带的 `say`：Kyoko（日文女声）/ Tingting（中文女声）等语音是
**真人录音的音素拼接**，完全合法、免下载、免授权，出来的就是真实人声。
想换成更好的素材，把同名 wav 丢进 `voices/<音源集>/` 覆盖即可（见 load_voice_set）。

每个音节处理三件事：
  1. 裁掉首尾静音、归一化；
  2. 用 YIN 测出它的固有基频 base_f0（决定变调比）；
  3. **元音循环延展** —— TTS 的单音节只有 0.15~0.3 秒，弹一个音就没了，
     所以只循环元音稳态段（跳开辅音），用交叉淡化接缝，延展成 2 秒。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .dsp.f0 import PitchDetector
from .wavio import read_wav

SR = 48000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOICES_DIR = os.path.join(ROOT, "voices")

SUSTAIN_SECONDS = 2.2
XFADE_SECONDS = 0.012

# 音头辅音保留时长：TTS 的送气/塞擦辅音（は 的 h、ち 的 ch）有 ~100ms。
# 关键：辅音的辨识度在「音头」（h 的送气、ch 的爆破），不在「辅音→元音过渡」。
# 所以只保留 voiced 之前的音头辅音前 CONS_KEEP_MS，其余送气切掉。
CONS_KEEP_MS = 50.0

# 所有音节先归一到这个基准音高再存盘。
# 原因：TTS 的一个音节自带语调（开头/结尾音高不一样），拿整段中位数当 base_f0
# 会导致播放时音高对不上（实测 330Hz 那档偏了 -235 cents）。
# 归一之后 base_f0 恒等于 NORM_F0，变调比就直接是 target_f0 / NORM_F0。
NORM_F0 = 220.0

# 多采样区：22 品电吉他的音域是 E2 82.4Hz ~ D6 1174.7Hz（3.83 个八度），
# 单个 220Hz 采样纯 resample 覆盖不了 —— 变调比要到 0.37 或 5.34，
# 低音会被拉长三倍、高音会被压成 56ms（还没听出元音就没了）。
# 所以每个音节做 4 个「采样区」，播放时挑最接近的那个，
# 变调比就永远落 ±6 半音内（0.71~1.41）。覆盖范围：
#   110 区 -> 77.8~155.6Hz | 220 -> 155.6~311 | 440 -> 311~622 | 880 -> 622~1244
ZONE_F0S = (110.0, 220.0, 440.0, 880.0)


# --------------------------------------------------------------------- 音源集定义
VOICE_SETS: dict[str, dict] = {
    "hakimi_jp": dict(
        label="哈基米 · 日文女声 Kyoko",
        voice="Kyoko",
        note="《はちみーのうた》原词：はちみーをなめると（喝了蜂蜜特饮的话）",
        syllables=[
            ("ha", "ハー"), ("chi", "チー"), ("mi", "ミー"), ("wo", "ヲー"),
            ("na", "ナー"), ("me", "メー"), ("ru", "ルー"), ("to", "トー"),
            ("man", "マン"), ("bo", "ボー"),
        ],
        sequence=["ha", "chi", "mi", "mi", "wo", "na", "me", "ru", "to", "man", "bo"],
        note2="曼波 = マンボ（mambo）",
    ),
    "hakimi_cn": dict(
        label="哈基米 · 中文女声 Tingting",
        voice="Tingting",
        note="中文空耳版：哈基米 南北绿豆",
        syllables=[
            ("ha", "哈"), ("ji", "基"), ("mi", "米"), ("nan", "南"),
            ("bei", "北"), ("lv", "绿"), ("dou", "豆"),
            ("man", "曼"), ("bo", "波"),
        ],
        sequence=["ha", "ji", "mi", "nan", "bei", "lv", "dou", "man", "bo"],
    ),
    "miku_jp": dict(
        label="初音 · 日文女声 Kyoko",
        voice="Kyoko",
        note="日文假名唱名：みく みく ねる",
        syllables=[
            ("mi", "ミー"), ("ku", "クー"), ("ne", "ネー"), ("ru", "ルー"),
            ("a", "アー"), ("i", "イー"), ("u", "ウー"), ("e", "エー"), ("o", "オー"),
        ],
        sequence=["mi", "ku", "mi", "ku", "ne", "ru", "a", "i", "u", "e", "o"],
    ),
}

VOICE_SET_NAMES = list(VOICE_SETS)


@dataclass
class Zone:
    """一个采样区：某个音高版本的数据 + 循环点。"""
    f0: float
    data: np.ndarray
    loop_start: int = 0
    loop_end: int = 0


@dataclass
class Phoneme:
    name: str
    zones: list = field(default_factory=list)   # list[Zone]，按 f0 升序

    def pick(self, target_f0: float) -> "Zone":
        """挑最接近 target 的采样区（对数距离）。"""
        t = max(1.0, float(target_f0))
        return min(self.zones, key=lambda z: abs(np.log2(t / z.f0)))

    @property
    def base_f0(self) -> float:
        return self.zones[len(self.zones) // 2].f0 if self.zones else NORM_F0


# ------------------------------------------------------------------ 工具
def _say_available() -> bool:
    return shutil.which("say") is not None


def synth_syllable(voice: str, text: str, out_path: str, sr: int = SR) -> bool:
    """用 macOS `say` 合成一个音节到 48k wav。"""
    if not _say_available():
        return False
    cmd = [
        "say", "-v", voice,
        "--data-format=LEI16@%d" % sr,
        "-o", out_path, text,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=20)
        return r.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 44
    except (OSError, subprocess.SubprocessError):
        return False


def trim_silence(x: np.ndarray, sr: int = SR, floor: float = 0.02,
                 pad_ms: float = 6.0) -> np.ndarray:
    env = np.abs(x)
    peak = float(env.max()) if env.size else 0.0
    if peak <= 0:
        return x
    idx = np.where(env > peak * floor)[0]
    if idx.size == 0:
        return x
    pad = int(sr * pad_ms / 1000.0)
    a = max(0, int(idx[0]) - pad)
    b = min(len(x), int(idx[-1]) + pad)
    return x[a:b]


def fade_edges(x: np.ndarray, sr: int = SR, ms: float = 6.0) -> np.ndarray:
    n = min(int(sr * ms / 1000.0), len(x) // 4)
    if n <= 1:
        return x
    w = np.linspace(0.0, 1.0, n)
    x = x.copy()
    x[:n] *= w
    x[-n:] *= w[::-1]
    return x


def measure_f0(x: np.ndarray, sr: int = SR) -> float:
    """YIN 逐帧取中位数。"""
    pd = PitchDetector(sr, 256, win=1024, fmin=80.0)
    vals: list[float] = []
    for i in range(0, max(0, len(x) - 256), 256):
        pd.push(x[i:i + 256])
        f, c = pd.detect()
        if f > 0 and c > 0.6:
            vals.append(f)
    if not vals:
        return 220.0
    return float(np.median(vals))


def repitch_to(x: np.ndarray, f_now: float, f_target: float = NORM_F0) -> np.ndarray:
    """用纯重采样把音节整体调到目标音高（不改音色，只改速度/音高）。"""
    if f_now <= 0 or f_target <= 0:
        return x
    r = f_target / f_now
    if abs(r - 1.0) < 1e-3:
        return x
    n_out = max(64, int(round(len(x) / r)))
    grid = np.arange(n_out, dtype=np.float64) * r
    grid = np.clip(grid, 0, len(x) - 1)
    return np.interp(grid, np.arange(len(x), dtype=np.float64), x)


def voiced_span(x: np.ndarray, sr: int = SR) -> tuple[int, int]:
    """返回 f0 稳定（voiced）的那一段的起止采样位置。"""
    pd = PitchDetector(sr, 256, win=1024, fmin=80.0)
    flags: list[bool] = []
    for i in range(0, max(0, len(x) - 256), 256):
        pd.push(x[i:i + 256])
        f, c = pd.detect()
        flags.append(bool(f > 0 and c > 0.55))
    if not flags or not any(flags):
        return 0, len(x)
    first = next(i for i, v in enumerate(flags) if v)
    last = len(flags) - 1 - next(i for i, v in enumerate(reversed(flags)) if v)
    return first * 256, min(len(x), last * 256 + 256)


def _frame_f0(x: np.ndarray, sr: int = SR, hop: int = 256, win: int = 1024):
    pd = PitchDetector(sr, hop, win=win, fmin=80.0)
    out: list[tuple[int, float, float]] = []
    for i in range(0, max(0, len(x) - hop), hop):
        pd.push(x[i:i + hop])
        f, c = pd.detect()
        out.append((i, f, c))
    return out


def pick_loop_region(x: np.ndarray, sr: int = SR,
                     window_ms: float = 70.0) -> tuple[int, int, float]:
    """在 voiced 段里找 f0 最平的一小段，返回 (起, 止, 该段的 f0)。

    真人的 f0 有 jitter（TTS 更是带语调），随便取一段来循环的话音高就会飘
    （实测 330Hz 那档偏 -159 cents）。循环要挑最平的，并用它做归一化基准。
    """
    frames = _frame_f0(x, sr)
    good = [(i, f) for (i, f, c) in frames if f > 0 and c > 0.65]
    if len(good) < 4:
        v0, v1 = voiced_span(x, sr)
        seg = x[v0:v1] if v1 > v0 else x
        return v0, v1, measure_f0(seg, sr)

    cents = np.array([1200.0 * np.log2(f / 220.0) for _, f in good])
    n = max(3, int(window_ms / 1000.0 * sr / 256))
    if len(cents) <= n:
        best = 0
    else:
        best = int(min(range(len(cents) - n + 1),
                       key=lambda i: float(np.std(cents[i:i + n]))))
    stop = min(best + n, len(good))
    f_med = float(np.median([good[i][1] for i in range(best, stop)]))
    start_i = good[best][0]
    end_i = good[stop - 1][0] + 256
    return start_i, min(end_i, len(x)), f_med


def loop_extend(x: np.ndarray, sr: int = SR, total_seconds: float = SUSTAIN_SECONDS,
                xfade_seconds: float = XFADE_SECONDS,
                loop: tuple[int, int] | None = None) -> np.ndarray:
    """只循环元音稳态段，把短音节延展成长音（辅音只出现一次）。"""
    total = int(total_seconds * sr)
    if len(x) >= total:
        return x[:total].copy()
    if loop is not None:
        ls, le = loop
    else:
        a, b = voiced_span(x, sr)
        span = b - a
        ls = a + int(span * 0.30)
        le = a + int(span * 0.85)
    if le - ls < int(0.045 * sr):          # 太短就退回整段
        ls, le = 0, len(x)
    loop_seg = x[ls:le]
    fx = max(8, min(int(xfade_seconds * sr), len(loop_seg) // 3))

    out = x[:le].copy()
    w = np.linspace(0.0, 1.0, fx)
    w = np.sqrt(w)                        # 等功率交叉淡化
    iw = np.sqrt(1.0 - w)
    while len(out) < total:
        tail = out[-fx:]
        head = loop_seg[:fx]
        out[-fx:] = tail * iw + head * w
        out = np.concatenate([out, loop_seg[fx:]])
    return out[:total].copy()


# ------------------------------------------------------------------ 构建 / 加载
def _cache_path(name: str) -> str:
    return os.path.join(VOICES_DIR, name, "phonemes.npz")


def _meta_path(name: str) -> str:
    return os.path.join(VOICES_DIR, name, "meta.json")


def _pitch_resample(data: np.ndarray, r: float) -> np.ndarray:
    """纯重采样把音高 × r（时长 ÷ r）。

    用 FFT 重采样而不是 np.interp：线性插值做 4 倍降采样时不抗混叠，
    高频会折回来，实测 880Hz 那区音高偏 -76 cents（波形都被混叠搞歪了）。
    FFT 方式降采样时自动截掉高频，无混叠。
    """
    if abs(r - 1.0) < 1e-9:
        return data.copy()
    n = len(data)
    n_out = max(64, int(round(n / r)))
    X = np.fft.rfft(data)
    Y = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    m = min(len(X), len(Y))
    Y[:m] = X[:m]
    y = np.fft.irfft(Y, n_out) * (n_out / n)
    return y


def build_voice_set(name: str, sr: int = SR, force: bool = False) -> list[Phoneme]:
    """用 `say` 合成整个音源集并缓存到 voices/<name>/。"""
    if name not in VOICE_SETS:
        raise KeyError(f"未知音源集 {name}")
    spec = VOICE_SETS[name]
    folder = os.path.join(VOICES_DIR, name)
    os.makedirs(folder, exist_ok=True)

    cache = _cache_path(name)
    meta_path = _meta_path(name)
    if not force and os.path.isfile(cache) and os.path.isfile(meta_path):
        return load_voice_set(name)

    items: list[Phoneme] = []
    meta: list[dict] = []
    with tempfile.TemporaryDirectory() as td:
        for key, text in spec["syllables"]:
            tmp = os.path.join(td, f"{key}.wav")
            custom = os.path.join(folder, f"{key}.wav")
            if os.path.isfile(custom):
                # 你自己录的首选：把同名 wav 丢进 voices/<音源集>/ 就优先用它
                shutil.copy(custom, tmp)
            else:
                ok = synth_syllable(spec["voice"], text, tmp, sr)
                if not ok:
                    raise RuntimeError(
                        f"无法合成音节 {key!r}（语音 {spec['voice']} 不可用）。"
                        f" 请在 macOS 上运行，或把你录的 {key}.wav 放进 {folder}/"
                    )
            data, file_sr = read_wav(tmp)
            mono = data.mean(axis=1).astype(np.float64)
            if file_sr != sr:
                n_out = int(round(len(mono) * sr / file_sr))
                mono = np.interp(np.linspace(0, 1, n_out, endpoint=False),
                                 np.linspace(0, 1, len(mono), endpoint=False), mono)
            mono = trim_silence(mono, sr)
            peak = float(np.max(np.abs(mono))) or 1.0
            mono = mono / peak * 0.9
            # 只在 voiced 段测音高（辅音段测不准）
            v0, v1 = voiced_span(mono, sr)
            # 关键：挑 f0 最平的那一小段来循环；两次迭代把它的音高归到 NORM_F0。
            # （人声带语调，随便取段来循环的话音高会飘，实测差 159 cents。）
            ls, le, base_f0 = pick_loop_region(mono, sr, 100.0)
            mono = repitch_to(mono, base_f0, NORM_F0)
            ls, le, base_f0 = pick_loop_region(mono, sr, 100.0)
            mono = repitch_to(mono, base_f0, NORM_F0)
            ls, le, base_f0 = pick_loop_region(mono, sr, 100.0)
            base_f0 = NORM_F0

            # ---- 循环点：让延音无限长（而不是固定播 2.2 秒就停）----
            # 先对 loop 接缝做等功率交叉淡化：把 loop 头的 xfade 混入 loop 尾，
            # 这样播到 loop_end 回绕到 loop_start 时相位是连续的。
            xf = int(XFADE_SECONDS * sr)
            span = le - ls
            if span > 2 * xf + int(0.02 * sr):
                n_eff = span - xf
                # 周期对齐：loop 长度取整数个基频周期。
                # 不对齐的话，交叉淡化的两路信号相位不一致会互相抵消（声音发闷），
                # 回绕点也会听到一个低频"嗡"。
                period = sr / NORM_F0
                n_eff = max(1, int(round(n_eff / period))) * period
                n_eff = int(round(n_eff))
                w = np.sqrt(np.linspace(0.0, 1.0, xf))
                iw = np.sqrt(1.0 - w)
                head = mono[ls:ls + xf].copy()
                tail = mono[ls + n_eff:ls + n_eff + xf].copy()
                k = min(len(head), len(tail), len(w))   # 尾部不够长时别越界
                mono[ls:ls + k] = head[:k] * w[:k] + tail[:k] * iw[:k]
                loop_end = ls + n_eff
            else:
                loop_end = min(le, len(mono) - 1)

            # 闭环音高校正：直接测 loop 段的 f0，整段纯重采样到 NORM_F0。
            # （前两步的迭代会因为每轮选到不同窗口而不收敛，实测有的音节差 118 cents。）
            f_check = measure_f0(mono[ls:loop_end], sr)
            if f_check > 0 and abs(1200.0 * np.log2(f_check / NORM_F0)) > 3.0:
                r = NORM_F0 / f_check
                mono = repitch_to(mono, f_check, NORM_F0)
                ls = int(ls / r)
                loop_end = int(loop_end / r)

            data = fade_edges(mono, sr, 4.0)

            loop_end = max(ls + 8, min(loop_end, len(data) - 2))

            # 先把基数据按 loop 延展到至少 0.8 秒。
            # 不延展的话，短音节（比如「豆」0.23s）缩到 880Hz 区只剩 0.06s，
            # 连一个完整 loop 都放不下（实测被截成 4 个周期）。
            MIN_LEN = int(0.8 * sr)
            if len(data) < MIN_LEN and loop_end > ls + 16:
                seg = data[ls:loop_end]
                chunks = [data]
                total = len(data)
                while total < MIN_LEN:
                    chunks.append(seg)
                    total += len(seg)
                data = np.concatenate(chunks)

            # ---- 生成 4 个采样区（纯 resample，音色不变）----
            # 循环长度已经是 220Hz 周期的整数倍；110/440/880 都是 220 的整数比，
            # 所以缩放后仍然是各自周期的整数倍（不用重新对齐）。
            zones = []
            for zf in ZONE_F0S:
                r = zf / NORM_F0
                zd = _pitch_resample(data, r)
                scale = len(zd) / max(1, len(data))
                zls = int(round(ls * scale))
                zle = int(round(loop_end * scale))
                zls = max(0, min(zls, len(zd) - 16))
                # 按本区自己的 f0 重新对齐到整数周期。
                # 不重新对齐的话 loop 会是 17.96 个周期（不是整数），
                # 每绕一圈都有一个相位小跳 -> FFT 主峰整体偏 -80 cents（实测）。
                zper = sr / zf
                k = max(2, int(round((zle - zls) / zper)))
                zle = zls + int(round(k * zper))
                zle = max(zls + 8, min(zle, len(zd) - 2))

                # 闭环校正：直接测这个环里的实际 f0，偏了就再微调一次。
                # （「米」这种第三声的字整段都在降调，光靠前面那步还差 44 cents。）
                seg = zd[zls:zle]
                f_chk = measure_f0(seg, sr) if len(seg) >= 3000 else 0.0
                if f_chk > 0 and abs(1200.0 * np.log2(f_chk / zf)) > 12.0:
                    zd2 = _pitch_resample(zd, zf / f_chk)
                    s2 = len(zd2) / max(1, len(zd))
                    zls = int(round(zls * s2))
                    zle = int(round(zle * s2))
                    zd = zd2
                    k = max(2, int(round((zle - zls) / zper)))
                    zle = max(zls + 8, min(zls + int(round(k * zper)), len(zd) - 2))
                zones.append(Zone(float(zf), zd, zls, zle))

            items.append(Phoneme(key, zones))
            meta.append(dict(
                name=key, text=text,
                zones=[dict(f0=z.f0, loop_start=z.loop_start,
                            loop_end=z.loop_end, length=len(z.data)) for z in zones],
            ))

    arrays = {}
    for p in items:
        for i, z in enumerate(p.zones):
            arrays[f"{p.name}#{i}"] = z.data
    np.savez_compressed(cache, **arrays)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(dict(name=name, spec={k: v for k, v in spec.items() if k != "syllables"},
                       syllables=meta), f, ensure_ascii=False, indent=2)
    return items


def load_voice_set(name: str, sr: int = SR) -> list[Phoneme]:
    """加载已缓存的音源集；没有就构建。"""
    cache = _cache_path(name)
    meta_path = _meta_path(name)
    if not (os.path.isfile(cache) and os.path.isfile(meta_path)):
        return build_voice_set(name, sr)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    npz = np.load(cache)
    out: list[Phoneme] = []
    for entry in meta["syllables"]:
        key = entry["name"]
        zs = []
        for i, z in enumerate(entry["zones"]):
            zs.append(Zone(
                float(z["f0"]),
                np.asarray(npz[f"{key}#{i}"], dtype=np.float64),
                int(z["loop_start"]),
                int(z["loop_end"]),
            ))
        out.append(Phoneme(key, zs))
    return out


def sequence_for(name: str) -> list[str]:
    return list(VOICE_SETS.get(name, {}).get("sequence", []))


def ensure_all(sr: int = SR) -> dict[str, str]:
    """确保所有音源集都建好，返回 {name: 状态}。"""
    status: dict[str, str] = {}
    for name in VOICE_SET_NAMES:
        try:
            items = build_voice_set(name, sr)
            status[name] = f"ok ({len(items)} 音节)"
        except Exception as exc:  # noqa: BLE001
            status[name] = f"失败: {exc}"
    return status


if __name__ == "__main__":
    for n, s in ensure_all().items():
        print(f"{n:12s} {s}")
