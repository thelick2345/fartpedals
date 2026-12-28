"""预设库。

两种做法并存：

  * **真实人声（sampler）** —— 吉他弹一个音就触发一个**真人录音的音节**，按吉他音高变调播放。
    素材来自 macOS `say` 的真实女声（Kyoko 日文 / Tingting 中文），不是算出来的声音，
    所以不会有"假"的人工味。弹一段旋律就是《はちみーのうた》那句「はちみーをなめると」。

  * **纯 DSP 变声（vocoder）** —— 整条信号过 STFT 相位声码器，音高/共振峰/频响都在频域改。
    适合做极端音色（猫叫那种不像人的效果），也保留下来当 A/B 对比。

音色依据（查证过萌娘百科，不是凭印象）：
  「哈基米」出处是《赛马娘》第二季第 12 集插曲《はちみーのうた》（蜂蜜之歌），
  角色东海帝王（CV. Machico）用少女/萝莉角色音演唱，全曲只有 30 秒、清唱无伴奏、两个乐句反复；
  「南北绿豆」是「なめると（喝了的话）」的空耳 —— 整句就是「はちみーをなめると」。
  「初音未来」的可查证锚点：最适音域 A3–E5（约 220–660 Hz）、音素拼接合成、
  官方也承认合成结果与声优本人声音不像 -> 机械质感本身就是音色标识。
"""
from __future__ import annotations

from typing import Any

# 中性基准：不改变音色（除了必要的去低频/一点房间）
BASE: dict[str, Any] = dict(
    bypass=False,
    source="vocoder",             # 旧预设都是 vocoder；sampler 预设会显式覆盖
    output_db=0.0,
    pitch_semitones=0.0,
    formant_ratio=1.0,
    autotune_amount=0.0,
    autotune_scale="chromatic",
    vibrato_depth=0.0,
    vibrato_rate=5.5,
    input_gain_db=6.0,
    gate_threshold_db=-58.0,
    trigger_threshold_db=-45.0,
    hpf_freq=150.0,
    body_db=0.0,
    presence_db=0.0,
    reverb_mix=0.10,
    reverb_size=0.30,
    chorus_mix=0.0,
    chorus_rate=0.6,
    crush_amount=0.0,
    voice_set="hakimi_jp",
    sampler_gain_db=0.0,
    sampler_dry_mix=0.10,
    sampler_advance=True,
    sampler_poly=True,
    fart_wetness=0.3,
    fart_gain_db=0.0,
    fart_pitch_follow=0.25,
)

PRESETS: list[dict[str, Any]] = [
    # ============================================================ 真实人声（推荐）
    dict(
        name="hakimi_real",
        label="ハチミー · 真实人声（日）",
        blurb="真人女声唱 はちみーをなめると：弹一个音唱一个字",
        params=dict(
            source="sampler",
            voice_set="hakimi_jp",
            pitch_semitones=0.0,
            autotune_amount=0.85,
            autotune_scale="chromatic",
            vibrato_depth=0.15,
            vibrato_rate=5.6,
            sampler_gain_db=-5.0,
            sampler_dry_mix=0.10,
            sampler_advance=True,
            sampler_poly=True,
            trigger_threshold_db=-45.0,
            reverb_mix=0.16,
            reverb_size=0.32,
            chorus_mix=0.0,
            crush_amount=0.0,
            input_gain_db=6.0,
        ),
    ),
    dict(
        name="hakimi_real_cn",
        label="哈基米 · 真实人声（中）",
        blurb="中文女声念 哈基米 南北绿豆",
        params=dict(
            source="sampler",
            voice_set="hakimi_cn",
            pitch_semitones=0.0,
            autotune_amount=0.85,
            autotune_scale="chromatic",
            vibrato_depth=0.15,
            vibrato_rate=5.6,
            sampler_gain_db=-5.0,
            sampler_dry_mix=0.10,
            sampler_advance=True,
            sampler_poly=True,
            trigger_threshold_db=-45.0,
            reverb_mix=0.16,
            reverb_size=0.32,
            input_gain_db=6.0,
        ),
    ),
    dict(
        name="miku_real",
        label="初音 · 真实人声（日）",
        blurb="真人女声 + 合唱 + 数码感，往虚拟歌姬靠",
        params=dict(
            source="sampler",
            voice_set="miku_jp",
            pitch_semitones=0.0,
            autotune_amount=1.0,
            autotune_scale="major",
            vibrato_depth=0.3,
            vibrato_rate=5.9,
            sampler_gain_db=-5.0,
            sampler_dry_mix=0.08,
            sampler_advance=True,
            sampler_poly=True,
            trigger_threshold_db=-45.0,
            reverb_mix=0.22,
            reverb_size=0.40,
            chorus_mix=0.38,
            chorus_rate=0.7,
            crush_amount=0.10,
            input_gain_db=6.0,
        ),
    ),
    # ============================================================ 纯 DSP 变声
    dict(
        name="hakimi",
        label="哈基米 · DSP 变声器",
        blurb="纯 DSP 把吉他变人声：干净清唱、甜、幼、升调 sped-up",
        params=dict(
            source="vocoder",
            pitch_semitones=10.0,
            formant_ratio=1.06,
            autotune_amount=0.95,
            autotune_scale="chromatic",
            vibrato_depth=0.18,
            vibrato_rate=5.8,
            hpf_freq=200.0,
            body_db=-3.0,
            presence_db=5.0,
            reverb_mix=0.14,
            reverb_size=0.30,
            chorus_mix=0.0,
            crush_amount=0.06,
            input_gain_db=6.0,
        ),
    ),
    dict(
        name="hakimi_sped",
        label="哈基米 · 鬼畜加速",
        blurb="抖音加速版那种又尖又冲，颤音更抖",
        params=dict(
            source="vocoder",
            pitch_semitones=14.0,
            formant_ratio=1.14,
            autotune_amount=1.0,
            autotune_scale="chromatic",
            vibrato_depth=0.35,
            vibrato_rate=6.6,
            hpf_freq=240.0,
            body_db=-5.0,
            presence_db=4.0,
            reverb_mix=0.08,
            reverb_size=0.22,
            crush_amount=0.12,
            input_gain_db=4.0,
        ),
    ),
    dict(
        name="miku",
        label="初音未来 · DSP 变声器",
        blurb="硬量化 + 合唱 + 数码感，吉他直接变虚拟歌姬",
        params=dict(
            source="vocoder",
            pitch_semitones=5.0,
            formant_ratio=0.94,
            autotune_amount=1.0,
            autotune_scale="major",
            vibrato_depth=0.32,
            vibrato_rate=5.9,
            hpf_freq=180.0,
            body_db=-2.0,
            presence_db=4.0,
            reverb_mix=0.22,
            reverb_size=0.40,
            chorus_mix=0.42,
            chorus_rate=0.7,
            crush_amount=0.14,
            input_gain_db=6.0,
        ),
    ),
    dict(
        name="miku_sweet",
        label="初音 · DSP Sweet",
        blurb="更甜更亮的初音，大调五声 + 宽合唱",
        params=dict(
            source="vocoder",
            pitch_semitones=7.0,
            formant_ratio=1.0,
            autotune_amount=1.0,
            autotune_scale="pentatonic",
            vibrato_depth=0.4,
            vibrato_rate=6.1,
            hpf_freq=190.0,
            body_db=-3.0,
            presence_db=6.0,
            reverb_mix=0.26,
            reverb_size=0.45,
            chorus_mix=0.55,
            chorus_rate=0.85,
            crush_amount=0.08,
            input_gain_db=6.0,
        ),
    ),
    dict(
        name="nyan",
        label="哈基米本体（猫叫）",
        blurb="极端幼化，弹什么都是一个字：哈",
        params=dict(
            source="vocoder",
            pitch_semitones=15.0,
            formant_ratio=1.30,
            autotune_amount=0.6,
            autotune_scale="pentatonic",
            vibrato_depth=0.5,
            vibrato_rate=7.0,
            hpf_freq=260.0,
            body_db=-6.0,
            presence_db=5.0,
            reverb_mix=0.06,
            crush_amount=0.20,
            input_gain_db=4.0,
        ),
    ),
    dict(
        name="voice",
        label="普通人声化",
        blurb="只是把吉他变人声，不电音、不幼化",
        params=dict(
            source="vocoder",
            pitch_semitones=4.0,
            formant_ratio=1.0,
            autotune_amount=0.25,
            autotune_scale="chromatic",
            vibrato_depth=0.1,
            vibrato_rate=5.2,
            hpf_freq=160.0,
            body_db=-2.0,
            presence_db=3.0,
            reverb_mix=0.12,
            crush_amount=0.0,
            input_gain_db=6.0,
        ),
    ),
    dict(
        name="fart",
        label="💨 放屁（随机）",
        blurb="弹一个音放一个屁，每个屁随机变体；干湿度旋钮调 0=干 1=拉稀",
        params=dict(
            source="fart",
            fart_wetness=0.45,
            fart_gain_db=0.0,
            input_gain_db=6.0,
            trigger_threshold_db=-45.0,
            sampler_dry_mix=0.0,
            reverb_mix=0.06,
            reverb_size=0.35,
            chorus_mix=0.0,
            crush_amount=0.0,
        ),
    ),
    dict(
        name="fart_dry",
        label="💨 干屁（短促清脆）",
        blurb="噗、噗、噗，短而脆",
        params=dict(
            source="fart",
            fart_wetness=0.05,
            fart_gain_db=0.0,
            input_gain_db=6.0,
            trigger_threshold_db=-45.0,
            sampler_dry_mix=0.0,
            reverb_mix=0.03,
            reverb_size=0.25,
            chorus_mix=0.0,
            crush_amount=0.0,
        ),
    ),
    dict(
        name="fart_wet",
        label="💨 拉稀（咕噜咕噜）",
        blurb="湿气拉满，带气泡的咕噜咕噜",
        params=dict(
            source="fart",
            fart_wetness=0.95,
            fart_gain_db=0.0,
            input_gain_db=6.0,
            trigger_threshold_db=-45.0,
            sampler_dry_mix=0.0,
            reverb_mix=0.10,
            reverb_size=0.5,
            chorus_mix=0.0,
            crush_amount=0.0,
        ),
    ),
    dict(
        name="raw",
        label="原声直通",
        blurb="QC 音色原样出来，不做任何处理",
        params=dict(bypass=True),
    ),
]

PRESET_MAP: dict[str, dict[str, Any]] = {p["name"]: p for p in PRESETS}
DEFAULT_PRESET = "hakimi_real"


def preset_params(name: str) -> dict[str, Any]:
    """返回该预设的完整参数（BASE + 覆盖）。"""
    if name not in PRESET_MAP:
        raise KeyError(f"未知预设: {name}")
    out = dict(BASE)
    out.update(PRESET_MAP[name]["params"])
    return out


def preset_list() -> list[dict[str, str]]:
    return [
        dict(name=p["name"], label=p["label"], blurb=p.get("blurb", ""))
        for p in PRESETS
    ]
