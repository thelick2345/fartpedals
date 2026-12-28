"""效果链：两种音源模式 + 后级处理。

两种音源模式的取舍：

  sampler（默认，真实音源）
      吉他弹一个音 → 触发一个**真人录音的音节**（macOS `say` 的真实人声），
      按吉他音高**变调播放**（纯重采样，无相位伪影）。
      延迟 ≈ 0（没有 STFT 前瞻）。听起来是真人声音，只是音高跟吉他走。

  vocoder（原来的 DSP 变声器）
      整条信号过 STFT 相位声码器，音高/共振峰/频响都在频域改。
      延迟 16ms。用来做极端音色（比如猫叫那种非人声的效果）。

共同的后级：合唱 → 数码感 → 混响 → 输出增益 → 限幅。

链路约定（用户的实际接线）：吉他 → QC 综合效果器 → Scarlett 2i2 → 本程序。
"""
from __future__ import annotations

import numpy as np

from .dsp.effects import (
    Chorus, Crusher, Limiter, NoiseGate, RampGain, Reverb, db2lin,
)
from .dsp.f0 import PitchDetector, quantize_freq
from .dsp.fart import load_fart_bank, pick_fart, synth_fart
from .dsp.poly import PolyPitchDetector
from .dsp.sampler import SamplePlayer, pitch_ratio_for
from .dsp.trigger import NoteTrigger
from .dsp.vocoder import VoiceVocoder, build_eq_curve
from .voices import VOICE_SET_NAMES, load_voice_set, sequence_for


class Engine:
    def __init__(self, sr: int = 48000, block: int = 256, n_fft: int = 1024):
        self.sr = sr
        self.block = block
        self.n_fft = n_fft
        self.latency = n_fft - block     # vocoder 模式的延迟

        self.vocoder = VoiceVocoder(sr, n_fft, block)
        self.pitch = PitchDetector(sr, block)
        self.gate = NoiseGate(block, sr)
        self.chorus = Chorus(sr, block)
        self.crush = Crusher(block)
        self.reverb = Reverb(block, sr)
        self.limiter = Limiter(block, sr)
        self.in_gain = RampGain(blocks=24, init=1.0)
        self.out_gain = RampGain(blocks=24, init=1.0)
        self._eq_key: tuple | None = None
        self._eq_mag: np.ndarray | None = None
        self._vib_phase = 0.0
        self._zeros = np.zeros(block)
        self._last_f0 = 0.0
        self._last_conf = 0.0
        self._last_ratio = 1.0
        self._last_mode = "sampler"
        self._last_phoneme = ""
        self._last_phoneme2 = ""
        self._n_triggers = 0
        self._pitch_track_updates = 0

        # ---- 真实人声音源（采样库）----
        self.banks: dict[str, dict] = {}
        self.voice_error = ""
        try:
            for nm in VOICE_SET_NAMES:
                self.banks[nm] = {ph.name: ph for ph in load_voice_set(nm, sr)}
        except Exception as exc:  # noqa: BLE001
            self.voice_error = str(exc)
        self.player = SamplePlayer(sr)
        self.trigger = NoteTrigger(sr, block)
        self.poly = PolyPitchDetector(sr)
        self.sequence = sequence_for("hakimi_jp")
        self._bank_name = ""
        self._seq_pos = 0
        self._base_f0 = 230.0
        self._main_voice = None   # 主音声部（每块跟音高）
        self._vib_mult = 1.0      # 每块算一次的颤音系数（双音时不能重复推进 LFO）
        self._silent_run = 0      # 连续低于释放阈值的块数
        # 双音：onset 瞬间频谱未稳（实测 196+247 会报成 [226,398]），
        # 所以主声部立即触发，第二声部延后 3 块（16ms）再找。
        self._poly_countdown = 0
        self._poly_f0 = 0.0
        self._poly_stage = 0      # 0=无 / 1=待首次检测 / 2=待确认
        self._in_double = False   # 当前是不是双音（双音时 YIN 不可信）
        self._poly_c1: tuple[float, ...] = ()

        # ---- 放屁（fart）：随机合成，干湿度可调，不依赖音高 ----
        self._rng = np.random.default_rng()
        self._fart_open = False
        self._fart_cool = 0
        self._fart_cool_blocks = max(1, int(0.055 * sr / block))
        self.fart_bank = load_fart_bank(sr)      # 真实屁声采样（没有就空）
        self._fart_voice = None

    # ------------------------------------------------------------ eq caching
    def _eq(self, p: dict) -> np.ndarray:
        key = (round(p["hpf_freq"], 1), round(p["body_db"], 2), round(p["presence_db"], 2))
        if key != self._eq_key:
            self._eq_mag = build_eq_curve(self.sr, self.n_fft, key[0], key[1], key[2])
            self._eq_key = key
        return self._eq_mag

    def latency_for(self, params: dict) -> int:
        """当前参数下的引擎延迟（采样数）。"""
        if params.get("source", "vocoder") == "sampler" and self.banks:
            return 0
        if params.get("source") == "fart":
            return 0
        return self.n_fft - self.block

    def _shape_pitch(self, f0_in: float, p: dict) -> float:
        """吉他频率 -> 目标输出频率（移调 + autotune + 颤音）。"""
        t = f0_in * 2.0 ** (float(p["pitch_semitones"]) / 12.0)
        amt = float(p["autotune_amount"])
        if amt > 0.001:
            q = quantize_freq(t, p["autotune_scale"])
            if q > 0 and 0.5 <= q / t <= 2.0:
                t = t + (q - t) * amt
        return t * self._vib_mult

    def _poly_confirm(self, p: dict, bank: dict, amp: float) -> bool:
        """双音的两次确认。

        第一次检测出来的候选要隔 2 块（10.7ms）再检测一次，两个音都还在
        才算数。音符过渡时刻 poly 会给出 [398, 255] 这种假双音（跟前后块
        完全对不上），这一关就是把它们筛掉。
        """
        if self._poly_stage == 1:
            self._poly_c1 = tuple(self.poly.detect_all(min_growth=1.6))
            self._poly_stage = 2
            self._poly_countdown = 2
            return False
        c2 = self.poly.detect_all(min_growth=1.0)
        self._poly_stage = 0

        def _near(f: float, g: float) -> bool:
            """两次检测算不算同一个音：同音高，或差一个八度（poly 有时候会把
            基频锁定到二次谐波上，比如 247 报成 493.5）。"""
            return (abs(1200.0 * np.log2(f / g)) <= 100.0
                    or abs(1200.0 * np.log2(f / (2.0 * g))) <= 100.0
                    or abs(1200.0 * np.log2(f / (0.5 * g))) <= 100.0)

        # 从第一次的候选出发（这样触发的音高用的是 c1 的值，不会用八度错的那个）
        agree = [f for f in self._poly_c1 if any(_near(f, g) for g in c2)]
        if len(agree) < 2:          # 少于两个音就不算双音
            return False
        agree.sort()

        # 双音下 YIN 报的是两音的组合周期（实测 196+247 → 240.4）—— 主声部在
        # onset 时按这个错音高触发了，这里用 poly 的音把它修正回来。
        if self._main_voice is not None and self._base_f0 > 0:
            target = self._shape_pitch(agree[0], p)
            self._main_voice.ratio = self._octave_ratio(target, self._base_f0)
            self._last_ratio = self._main_voice.ratio
        self._poly_f0 = agree[0]

        return self._trigger_second_voice(p, bank, amp, cand=agree[1:])

    def _trigger_second_voice(self, p: dict, bank: dict, amp: float,
                              cand=None) -> bool:
        """找第二个音并触发第二声部（延后调用，等频谱稳住）。

        判据：
          * 与主音的 f0 差 > 100 cent（不是同一个音）；
          * `poly.detect_all` 内部还要求第二音得分 > 第一音的 25%
            （单音只有 1%，真双音 39~71%）。
        """
        if cand is None:
            try:
                cand = self.poly.detect_all(min_growth=1.6)
            except Exception:  # noqa: BLE001
                return False
        for f in cand:
            if f <= 0:
                continue
            if self._poly_f0 > 0 and abs(1200.0 * np.log2(f / self._poly_f0)) <= 100.0:
                continue
            target = self._shape_pitch(f, p)
            name = (self.sequence[self._seq_pos % len(self.sequence)]
                    if self.sequence else next(iter(bank)))
            if p.get("sampler_advance", True):
                self._seq_pos += 1
            ph = bank.get(name)
            if ph is None:
                ph = next(iter(bank.values()))
            zone = ph.pick(target)
            ratio = target / zone.f0
            self.player.trigger(zone.data, ratio, amp,
                                zone.loop_start, zone.loop_end,
                                release_others=False)
            self._n_triggers += 1
            self._last_phoneme2 = ph.name
            self._in_double = True      # 双音期间不信 YIN 的音高跳变
            return True
        return False

    def _octave_ratio(self, target_f0: float, base_f0: float) -> float:
        """变调比。

        注意：八度已经由「4 个采样区」管了（zone.pick），这里**不能**再做折叠。
        以前这里带一个 `_oct` 状态做滞回折叠，但 `_oct` 只在兜底分支赋值、
        正常触发时不重置 —— 只要有一次低音走了兜底，`_oct` 就变 2，
        之后**所有音都高一个八度**（用户报「音高不对」就是这个）。
        """
        return float(max(0.2, min(6.0, target_f0 / base_f0)))

    # ---------------------------------------------------------------- 主处理
    def process_block(self, x: np.ndarray, p: dict) -> np.ndarray:
        if x.shape[0] != self.block:
            raise ValueError(f"block 长度必须是 {self.block}，收到 {x.shape[0]}")
        x = np.asarray(x, dtype=np.float64)

        # ---- 直通：喂零排空各模块状态，避免切回来吐陈旧数据 ----
        if p.get("bypass"):
            self.vocoder.process(self._zeros, 1.0, 1.0, None)
            self.pitch.push(self._zeros)
            self.chorus.process(self._zeros, 0.0, p["chorus_rate"])
            self.reverb.process(self._zeros, 0.0, p["reverb_size"])
            self.crush.process(self._zeros, 0.0)
            self.player.stop_all()
            self.player.process(self.block)
            self.trigger.reset()
            self.in_gain.next(db2lin(p["input_gain_db"]), self.block)
            return x * self.out_gain.next(db2lin(p["output_db"]), self.block)

        if p.get("source", "vocoder") == "sampler" and self.banks:
            return self._sampler_block(x, p)
        if p.get("source") == "fart":
            return self._fart_block(x, p)
        return self._vocoder_block(x, p)

    # ------------------------------------------------------- sampler（真实音源）
    def _sampler_block(self, x: np.ndarray, p: dict) -> np.ndarray:
        self._last_mode = "sampler"
        bank_name = p.get("voice_set", "hakimi_jp")
        if bank_name not in self.banks:
            bank_name = next(iter(self.banks))
        if bank_name != self._bank_name:
            self._bank_name = bank_name
            self.sequence = sequence_for(bank_name)
            self._seq_pos = 0
            self.trigger.reset()
            self.player.stop_all()
        bank = self.banks[bank_name]

        x = x * self.in_gain.next(db2lin(p["input_gain_db"]), self.block)
        x = self.gate.process(x, p["gate_threshold_db"])

        self.pitch.push(x)
        f0, conf = self.pitch.detect()
        self._last_f0, self._last_conf = f0, conf
        # 每块都要喂 poly：只在 onset 时推一块的话窗口里是陈旧数据，
        # 会把 20/21 个 onset 都误报成双音（实测）。
        self.poly.push(x)

        onset, f0_t = self.trigger.process(x, f0, conf, float(p["trigger_threshold_db"]),
                                      allow_jump=not self._in_double)

        # 释放：用比触发阈值低 15dB 的线 + 约 120ms 持续判定。
        # 以前直接用触发阈值（-45dB）就 stop_all，吉他延音衰减到 -45dB 以下
        # 就被切断了（用户报「延音并没有持续」）。
        rel_db = float(p["trigger_threshold_db"]) - 15.0
        if self.trigger.env_db < rel_db:
            self._silent_run += 1
            if self._silent_run > 22:      # ≈120ms 才真释放
                self.player.stop_all()
                self._main_voice = None
                self._in_double = False    # 双音状态随释放结束，否则会永久卡住
        else:
            self._silent_run = 0

        # 颤音 LFO：每块算一次（双音会调两次 _shape_pitch，LFO 不能推进两遍）
        depth = float(p["vibrato_depth"])
        if depth > 1e-4:
            rate = float(p["vibrato_rate"])
            phase = self._vib_phase + rate * self.block / self.sr
            mid = 0.5 * (self._vib_phase + phase)
            self._vib_phase = phase % 1.0
            self._vib_mult = 2.0 ** (depth * np.sin(2.0 * np.pi * mid) / 12.0)
        else:
            self._vib_mult = 1.0

        # ---- 触发音节 ----
        if onset and f0_t > 0:
            amp0 = db2lin(float(p["sampler_gain_db"]))
            name = (self.sequence[self._seq_pos % len(self.sequence)]
                    if self.sequence else next(iter(bank)))
            if p.get("sampler_advance", True):
                self._seq_pos += 1
            ph = bank.get(name)
            if ph is None:
                ph = next(iter(bank.values()))
            target = self._shape_pitch(f0_t, p)
            zone = ph.pick(target)          # 挑最接近的采样区（4 个循环）
            ratio = target / zone.f0
            self._base_f0 = zone.f0
            v = self.player.trigger(zone.data, ratio, amp0,
                                    zone.loop_start, zone.loop_end,
                                    release_others=True)
            self._main_voice = v
            self._last_ratio = ratio
            self._last_phoneme = ph.name
            self._n_triggers += 1
            # 新音开始：先按单音处理，等 _poly_confirm 确认了双音再设 _in_double。
            # 不重置的话，一次双音之后 _in_double 永久为 True，之后所有单音都
            # 不跟音高、不换音节（用户报「单音也不准」就是它）。
            self._in_double = False
            self._poly_f0 = f0_t
            self._poly_stage = 1 if p.get("sampler_poly", True) else 0
            # 延后 8 块（~43ms）才做 poly 检测：onset 后马上测，双音 196+247
            # 会报成 [185,258]、主声部 _quick_f0 也才 164 —— 都是信号没稳住。
            # 43ms 后信号稳了，poly 才准（实测 196+247 → 193.4/249.0）。
            self._poly_countdown = 8

        elif f0_t > 0 and not self._in_double:
            # 主音声部跟音高（推弦、滑音、颤音）；次要声部不跟。
            # 双音时不跟：那时 YIN 报的是组合周期（220+330 报 110），跟了就往
            # 下跑一个八度 —— 而且会把 _poly_confirm 刚修正好的 ratio 盖回去。
            v = self._main_voice
            if v is not None and not v.releasing and self._base_f0 > 0:
                ratio = self._octave_ratio(self._shape_pitch(f0_t, p), self._base_f0)
                v.ratio = ratio
                self._last_ratio = ratio
                self._pitch_track_updates += 1

        # ---- 双音：延后检测 + 两次确认，然后触发第二声部 ----
        if self._poly_stage > 0:
            self._poly_countdown -= 1
            if self._poly_countdown <= 0 and self._poly_f0 > 0:
                self._poly_confirm(p, bank, db2lin(float(p["sampler_gain_db"])))

        vox = self.player.process(self.block)
        y = vox + x * float(p["sampler_dry_mix"])
        return self._post(y, p)

    # ------------------------------------------------------- fart（放屁，随机合成）
    def _fart_block(self, x: np.ndarray, p: dict) -> np.ndarray:
        self._last_mode = "fart"
        x = x * self.in_gain.next(db2lin(p["input_gain_db"]), self.block)

        # 音高检测（只用来给屁声一点音高跟随，不参与触发）
        self.pitch.push(x)
        f0, conf = self.pitch.detect()
        self._last_f0, self._last_conf = f0, conf

        # 电平 onset：触发只看电平（带冷却防连发）
        rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
        thr = db2lin(float(p["trigger_threshold_db"]))
        loud = rms > thr
        if self._fart_cool > 0:
            self._fart_cool -= 1

        if loud and not self._fart_open and self._fart_cool == 0:
            self._fart_open = True
            self._fart_cool = self._fart_cool_blocks
            wet = float(p.get("fart_wetness", 0.3))
            amp = db2lin(float(p.get("fart_gain_db", 0.0)))
            # 优先用真实屁声采样（按干湿度加权随机挑）；没有采样库才合成
            data = pick_fart(self.fart_bank, wet, self._rng)
            if data is None:
                data = synth_fart(self.sr, wet, self._rng)
            # 音高跟随：ratio = (f0/220)^跟随量。跟随量 0 = 不变调（纯随机屁），
            # 1 = 完全跟吉他音高（高把位屁更尖）；默认 0.3 → 只跟一点点。
            follow = float(p.get("fart_pitch_follow", 0.3))
            ratio = self._fart_ratio(f0, conf, follow)
            self._last_ratio = ratio
            # loop_start=0 / loop_end=0 → 不循环，播完这个屁就停
            v = self.player.trigger(data, ratio, amp, 0, 0, release_others=True)
            self._fart_voice = v
            self._n_triggers += 1
        elif not loud:
            self._fart_open = False

        # 正在响的那个屁：每块用最新 f0 更新 ratio（触发瞬间 f0 还没出来）
        v = self._fart_voice
        if v is not None and not v.releasing:
            follow = float(p.get("fart_pitch_follow", 0.3))
            r = self._fart_ratio(f0, conf, follow)
            v.ratio = r
            self._last_ratio = r

        y = self.player.process(self.block)
        y = y + x * float(p.get("sampler_dry_mix", 0.0))
        return self._post(y, p)

    @staticmethod
    def _fart_ratio(f0: float, conf: float, follow: float) -> float:
        """屁声的音高跟随量：ratio = (f0/220)^follow，限制在 0.7~1.5。"""
        if f0 <= 0 or conf <= 0.5 or follow <= 0.001:
            return 1.0
        # 参考 220Hz（女声基准）：高把位 base>1 → ratio>1，低把位反之
        base = float(np.clip(f0 / 220.0, 0.45, 3.5))
        return float(np.clip(base ** follow, 0.65, 1.55))

    # ----------------------------------------------------- vocoder（纯 DSP）
    def _vocoder_block(self, x: np.ndarray, p: dict) -> np.ndarray:
        self._last_mode = "vocoder"
        x = x * self.in_gain.next(db2lin(p["input_gain_db"]), self.block)
        x = self.gate.process(x, p["gate_threshold_db"])

        self.pitch.push(x)
        f0, conf = self.pitch.detect()
        self._last_f0, self._last_conf = f0, conf

        semis = float(p["pitch_semitones"])
        base_ratio = 2.0 ** (semis / 12.0)
        ratio = base_ratio

        amt = float(p["autotune_amount"])
        if amt > 0.001 and f0 > 0.0 and conf > 0.45:
            target = quantize_freq(f0 * base_ratio, p["autotune_scale"])
            tuned_ratio = target / f0 if target > 0 else base_ratio
            if 0.5 <= tuned_ratio / base_ratio <= 2.0:
                ratio = base_ratio + (tuned_ratio - base_ratio) * amt

        depth = float(p["vibrato_depth"])
        if depth > 1e-4:
            rate = float(p["vibrato_rate"])
            phase = self._vib_phase + rate * self.block / self.sr
            mid = 0.5 * (self._vib_phase + phase)
            self._vib_phase = phase % 1.0
            ratio *= 2.0 ** (depth * np.sin(2.0 * np.pi * mid) / 12.0)

        self._last_ratio = ratio
        y = self.vocoder.process(x, ratio, float(p["formant_ratio"]), self._eq(p))
        return self._post(y, p)

    # ------------------------------------------------------------- 共用后级
    def _post(self, y: np.ndarray, p: dict) -> np.ndarray:
        y = self.chorus.process(y, float(p["chorus_mix"]), float(p["chorus_rate"]))
        y = self.crush.process(y, float(p["crush_amount"]))
        y = self.reverb.process(y, float(p["reverb_mix"]), float(p["reverb_size"]))
        y = y * self.out_gain.next(db2lin(p["output_db"]), self.block)
        return self.limiter.process(y)

    # ---------------------------------------------------------------- 状态
    def reset(self) -> None:
        self.__init__(self.sr, self.block, self.n_fft)

    def dry_delay(self) -> int:
        return self.latency

    def telemetry(self) -> dict:
        lat = 0 if self._last_mode == "sampler" else self.latency
        return dict(
            f0=self._last_f0,
            conf=self._last_conf,
            ratio=self._last_ratio,
            semitones=12.0 * np.log2(self._last_ratio) if self._last_ratio > 0 else 0.0,
            latency_ms=1000.0 * lat / self.sr,
            engine_latency_samples=lat,
            mode=self._last_mode,
            phoneme=self._last_phoneme,
            triggers=self._n_triggers,
        )


def process_offline(engine: Engine, samples: np.ndarray, params: dict) -> np.ndarray:
    """离线跑一整段（用于渲染 wav / 自测）。输出与输入等长，已补偿引擎延迟。"""
    block = engine.block
    n = samples.shape[0]
    pad = engine.latency_for(params)
    x = np.concatenate([np.asarray(samples, dtype=np.float64), np.zeros(pad)])
    nblocks = int(np.ceil(x.shape[0] / block))
    total = nblocks * block
    if total > x.shape[0]:
        x = np.concatenate([x, np.zeros(total - x.shape[0])])
    out = np.empty(total)
    for b in range(nblocks):
        s = b * block
        out[s:s + block] = engine.process_block(x[s:s + block], params)
    return out[pad:pad + n]
