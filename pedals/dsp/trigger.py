"""音符触发：从吉他信号里判断"新弹了一个音"。

链路是 吉他 → QC → 声卡，所以输入可能已经过失真/压缩/混响：
  * 干净音色：电平会掉下去，靠"从无声到有声"判断最准；
  * 失真/压缩：电平不会掉，靠"音高跳变"或"电平上升"判断。

三条判据：
  1. 电平从无声变有声；
  2. 电平上升（连续弹同音时，每个新音的起音都会顶一下电平）；
  3. 音高跳变超过 jump_cents（失真音色下主要靠这条）。

两个必须处理的细节（都是实测踩出来的）：
  * **块 RMS 在低频上会剧烈起伏**（256 采样放不下 110Hz 的一个周期，实测块间
    波动 ±5dB）→ 所以电平先做指数平滑再比 rise，否则上升判据会疯狂误触。
  * **onset 发生在音头，但 f0 检测要等窗口填满（≈21ms）才有结果** → 以前 onset
    先挂起（pending）等 f0 才触发，但这 21ms 就是「不跟手」的来源。现在改为
    onset 立即触发：音高优先用当前 YIN，其次用上一音，engine 那边再兜底快速谱峰，
    YIN 稳定后每块修正。
"""
from __future__ import annotations

import numpy as np


class NoteTrigger:
    def __init__(self, sr: int = 48000, block: int = 256,
                 min_interval_ms: float = 55.0, jump_cents: float = 60.0,
                 pitch_conf: float = 0.5, rise_db: float = 3.0,
                 env_smooth: float = 0.35, pending_max_blocks: int = 14):
        self.sr = sr
        self.block = block
        self.min_interval = max(1, int(min_interval_ms / (1000.0 * block / sr)))
        self.jump_cents = jump_cents
        self.pitch_conf = pitch_conf
        self.rise_db = rise_db
        self.env_smooth = env_smooth
        self.pending_max = pending_max_blocks

        self.open = False
        self.cool = 0
        self.pending = False
        self.pending_age = 0
        self.cur_f0 = 0.0
        self.prev_f0 = 0.0
        self.loud = False
        self.env_db = -120.0
        self.env_prev = -120.0
        self._hist = [0.0, 0.0]

    def reset(self) -> None:
        self.open = False
        self.cool = 0
        self.pending = False
        self.pending_age = 0
        self.cur_f0 = 0.0
        self.prev_f0 = 0.0
        self.loud = False
        self.env_db = -120.0
        self.env_prev = -120.0
        self._hist = [0.0, 0.0]

    def process(self, x: np.ndarray, f0: float, conf: float,
                threshold_db: float, allow_jump: bool = True) -> tuple[bool, float]:
        """返回 (是否触发新音, 目标音高 Hz)。"""
        rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
        rms_db = 20.0 * np.log10(rms)
        # 指数平滑：块 RMS 在低频上波动太大，不平滑的话上升判据会误触
        self.env_db += self.env_smooth * (rms_db - self.env_db)
        loud = self.env_db > threshold_db
        self.loud = loud
        rise = self.env_db - self.env_prev
        self.env_prev = self.env_db

        # 音高中值平滑（2 帧 = 10.7ms）
        # 注意：hist 里可能还有 0（刚开始或刚静音）—— 必须把 0 滤掉再取中位，
        # 否则第一帧会变成 [0, 221] → 中位 110，音高直接错一半。
        if f0 > 0 and conf > self.pitch_conf:
            self._hist = self._hist[1:] + [f0]
        elif not loud:
            self._hist = [0.0, 0.0]
        vals = [h for h in self._hist if h > 0]
        f0_s = float(np.median(vals)) if vals else 0.0

        # 块间瞬时跳变（上一块 vs 这一块）—— 用来区分「推弦」和「弹了新音」：
        # 推弦是连续的（每块几 cents），换把位/新音是瞬间的（几百 cents）。
        # 以前用 cur_f0（当前音的基线）比，推一个全音就被当成新音，中间就会换声音。
        prev_f0 = self.prev_f0
        self.prev_f0 = f0_s

        # ---- 三条 onset 判据 ----
        onset = False
        if loud and not self.open:
            onset = True
        elif loud and rise > self.rise_db:
            onset = True
        elif (allow_jump and loud and f0_s > 0 and prev_f0 > 0
              and abs(1200.0 * np.log2(f0_s / prev_f0)) > self.jump_cents):
            # allow_jump=False 用在双音状态下：那时 YIN 报的是两音的组合周期
            # （165+220 会报 145），会被误判成「新音」多触发一次。
            onset = True

        if not loud:
            self.open = False

        if self.cool > 0:
            self.cool -= 1
            onset = False

        if onset:
            # onset 发生在音头，但 f0 要等窗口填满（≈21ms）才有 —— 先挂起，
            # 等 f0 可用才触发。立即触发会拿上一音/估频当音高，之后每块再突变
            # 修正，音头听起来是糊的（用户报「改双音后不清楚」）。
            self.pending = True
            self.pending_age = 0
            self.cool = self.min_interval
            self.open = True

        if self.pending:
            self.pending_age += 1
            if f0_s > 0:
                self.pending = False
                self.cur_f0 = f0_s
                return True, f0_s
            if self.pending_age > self.pending_max:
                self.pending = False
            return False, self.cur_f0

        if f0_s > 0 and loud:
            self.cur_f0 = f0_s
        return False, self.cur_f0
