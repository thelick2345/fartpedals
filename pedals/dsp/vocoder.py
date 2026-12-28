"""音高 / 共振峰 / 频响的核心变声器。

原理（STFT 相位声码器）：
  每一帧做 rfft，得到每个 bin 的幅度 |X| 与瞬时角频率 ω（用相位推进估计），
  然后做「频域重采样」——输出 bin k 取输入 bin k/r 的幅度，并把相位按 r·ω 推进。
  得到的效果是音高 × r，时长不变。这条路子的副产品是相位不完全连贯（有点
  "机器/电话"感），而这对哈基米/初音这种电音向的变声恰好是加分项。

为什么选它而不是时域 WSOLA/PSOLA：
  1) 低延迟：N=1024 @48k 只需 21ms（WSOLA 通常 40ms+）；
  2) 天然可以顺手做频域 EQ（低切/厚度/甜度/口腔共振峰），零额外延迟、零 EQ 相位失真；
  3) 天然可以顺手做共振峰独立位移（倒谱包络 warp）；
  4) 音高检测可以直接复用瞬时频率。

窗口是 period hann，hop = N/4，hann² 的 OLA 和恒为 1.5，所以合成端除以 1.5 即完美重建。
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


class VoiceVocoder:
    def __init__(self, sr: int = 48000, n_fft: int = 1024, hop: int = 256):
        if n_fft % hop != 0:
            raise ValueError("n_fft 必须是 hop 的整数倍")
        if n_fft != 4 * hop:
            raise ValueError("OLA 归一化常数 1.5 是按 hop = n_fft/4 推导的，必须 n_fft == 4 * hop")
        if n_fft > 1024:
            raise ValueError(
                "n_fft > 1024 时 identity phase locking 会锁到错误的谱峰"
                "（实测 2048/512 音高跑偏 -133 cents），请用 1024 或 512"
            )
        self.sr = sr
        self.n = n_fft
        self.hop = hop
        self.nbins = n_fft // 2 + 1

        # 分析/合成窗（period hann），OLA 归一化常数 = sum_window / hop = 1.5 (hop=N/4)
        self.win = np.hanning(n_fft + 1)[:-1]
        # hann² 在 hop = N/4 下的 overlap-add 恒等于 1.5，所以合成端除以 1.5 即完美重建
        self.ola_scale = 1.0 / 1.5

        self.k = np.arange(self.nbins, dtype=np.float64)
        self.omega = TWO_PI * self.k * hop / n_fft  # 每 hop 的期望相位推进

        self.frame = np.zeros(n_fft)
        self.ola = np.zeros(n_fft)      # 合成重叠累加缓冲
        self.prev_ph = np.zeros(self.nbins)
        self.out_ph = np.zeros(self.nbins)
        self.pitch_s = 1.0              # 平滑后的移调比
        self.formant_s = 1.0
        self.q_max = 96                 # 倒谱 lifter 截断（≈500Hz 包络分辨率）
        self._zero = np.zeros(self.nbins)
        # 实测延迟 = n_fft - hop（r=1 时重建误差为 0）
        self.latency = n_fft - hop
        self.window_ms = 1000.0 * n_fft / sr

    # ---------------------------------------------------------------- helpers
    def _resample_bins(self, arr: np.ndarray, ratio: float) -> np.ndarray:
        """取 arr[k / ratio]，线性插值，越界补 0。ratio>1 => 频率上移。"""
        src = self.k / ratio
        i0 = np.floor(src).astype(np.int64)
        valid = i0 < self.nbins - 1
        np.clip(i0, 0, self.nbins - 2, out=i0)
        frac = np.clip(src - i0, 0.0, 1.0)
        out = arr[i0] * (1.0 - frac) + arr[i0 + 1] * frac
        out[~valid] = 0.0
        return out

    def _envelope(self, mag: np.ndarray) -> np.ndarray:
        """倒谱平滑求谱包络（保留低 quefrency 成分）。"""
        logm = np.log(mag + 1e-10)
        cep = np.fft.irfft(logm, self.n)
        q = self.q_max
        cep[q:self.n - q + 1] = 0.0
        return np.exp(np.fft.rfft(cep)).real

    # ------------------------------------------------------------------ main
    def process(
        self,
        x: np.ndarray,
        pitch_ratio: float = 1.0,
        formant_ratio: float = 1.0,
        eq_mag: np.ndarray | None = None,
        phase_lock: bool = True,
    ) -> np.ndarray:
        """处理一个 hop 长度的块，返回同样长度的块（延迟 = n_fft）。"""
        hop = self.hop
        n = self.n
        if x.shape[0] != hop:
            raise ValueError(f"需要 {hop} 采样，收到 {x.shape[0]}")

        # 参数平滑（每 hop 一步，时间常数约 3 hop ≈ 16ms）
        self.pitch_s += (pitch_ratio - self.pitch_s) * 0.28
        self.formant_s += (formant_ratio - self.formant_s) * 0.28
        r = self.pitch_s
        f = self.formant_s

        # ---- 分析 ----
        self.frame[:-hop] = self.frame[hop:].copy()
        self.frame[-hop:] = x
        spec = np.fft.rfft(self.frame * self.win)
        mag = np.abs(spec)
        ph = np.angle(spec)

        # 瞬时角频率（rad/sample）
        dphi = ph - self.prev_ph - self.omega
        dphi -= TWO_PI * np.round(dphi / TWO_PI)
        inst = (self.omega + dphi) / hop
        self.prev_ph = ph

        # ---- 音高位移（频域重采样 + 相位推进）----
        if abs(r - 1.0) < 1e-4:
            mag_s = mag
            self.out_ph = ph.copy()          # r=1 时直接用分析相位，完美重建
        else:
            mag_s = self._resample_bins(mag, r)
            inst_s = self._resample_bins(inst, r)
            self.out_ph += inst_s * r * hop
            if phase_lock:
                mag_s, self.out_ph = self._phase_lock(mag_s, ph, r)

        # ---- 共振峰独立位移（倒谱包络 warp）----
        if abs(f - 1.0) > 1e-3:
            env = self._envelope(mag_s)
            detail = mag_s / (env + 1e-12)
            env_w = self._resample_bins(env, f)
            mag_s = detail * env_w

        # ---- 频响（EQ）----
        if eq_mag is not None:
            mag_s = mag_s * eq_mag

        # ---- 合成 ----
        y_frame = np.fft.irfft(mag_s * np.exp(1j * self.out_ph), n) * self.win
        self.ola[:] += y_frame * self.ola_scale
        out = self.ola[:hop].copy()
        self.ola[:-hop] = self.ola[hop:].copy()
        self.ola[-hop:] = 0.0
        return out

    # ------------------------------------------------------- identity locking
    def _phase_lock(self, mag_s, ph, r):
        """把每个谱峰邻域内的 bin 锁到峰的相位关系上（Laroche & Dolson 思路）。

        不做这一步的话，重采样后 bin 之间的相对相位是乱的，声音会糊成一片；
        做了之后峰的瞬态形状能保住，仍然有电音味但不"散"。
        """
        nb = self.nbins
        m = mag_s
        # 局部极大值 = 谱峰
        peaks = np.nonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]))[0] + 1
        if peaks.size == 0:
            return mag_s, self.out_ph
        # 每个 bin 归属最近的峰
        idx = np.searchsorted(peaks, self.k)
        idx = np.clip(idx, 1, peaks.size) - 1
        right = np.clip(idx + 1, 0, peaks.size - 1)
        left = idx
        pl = peaks[left]
        pr = peaks[right]
        nearest = np.where(np.abs(self.k - pl) <= np.abs(self.k - pr), pl, pr)

        # 分析端重采样后的相位（用于取峰邻域内的相对相位）
        ph_s = self._resample_bins(ph, r)
        d = ph_s - ph_s[nearest]
        d -= TWO_PI * np.round(d / TWO_PI)
        locked = self.out_ph[nearest] + d
        # 只在峰能量范围内锁，避免把噪声区的相位乱搬
        thr = m[nearest] * 0.02
        mask = m > thr
        new_ph = np.where(mask, locked, self.out_ph)
        return mag_s, new_ph


# ------------------------------------------------------------------ EQ 响应
def build_eq_curve(
    sr: int = 48000,
    n_fft: int = 1024,
    hpf_freq: float = 150.0,
    body_db: float = 0.0,
    presence_db: float = 0.0,
) -> np.ndarray:
    """在频域直接合成幅度响应（零相位，不引入额外延迟）。

    hpf_freq : 高通（清唱人声要切掉吉他的低频，否则听着不"幼"）
    body_db  : 200-400Hz 附近的厚度搁架
    presence_db : 2.5-6kHz 的甜/亮搁架
    """
    nbins = n_fft // 2 + 1
    f = np.linspace(0.0, sr / 2.0, nbins)
    f[0] = 1e-3
    mag = np.ones(nbins)

    # 2 阶（-12dB/oct）高通，用幅度平方的变形保证零相位
    hp = (f / hpf_freq) ** 2 / np.sqrt((f / hpf_freq) ** 4 + 1.0 / 1.0)
    hp = 1.0 / np.sqrt(1.0 + (hpf_freq / f) ** 4)
    mag *= hp

    # 厚度：中心 320Hz 的宽峰
    if body_db:
        g = 10 ** (body_db / 20.0) - 1.0
        mag *= 1.0 + g / (1.0 + ((f - 320.0) / 260.0) ** 2)

    # 甜度/亮：2.5k 往上逐渐起来的搁架
    if presence_db:
        g = 10 ** (presence_db / 20.0) - 1.0
        shelf = 1.0 / (1.0 + (2500.0 / f) ** 3)
        mag *= 1.0 + g * shelf

    return mag
