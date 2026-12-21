"""Bek 流式推理管线（P2-8 LiveKit 最小闭环用，也用于 P2 时延测试）。

一个 BekStream 实例 = 一路通话：
  push(user_chunk, agent_chunk) 每 192ms 调一次（16k float32 恰 CHUNK_SAMPLES），
  返回最近 3 帧的 P(interrupt)（np (3,)）。
内部：流式 AEC（bek/aec_stream.py，可选）→ SenseVoice 编码 ×2 流 → 延迟余弦
（agent 帧历史）→ 韵律（拖尾 160ms 滚动缓冲）→ GRU 增量步。

  python -I pipeline.py --ckpt ../runs/bek_v110/head_last.pt   # 离线回放自检
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aec_stream import StreamAEC  # noqa: E402
from model_v1 import CHUNK_SAMPLES, FRAMES_PER_CHUNK, StreamBek  # noqa: E402
from prosody import WIN as PROS_WIN, prosody_frames_at  # noqa: E402

SR = 16000
FRAME_CENTERS_S = [0.035, 0.095, 0.155]


class BekStream:
    """定稿配置（收敛项 1）：__init__ 默认值 = bek/config.py 定稿档。

    门参数的单一事实源是同目录 config.py；本类默认值与之保持一致（E4 + 两级门：
    span 2.0 / trail 0.5 / post 窗开）。评测脚本显式传参覆盖默认（历史口径不受影响）。
    部署入口用 from_config() 直接从 config.py 构造，避免参数漂移。
    """

    def __init__(self, device: str, ckpt: str, prosody_dim: int = 4, use_aec: bool = True,
                 batch_encode: bool = True, spk_net=None, enroll: np.ndarray | None = None,
                 spk_hist_s: float = 4.0,
                 sym_net=None, sym_span: float = 2.0, sym_gate: float = 0.2,
                 sym_win: float = 0.5, sym_hist_s: float = 6.0,
                 spk_gate_stop: float | None = None,
                 spk_trail_s: float = 0.5, sym_trail_s: float = 0.5,
                 resolve_post: bool = True, sym_k: int = 1,
                 spk_net2=None, spk_gate2: float | None = None, win2_s: float = 2.0,
                 onset_guard: float = 0.5,
                 stop_mode: str = "gate", acoustic_k: int | None = None,
                 echo_corr_thr: float | None = None, echo_max_lag: float = 0.35):
        self.model = StreamBek(device, prosody_dim=prosody_dim)
        self.head = self.model.head
        sd = torch.load(ckpt, map_location="cpu")
        self.head.load_state_dict(sd["head"])
        self.head.eval()
        self.device = device
        self.aec = StreamAEC() if use_aec else None
        self.batch_encode = batch_encode  # user+agent 合批编码（一次前向，~2×快）
        self.h = torch.zeros(2, 1, 256, device=device)       # GRU hidden
        self.ha_hist = torch.zeros(1, 8, 512, device=device)  # agent 帧历史（余弦滞后）
        self.u_hist = np.zeros(0, np.float32)
        self.a_hist = np.zeros(0, np.float32)
        # 说话人门控（m3v21 双门的部署形态）：spk_net=None 即无门。
        # 懒计算——push 只缓冲（AEC 后的）用户音频，wespeaker 前向推迟到
        # spk_sim()，只在头部触发时才花这一次钱（声纹 CPU ~103ms/chunk，
        # 每帧都算不可行）。
        self.spk_net = spk_net
        self._e_reg = None
        self.spk_hist_s = spk_hist_s
        self.spk_hist = np.zeros(0, np.float32)
        if spk_net is not None and enroll is not None:
            self.set_enroll(enroll)
        # sym 慢路径（m3v21/m3v22 双门的 stop 段）：duck-then-stop——触发先 duck
        # （cross 门即时拦旁人），stop 决定延后 span/2（sym 特征吃未来音频）。
        # pending 存 duck 时刻；到点后用 sym_hist 回放算触发帧窗内 sim，过门才确认。
        self.sym_net = sym_net
        self.sym_span = sym_span                  # 须与 sym_net 的 centering_span 一致
        self.sym_gate = sym_gate
        self.sym_win = sym_win
        self.sym_hist_s = sym_hist_s
        self.sym_hist = np.zeros(0, np.float32)
        self._e_sym = None
        self.pending = []                         # 待确认的 (t_duck,)
        self.stops = []                           # 已确认 stop 的 t_duck
        self.t_now = 0.0
        self._audio_end = 0.0                     # 真实音频时钟（t_now 虚增不影响）
        # stop 确认时的 cross 门限（m3v25 两级门）：duck 用低门限 gc_low 即时放行，
        # stop 在 _resolve 时补查 cross sim ≥ spk_gate_stop——确认时刻语音已充足，
        # 门限可比 duck 严。None = stop 只靠 sym 门（m3v23 行为）。
        self.spk_gate_stop = spk_gate_stop
        # 声纹拖尾窗（m3v28）：frame_sims 的 trail 决定「sim 反映多远的历史」。1.5s
        # 会让门在注册者刚说完话后被击穿——babble 顶上来的时刻，sim 读的是语音尾巴
        # 的惯性（chorus 安静窗 stop 误触发 50% 的机制，m3v27 诊断）。0.5s 时注册者
        # p10 0.261 / babble max 0.168，分离完好。
        self.spk_trail_s = spk_trail_s
        self.sym_trail_s = sym_trail_s
        # 确认门窗口方向（m3v28）：False=[t-sym_win, t]（m3v25 口径，回看 duck 前）；
        # True=[t+0.1, t+sym_win]（duck 后）——真打断用户 duck 后继续说，假触发 duck
        # 后只剩 babble，「确认时刻语音充足」本意即查当下。
        self.resolve_post = resolve_post
        # 多帧声纹一致性（m3v31）：stop 确认需窗内 ≥sym_k 帧 sym-sim 过门（k=1 =
        # 单帧 max，m3v28 前行为）。MUSAN 诊断显示 4/5 击穿样本 sym p50 低于门限、
        # 只有瞬时单帧越线——k-of-n 专修这类瞬时击穿，持续高（真 EER 对）修不了。
        self.sym_k = sym_k
        # 解算窗落盘（评测专用）：设为 list 则每次解算 append (t, ts, w, xw)，
        # 供离线扫 sym_k / 分位数规则（生产勿开，无限增长）。
        self.win_dump = None
        # 第二说话人确认门（m3v34，决策项 6 选项②）：spk_net2 = 与 spk_net/sym_net
        # 异构的说话人模型（如 ECAPA），接口 sim(enroll_wav, win_wav) -> float|None。
        # 只在 _resolve（duck+lag 解算时刻）对每个 due pending 的上行窗
        # [t+lag-win2_s, t+lag] 跑一次 embed 余弦——不在热路径，成本 = 每 pending
        # 一次前向。stop 确认 = sym ∧ cross ∧ v ≥ spk_gate2；v=None（窗过短/静音）
        # 视为通过（保检出优先）。win2_dump 落盘 (t, v, ok_sym, ok_x) 供离线扫门。
        self.spk_net2 = spk_net2
        self.spk_gate2 = spk_gate2
        self.win2_s = win2_s
        self._enroll_wav = None
        self.win2_dump = None
        # agent 起播沿 + 保护窗（回声自打断防护，见 decide；config.ONSET_GUARD）
        self.onset_guard = onset_guard
        self._agent_onset = None                  # 最近一次 agent 静音→有声沿时刻
        self._agent_active = False
        # v2-2（H2-1）stop 与说话人门解耦：stop_mode="acoustic" 时 stop = 纯声学
        # 确认——确认窗 [t+0.1, t+sym_win] 内头 P(interrupt) k-of-n 过 thr（AEC 后
        # 仍在说话、持续够长），不再查 sym/cross/ECAPA 门（旁人要不要回应交给下游
        # Jev/LLM）。声纹改软字段：decide 触发时照算 sim 但不拦截，随 duck 事件输出。
        # "gate" = v1 定稿行为（sym ∧ cross ∧ ECAPA），评测历史口径不受影响。
        # 声学确认无需 sym 的未来音频（centering span），lag 缩短为 sym_win+0.2
        # （头帧中心滞后 chunk 末 ~37ms，0.7s 足以覆盖窗尾）。
        assert stop_mode in ("gate", "acoustic")
        self.stop_mode = stop_mode
        self.acoustic_k = acoustic_k if acoustic_k is not None else sym_k
        self.p_hist = []                         # (chunk_end_t, 3 帧 P)——声学确认窗回放
        self._pu_hist = []                       # (chunk_end_t, 用户流韵律 3×4)——duck 摘要（INTERFACE v2）
        # 回声相关性检查（v2-验收 P0-1 修法 a）：stop 声学确认过后，再查确认窗的
        # 原始上行（AEC 前）与 agent 参考在延迟 [0, echo_max_lag] 上的最大 Pearson
        # 相关——AEC 残余单独触发确认窗时上行 ≈ g·ref(t−d)，相关 ≈1；真人语音与
        # 参考不相关，被语音能量稀释。这是回声源检测（Bek 本职），不是说话人门，
        # 不查 sym/cross/ECAPA，不改 H2 边界。echo_corr_thr=None 关闭（旧行为）。
        self.echo_corr_thr = echo_corr_thr
        self.echo_max_lag = echo_max_lag
        self._raw_hist = np.zeros(0, np.float32)   # AEC 前上行（回声检查用）
        self._ref_hist = np.zeros(0, np.float32)   # agent 参考（同上）
        self.echo_dump = None                      # 评测用：(t_duck, corr|None, 抑制?)
        self._spk_onset = None                   # 当前用户语音段起点（seg_dur 软字段）
        self._sil = 0                            # 连续静音 chunk 计数
        self._thr = 0.35                         # decide 记录的触发门限（声学确认共用）
        if sym_net is not None and enroll is not None:
            self._e_sym = sym_net.embed(enroll)

    @classmethod
    def from_config(cls, device: str, ckpt: str, spk_net=None, sym_net=None, **kw):
        """按 bek/config.py 定稿配置构造（收敛项 1：config.py 是参数单一事实源）。

        spk_net/sym_net 由调用方创建（需要指定 GPU 与 SpeakerNet 口径），
        其余门参数全部取 config.py；显式 kw 可覆盖（如评测脚本跑非定稿档）。
        """
        import config as bc
        params = dict(sym_span=bc.SYM_SPAN, sym_gate=bc.GS, sym_win=bc.SYM_WIN,
                      resolve_post=bc.RESOLVE_POST, sym_k=bc.SYM_K,
                      spk_trail_s=bc.TRAIL_S, sym_trail_s=bc.TRAIL_S,
                      onset_guard=bc.ONSET_GUARD,
                      stop_mode=bc.STOP_MODE, acoustic_k=bc.ACOUSTIC_K,
                      echo_corr_thr=bc.ECHO_CORR_THR, echo_max_lag=bc.ECHO_MAX_LAG)
        params.update(kw)
        if spk_net is not None and "spk_gate_stop" not in kw:
            params["spk_gate_stop"] = bc.GC_STOP
        return cls(device, ckpt, prosody_dim=4, spk_net=spk_net,
                   sym_net=sym_net, **params)

    def set_enroll(self, wav: np.ndarray) -> None:
        """注册说话人。cross 模式同时设定中心化均值（时不变、纯因果）。"""
        if self.spk_net.cross:
            self.spk_net.set_cross_mean(wav)
        self._e_reg = self.spk_net.embed(wav)
        self._enroll_wav = wav                      # 第二确认门需要原始注册波形

    def spk_sim(self) -> float | None:
        """最近一帧的注册余弦（触发时调；约一次 wespeaker 前向）。"""
        if self.spk_net is None or self._e_reg is None:
            return None
        sims = self.spk_net.frame_sims(self.spk_hist, self._e_reg,
                                       trail_s=self.spk_trail_s)
        return float(sims[-1]) if len(sims) else None

    def decide(self, probs: np.ndarray, thr: float, spk_gate: float | None = None):
        """对 push 返回的 3 帧 P(interrupt) 应用双门。返回 (fire_idx, sim)：
        fire_idx = 过 thr 且（有门时）spk_sim()≥spk_gate 的帧序号；sim 只在
        计算过时非 None。P 超门但声纹不过 → 假触发被拦下（m3v21 拦旁人路径）。
        agent 起播后 onset_guard 秒内不触发（回声自打断防护：AEC 锁定需要
        ~0.5s，窗口内自己的 TTS 起音会直接触发头——FD-Bench 模拟 det/bc/时延
        零损失、SI 1.0%→0.34%）。带 sym_net 时过门触发自动入 pending（duck），
        stop 由 _resolve 延迟确认。
        v2-2 acoustic：spk_gate 传 None 时 duck 不再被声纹拦——触发即 duck，
        sim 照算作软字段（speaker_sim）随事件输出，不进决策。"""
        self._thr = thr
        if self._agent_onset is not None and self.t_now - self._agent_onset < self.onset_guard:
            return np.array([], dtype=int), None     # 起播保护窗
        cand = np.where(probs > thr)[0]
        if len(cand) == 0:
            return cand, None
        sim = None
        if self.spk_net is not None:
            if spk_gate is not None:
                sim = self.spk_sim()
                if sim is not None and sim < spk_gate:
                    return np.array([], dtype=int), sim
            elif self.stop_mode == "acoustic" and self._e_reg is not None:
                sim = self.spk_sim()                 # 软字段：算了不拦
        if self.sym_net is not None or self.stop_mode == "acoustic":
            # duck 时刻 = 本 chunk 触发帧中心（帧 i 中心 = chunk 末 −0.157+i·0.06s）
            self.pending.append(self.t_now - 0.157 + cand[0] * 0.06)
        return cand, sim

    def _echo_probe(self, t: float) -> tuple[float | None, bool]:
        """回声检查探针。返回 (corr, uplink_quiet)：

        - corr = 确认窗原始上行 vs agent 参考在延迟 [0, echo_max_lag] 的最大
          Pearson 相关（None = 无法判定：历史不足 / 参考近静音）。
        - uplink_quiet = 确认窗上行 RMS < 1e-4（≈−80dBFS）。真人在这个能量下
          不可能存在——头在近静音上触发只能是自己（AEC 残余/数值噪声），
          m4v2 echo 标定实测 1/7 SI 例正是此形态（track 静音段 + 头幻觉）。

        抑制规则（_resolve）：uplink_quiet 或 corr ≥ echo_corr_thr → 不 stop。"""
        lo, hi = ((t + 0.1, t + self.sym_win) if self.resolve_post
                  else (t - self.sym_win, t + 0.001))
        n_keep = len(self._raw_hist)
        r0 = self._audio_end - n_keep / SR
        i0, i1 = int(round((lo - r0) * SR)), int(round((hi - r0) * SR))
        n = i1 - i0
        if i0 < 0 or n < int(0.1 * SR):
            return None, False                       # 历史不足/窗过短 → 放行
        up = self._raw_hist[i0:i1].astype(np.float64)
        if float(np.sqrt((up ** 2).mean())) < 1e-4:
            return None, True                        # 上行近静音：无真人 → 抑制
        lag_n = int(self.echo_max_lag * SR)
        a0 = i0 - lag_n
        if a0 < 0:
            return None, False
        ref = self._ref_hist[a0:i1].astype(np.float64)
        if len(ref) < n or float(np.sqrt((ref ** 2).mean())) < 1e-3:
            return None, False                       # agent 没在播 → 无回声
        up = up - up.mean()
        un = float(np.sqrt((up ** 2).sum()))
        if un < 1e-9:
            return None, True                         # 去均值后零能量：同近静音
        m = len(ref) - n + 1                         # = lag_n + 1
        size = 1 << int(np.ceil(np.log2(len(ref) + n)))
        fr = np.fft.rfft(ref, size)
        fu = np.fft.rfft(up[::-1], size)
        conv = np.fft.irfft(fr * fu, size)
        xc = conv[n - 1:n - 1 + m]                   # xc[L] = Σ up[i]·ref[i+L]
        cs = np.concatenate([[0.0], np.cumsum(ref)])
        cs2 = np.concatenate([[0.0], np.cumsum(ref * ref)])
        idx = np.arange(m)
        s = cs[idx + n] - cs[idx]                    # 每延迟窗的 ref 和
        s2 = cs2[idx + n] - cs2[idx]
        var = s2 - s * s / n
        # 延迟窗内参考近静音（agent 段间停顿等）：分母趋 0 会把 FFT 数值噪声
        # 放大成天文数字相关（标定实测 1.5e5）——该延迟不可能承载回声，置 0
        ok = var > n * 1e-6                          # 窗 RMS > 1e-3（与段门同阈）
        corr = np.where(ok, (xc - s * up.sum() / n) /
                        (un * np.sqrt(np.maximum(var, 1e-30))), 0.0)
        return float(np.max(np.abs(corr))), False

    def _resolve(self):
        """stop 确认（duck 后延迟解算）。两模式：
        acoustic（v2-2/H2-1）：纯声学确认——确认窗内头 P(interrupt) k-of-n 过 thr
        （AEC 后仍在说话、持续够长），不查任何声纹门（旁人归属下游定）。
        声学无需 sym 的未来音频，lag = sym_win+0.2（0.7s）而非 span/2+0.2。
        gate（v1 定稿）：sym 门 ∧ cross 补查 ∧ ECAPA 第二门，lag = span/2+0.2。
        窗口：resolve_post=False → [t-win, t]（m3v25 回看）；True → [t+0.1, t+win]
        （m3v28 duck 后——真打断此刻仍在说，假触发只剩 babble）。
        到点即批处理所有 due 事件，一次 frame_sims 前向共享。"""
        if not self.pending:
            return
        if self.stop_mode == "acoustic":
            lag = self.sym_win + 0.2
            due = [t for t in self.pending if self.t_now >= t + lag]
            for t in due:
                lo, hi = ((t + 0.1, t + self.sym_win + 0.001) if self.resolve_post
                          else (t - self.sym_win, t + 0.001))
                # p_hist 帧中心 = 所在 chunk 末 −0.157 + i·0.06s（与 decide 同网格）
                vals = sorted(float(p) for te, ps in self.p_hist
                              for i, p in enumerate(ps)
                              if lo <= te - 0.157 + i * 0.06 <= hi)
                k = min(self.acoustic_k, len(vals))
                if k and vals[-k] > self._thr:
                    corr, quiet = self._echo_probe(t)
                    # 总开关 None = 完全旧行为（含 quiet 规则一并关，保证可逆）
                    supp = bool(self.echo_corr_thr is not None
                                and (quiet or (corr is not None
                                               and corr >= self.echo_corr_thr)))
                    if self.echo_dump is not None:
                        self.echo_dump.append(
                            (round(float(t), 3),
                             None if corr is None else round(float(corr), 4),
                             supp))
                    if not supp:
                        self.stops.append(t)
                self.pending.remove(t)
            return
        if self.sym_net is None or self._e_sym is None:
            return
        lag = self.sym_span / 2 + 0.2
        due = [t for t in self.pending if self.t_now >= t + lag]
        if not due:
            return
        sims = self.sym_net.frame_sims(self.sym_hist, self._e_sym,
                                      trail_s=self.sym_trail_s)
        xsims = None
        if self.spk_gate_stop is not None and self.spk_net is not None and \
                self._e_reg is not None:
            xsims = self.spk_net.frame_sims(self.sym_hist, self._e_reg,
                                            trail_s=self.spk_trail_s)
        n = len(sims)
        # 缓冲区首帧的绝对时刻：用真实音频时钟（末尾 t_now+=lag 强制解算时，
        # t_now 已虚增，用它会对齐错 1.2s——m3v23 末尾 pending 的窗一直查错位）
        buf_t0 = self._audio_end - (n // FRAMES_PER_CHUNK) * (CHUNK_SAMPLES / SR)
        ts = np.array([buf_t0 + c * (CHUNK_SAMPLES / SR) + (i * 60 + 35) / 1000
                       for j in range(n) for c, i in [divmod(j, FRAMES_PER_CHUNK)]])
        for t in due:
            if self.resolve_post:
                lo = np.searchsorted(ts, t + 0.1)
                hi = np.searchsorted(ts, t + self.sym_win + 0.001)
            else:
                lo = np.searchsorted(ts, t - self.sym_win)
                hi = np.searchsorted(ts, t + 0.001)
            w = sims[lo:hi]
            if self.win_dump is not None:
                self.win_dump.append((float(t), ts[lo:hi].copy(),
                                      w.copy(),
                                      None if xsims is None else xsims[lo:hi].copy()))
            # k-of-n：第 k 大帧过门（k=1 退化为 max，与 m3v28 前位级一致）
            ok = len(w) and float(np.sort(w)[-min(self.sym_k, len(w))]) > self.sym_gate
            if ok and xsims is not None:
                ok = float(xsims[lo:hi].max()) >= self.spk_gate_stop
            ok_sym = bool(ok)
            ok_x = True if xsims is None else bool(
                len(xsims[lo:hi]) and float(xsims[lo:hi].max()) >= self.spk_gate_stop)
            # 第二确认门（m3v34）：pending 窗结束（t+lag）前 win2_s 秒的上行音频，
            # 异构模型 embed 余弦。v=None（窗过短/静音）→ 放行（保检出优先）。
            v = None
            if ok and self.spk_net2 is not None and self._enroll_wav is not None:
                buf = self.sym_hist
                b_t0 = self._audio_end - len(buf) / SR
                wl = max(t + lag - self.win2_s, b_t0)
                wh = min(t + lag, self._audio_end)
                if wh - wl > 0.5:
                    v = self.spk_net2.sim(
                        self._enroll_wav, buf[int((wl - b_t0) * SR):int((wh - b_t0) * SR)])
                if v is not None and self.spk_gate2 is not None:
                    ok = v >= self.spk_gate2
            if self.win2_dump is not None:
                self.win2_dump.append((float(t), None if v is None else round(float(v), 4),
                                      ok_sym, ok_x))
            if ok:
                self.stops.append(t)
            self.pending.remove(t)

    @torch.no_grad()
    def push(self, user: np.ndarray, agent: np.ndarray) -> np.ndarray:
        """user/agent：恰 CHUNK_SAMPLES 的 16k 波形。返回 3 帧 P(interrupt)。"""
        assert len(user) == CHUNK_SAMPLES and len(agent) == CHUNK_SAMPLES
        self.t_now += CHUNK_SAMPLES / SR
        self._audio_end = self.t_now
        ar = float(np.sqrt((agent.astype(np.float64) ** 2).mean()))
        if ar > 0.01 and not self._agent_active:   # 静音→有声沿：起播
            self._agent_onset = self.t_now
            self._agent_active = True
        elif ar < 0.01:
            self._agent_active = False
        # 回声检查的原始缓冲（AEC 前）：确认窗最远回看 lag+sym_win+max_lag ≈ 1.55s，
        # 与 sym_hist 同留 6s 绰绰有余
        self._raw_hist = np.concatenate([self._raw_hist, user])[-int(self.sym_hist_s * SR):]
        self._ref_hist = np.concatenate([self._ref_hist, agent])[-int(self.sym_hist_s * SR):]
        if self.aec is not None:
            user = self.aec.process(user, agent)
        # 用户语音段跟踪（INTERFACE v2 duck 软字段 seg_dur）：AEC 后 RMS 过门
        # 5e-3（≈−23dB，噪声/残余之上）记段起点，连续 2 chunk（0.38s）静音判段结束
        ur = float(np.sqrt((user.astype(np.float64) ** 2).mean()))
        if ur > 5e-3:
            if self._spk_onset is None:
                self._spk_onset = self.t_now - CHUNK_SAMPLES / SR
            self._sil = 0
        else:
            self._sil += 1
            if self._sil >= 2:
                self._spk_onset = None
        uc = torch.from_numpy(np.ascontiguousarray(user))
        ac = torch.from_numpy(np.ascontiguousarray(agent))
        if self.batch_encode:
            hu, ha = self.model.encode_chunks([uc, ac])      # (3,512) × 2，合批
        else:
            hu = self.model.encode_chunks([uc])[0]           # (3,512)
            ha = self.model.encode_chunks([ac])[0]
        self.ha_hist = torch.cat([self.ha_hist, ha.unsqueeze(0)], 1)[:, -8:]
        feats = [self.head.proj_u(hu).unsqueeze(0), self.head.proj_a(ha).unsqueeze(0)]
        for d in self.head.LAGS:
            k = 5 + torch.arange(FRAMES_PER_CHUNK) - d
            feats.append(torch.nn.functional.cosine_similarity(
                hu, self.ha_hist[0, k], dim=-1, eps=1e-6).unsqueeze(0).unsqueeze(-1))
        if self.head.p_dim > 0:
            self.u_hist = np.concatenate([self.u_hist, user])[-PROS_WIN - CHUNK_SAMPLES:]
            self.a_hist = np.concatenate([self.a_hist, agent])[-PROS_WIN - CHUNK_SAMPLES:]
            off = len(self.u_hist) / SR - CHUNK_SAMPLES / SR
            if self.spk_net is not None:
                # frame_sims 拖尾窗 1.5s + resnet ±150ms 感受野，4s 绰绰有余；
                # 按 chunk 对齐截断（frame_sims 内部 n_chunk 取整）
                keep = int(self.spk_hist_s * SR) // CHUNK_SAMPLES * CHUNK_SAMPLES
                self.spk_hist = np.concatenate([self.spk_hist, user])[-keep:]
            if self.sym_net is not None:
                keep = int(self.sym_hist_s * SR) // CHUNK_SAMPLES * CHUNK_SAMPLES
                self.sym_hist = np.concatenate([self.sym_hist, user])[-keep:]
                self._resolve()
            if self.stop_mode == "acoustic" and self.pending:
                # v2-2：声学确认解算（无 sym_net 时也要跑；sym_net 在时上面已调）
                self._resolve()
            pu = torch.from_numpy(prosody_frames_at(self.u_hist,
                 [off + t for t in FRAME_CENTERS_S])).unsqueeze(0).to(self.device)
            pa = torch.from_numpy(prosody_frames_at(self.a_hist,
                 [off + t for t in FRAME_CENTERS_S])).unsqueeze(0).to(self.device)
            feats += [pu, pa]
        x = self.head.fuse(torch.cat(feats, -1))
        o, self.h = self.head.gru(x, self.h)
        logits = self.head.out(o)
        probs = logits.softmax(-1)[0, :, 2].cpu().numpy()
        if self.stop_mode == "acoustic":
            # v2-2：头输出历史（声学确认窗回放）。截断到 sym_hist_s 同长度，
            # 最远回看 lag+sym_win = 1.2s，6s 绰绰有余。
            self.p_hist.append((self.t_now, probs.tolist()))
            while self.p_hist and self.p_hist[0][0] < self.t_now - self.sym_hist_s:
                self.p_hist.pop(0)
        # 韵律历史（INTERFACE v2 duck 软字段）：留 GPU 不同步，duck 时刻才换回 CPU
        if self.head.p_dim > 0:
            self._pu_hist.append((self.t_now, pu.detach()))
            del self._pu_hist[:-5]                # 近 5 chunk ≈ 0.96s
        return probs

    def prosody_snapshot(self) -> dict | None:
        """duck 时刻的韵律摘要（软字段给 Jev 仲裁，INTERFACE v2 §1）。只在
        duck 事件时调——这里才有 CPU 同步（一次 .cpu()），不进逐 chunk 热路径。
        字段（prosody.py 口径）：rms = log-RMS [-2,2]（升=能量升，打断侧偏高）；
        conf = 周期性强度 [0,1]；f0 = log2(f0/110)/2（0 = 未浊化）；*_delta =
        近 ~0.9s 的走向（rms 升调 + f0 上行 = 真打断侧韵律；附和常平/降）。"""
        if not self._pu_hist:
            return None
        arr = torch.cat([p for _, p in self._pu_hist]).reshape(-1, 4).cpu().numpy()
        last = arr[-1]
        return dict(rms=round(float(last[0]), 3), conf=round(float(last[1]), 3),
                    f0=round(float(last[2]), 3),
                    f0_soft=round(float(last[3]), 3),
                    rms_delta=round(float(arr[-1, 0] - arr[0, 0]), 3),
                    f0_delta=round(float(arr[-1, 2] - arr[0, 2]), 3))


def main():
    """离线回放自检：整段前向 vs 增量 push 逐帧对齐（GRU 严格因果应一致）。"""
    import argparse
    import sys

    sys.path.insert(0, "/cache/zhangjing/voiceagent/eval")
    from m3_bekv1 import extract_fires, stream_probs  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../runs/bek_v110/head_last.pt")
    ap.add_argument("--gpu", default="4")
    ap.add_argument("--spk-gate", type=float, default=None,
                    help="给数值即启用声纹门（m3v21 双门部署形态），如 0.2")
    args = ap.parse_args()
    device = f"cuda:{args.gpu}"

    # 构造 12s 测试流：TTS 当 agent，叠加回声 + 一段用户语音
    import glob
    import soundfile as sf
    trs = sorted(glob.glob("/cache/zhangjing/voiceagent/eval/echo_data/agent_*.wav"))
    agent, _ = sf.read(trs[0], dtype="float32", always_2d=False)
    N = 12 * SR
    agent = np.pad(agent, (0, max(0, N - len(agent))))[:N] * 0.5
    user = np.zeros(N, np.float32)
    x, _ = sf.read("/cache/zhangjing/voiceagent/data/duplex-cue/16k/"
                   "conversation_014.0.wav", dtype="float32", always_2d=False)
    user[5 * SR:5 * SR + len(x[:5 * SR])] = x[:5 * SR]      # 5s 起用户说话（打断）
    d = int(0.15 * SR)
    e = agent * 10 ** (-25 / 20)
    user[d:] += e[:N - d]

    spk_net = None
    if args.spk_gate is not None:
        from speaker import SpeakerNet
        spk_net = SpeakerNet(device, cross=True)
    bs = BekStream(device, args.ckpt, prosody_dim=4, use_aec=False, spk_net=spk_net)
    if args.spk_gate is not None:
        bs.set_enroll(x[:10 * SR])       # 注册 = 同一说话人干净语音前 10s
    probs = np.concatenate([bs.push(user[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES],
                                    agent[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES])
                            for c in range(N // CHUNK_SAMPLES)])
    # 参照：整段双流前向（m3_bekv1.stream_probs 同路径）
    model = bs.model
    times, p_ref = stream_probs(model, user, agent, prosody=True)
    diff = np.abs(probs - p_ref).max()
    print(f"增量 vs 整段 max|ΔP(int)| = {diff:.4f}（GRU 严格因果应 <1e-3）")
    n_chunk = N // CHUNK_SAMPLES
    times_inc = [c * (CHUNK_SAMPLES / SR) + (i * 60 + 35) / 1000
                 for c in range(n_chunk) for i in range(FRAMES_PER_CHUNK)]
    fires = extract_fires(np.array(times_inc), probs)
    print(f"增量触发 {len(fires)} 个：", [round(t, 2) for t in fires[:8]])
    if args.spk_gate is not None:
        # 懒门自检（部署口径）：逐 chunk push→decide()，触发时才算声纹。
        # 对照：无门触发数 vs 过门触发数 + spk_sim 单次墙钟
        import time
        bs2 = BekStream(device, args.ckpt, prosody_dim=4, use_aec=False, spk_net=spk_net)
        bs2.set_enroll(x[:10 * SR])
        n_call = 0
        t_spk = 0.0
        gated = []
        for c in range(N // CHUNK_SAMPLES):
            p = bs2.push(user[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES],
                         agent[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES])
            cand = np.where(p > 0.5)[0]
            if len(cand) == 0:
                continue
            t0 = time.perf_counter()
            sim = bs2.spk_sim()
            t_spk += time.perf_counter() - t0
            n_call += 1
            if sim is not None and sim >= args.spk_gate:
                gated.append(c * 0.192 + (cand[0] * 60 + 35) / 1000)
        print(f"无门触发 {len(fires)} 个 → 过门 {len(gated)} 个："
              f" {[round(t, 2) for t in gated[:8]]}")
        print(f"spk_sim 调用 {n_call} 次，单次 {t_spk/max(n_call,1)*1000:.0f}ms（懒计算："
              f"仅触发帧付费）")


if __name__ == "__main__":
    main()
