"""流式 AEC：离线整段版（eval/m3v19_aec.py::aec）的滑动窗对应物。

设计：
- 环形缓冲最近 W 秒 (user, agent)，每 BLOCK=0.5s 触发一次块相关重估 (d, g)
- 块级判据与离线版一致：块内用户静默+agent 在说 = 纯回声块 → r≈1（与 ERL
  无关），r>0.5 且 ≥2 块才更新估计；无回声时不动信号
- 减除按当前 (d, g) 逐样本进行，残差门（NLP）逐 20ms 帧
- 首次锁定前（agent 起播后前 ~1 个纯回声块）回声原样通过

验证（main）：FD-Bench echo 样本上与离线版对比回声区 rms，以及锁定耗时。
"""
from __future__ import annotations

import numpy as np

SR = 16000
BLK = int(0.25 * SR)      # 估计块长（0.25s：锁定需 2 块纯回声 ≈0.5s）
WINDOW = int(1.0 * SR)     # 估计用历史窗
EST_EVERY = int(0.125 * SR)  # 重估间隔
FRAME = 320               # 残差门帧长 20ms
R_GATE = 0.5
MIN_ECHO_BLK = 2
D_MAX = int(0.5 * SR)      # 延迟搜索范围 500ms
COARSE = 8


class StreamAEC:
    def __init__(self, gate_db: float | None = 40.0):
        self.gate_db = gate_db
        self.buf_u = np.zeros(0, np.float32)
        self.buf_a = np.zeros(0, np.float32)
        self.d = 0
        self.g = 0.0
        self.locked = False
        self._since_est = 0

    def _estimate(self) -> None:
        """在 buf 尾部 WINDOW 内做块相关，更新 (d, g)。与离线版同判据。

        FFT 版：irfft(rfft(u)·conj(rfft(a_b)))[d] = Σ_j u[j+d]·a_b[j]，一次算出
        全部 d 的逐块点积（原来 coarse+refine 两阶段 ~1165 次 numpy 小调用是
        36ms 的全部来源；此版 ~2ms，数值 float64，判据逐块等价）。
        """
        u = self.buf_u[-WINDOW:]
        a = self.buf_a[-WINDOW:]
        n = min(len(u), len(a))
        if n < BLK * MIN_ECHO_BLK:
            return
        u64 = u[:n].astype(np.float64)
        a64 = a[:n].astype(np.float64)
        nb = n // BLK
        ab = a64[: nb * BLK].reshape(nb, BLK)
        an_blk = np.sqrt((ab ** 2).mean(1)) + 1e-12
        agent_on = an_blk > 0.02
        dmax = min(D_MAX, n - BLK)
        if dmax <= 0:
            return
        NF = 1 << int(np.ceil(np.log2(n + D_MAX)))
        Uf = np.fft.rfft(u64, NF)
        # u 滑窗块能量（前缀和）：e[s] = rms²(u[s : s+BLK])，s = d + b·BLK
        cs = np.zeros(n + 1)
        np.cumsum(u64 ** 2, out=cs[1:])
        d_idx = np.arange(dmax)
        best_r_ = np.zeros(dmax)
        dots_all = np.zeros((nb, dmax))
        for b in range(nb):
            # xc[s] = Σ_j u[s+j]·a_b[j]；块 b 的 u 段起点 s = d + b·BLK
            Af = np.fft.rfft(a64[b * BLK:(b + 1) * BLK], NF)
            xc = np.fft.irfft(Uf * np.conj(Af), NF)
            s_idx = d_idx + b * BLK
            hi = s_idx + BLK
            valid = hi <= n
            e = (cs[np.minimum(hi, n)] - cs[np.minimum(s_idx, n)]) / BLK
            ua = np.sqrt(np.maximum(e, 0.0)) + 1e-12
            r = xc[s_idx] / (BLK * ua * an_blk[b])
            r = np.where(valid & agent_on[b], r, 0.0)
            dots_all[b] = np.where(valid, xc[s_idx], 0.0)
            best_r_ = np.maximum(best_r_, r)
        best_d = int(best_r_.argmax())
        r_blk = np.zeros(nb)
        for b in range(nb):
            s = best_d + b * BLK
            if s + BLK <= n:
                e = (cs[s + BLK] - cs[s]) / BLK
                ua = np.sqrt(max(e, 0.0)) + 1e-12
                r_blk[b] = dots_all[b, best_d] / (BLK * ua * an_blk[b])
        r_blk = np.where(agent_on, r_blk, 0.0)
        echo_blk = r_blk > R_GATE
        if echo_blk.sum() < MIN_ECHO_BLK:
            return
        dots = dots_all[:, best_d]
        abm = ab[: len(r_blk)]
        self.d = best_d
        self.g = float(dots[echo_blk].sum() / ((abm[echo_blk] ** 2).sum() + 1e-12))
        self.locked = True

    def _gate(self, out: np.ndarray, a_hist: np.ndarray) -> np.ndarray:
        """残差门：用户帧 rms < agent 帧 −gate_db → 置零。"""
        if self.gate_db is None:
            return out
        thr = 10 ** (-self.gate_db / 20)
        for k in range(0, len(out) - FRAME + 1, FRAME):
            af = a_hist[k: k + FRAME]
            ar = float(np.sqrt((af ** 2).mean()))
            if ar < 1e-6:
                continue
            if float(np.sqrt((out[k: k + FRAME] ** 2).mean())) < ar * thr:
                out[k: k + FRAME] = 0.0
        return out

    def process(self, user: np.ndarray, agent: np.ndarray) -> np.ndarray:
        """送入等长增量（典型 60ms 帧），返回同样长的处理结果。"""
        assert len(user) == len(agent)
        self.buf_u = np.concatenate([self.buf_u, user.astype(np.float32)])
        self.buf_a = np.concatenate([self.buf_a, agent.astype(np.float32)])
        self._since_est += len(user)
        if self._since_est >= EST_EVERY:
            self._estimate()
            self._since_est = 0
        if not self.locked:
            return user.copy()
        d = self.d
        # 对本增量减除：需要 buf 里 [pos-d] 起的 agent 历史
        if len(self.buf_a) - d < len(user):
            return user.copy()
        seg_a = self.buf_a[len(self.buf_a) - len(user) - d: len(self.buf_a) - d]
        out = user.astype(np.float32) - seg_a * self.g
        out = self._gate(out, seg_a)
        # 缓冲只留 WINDOW + 最大延迟
        keep = WINDOW + D_MAX + BLK
        if len(self.buf_u) > keep:
            self.buf_u = self.buf_u[-keep:]
            self.buf_a = self.buf_a[-keep:]
        return out


def main():
    import sys
    sys.path.insert(0, "/cache/zhangjing/voiceagent/eval")
    from m3_common import SR as _SR, read_wav, load_samples  # noqa: F401
    from m3_echo import build_mix, load_agent_tracks
    from m3v19_aec import aec as offline_aec

    tracks = load_agent_tracks()
    samples = [s for s in load_samples() if s["subset"] == "user_interruption"][:10]
    for i, rec in enumerate(samples):
        x, _ = read_wav(rec["wav"])
        agent_start = rec["first_turn_end"] + 0.3
        need = len(x) - int(agent_start * SR)
        tr = tracks[i % len(tracks)]
        gap = np.zeros(int(0.3 * SR), np.float32)
        parts = [tr]
        while sum(len(p) for p in parts) < need:
            parts.append(np.concatenate([gap, tr]))
        full_agent = np.concatenate(
            [np.zeros(int(agent_start * SR), np.float32), np.concatenate(parts)[:need]])
        a0n = int(agent_start * SR)
        for lvl in (15, 25, 35):
            mixed, es = build_mix(x, tr, agent_start, lvl, 150)
            ref = offline_aec(mixed, full_agent, a0n, gate_db=40.0)
            sa = StreamAEC()
            out = np.zeros_like(mixed)
            step = 960  # 60ms
            lock_t = None
            for k in range(0, len(mixed), step):
                u, a = mixed[k: k + step], full_agent[k: k + step]
                if len(u) < step:
                    u = np.pad(u, (0, step - len(u)))
                    a = np.pad(a, (0, step - len(a)))
                o = sa.process(u, a)
                if sa.locked and lock_t is None:
                    lock_t = k / SR
                out[k: k + step] += o[: len(mixed) - k] if k + step <= len(mixed) else o[: len(mixed) - k]
            t0 = int(rec["t0"] * SR)
            seg = slice(a0n, t0)
            rms_in = np.sqrt((mixed[seg] ** 2).mean())
            rms_st = np.sqrt((out[seg] ** 2).mean())
            rms_of = np.sqrt((ref[seg] ** 2).mean())
            print(f"{rec['id']} L{lvl}: 回声区 rms 入={rms_in:.5f} 流式={rms_st:.5f} "
                  f"离线={rms_of:.5f} 锁定={lock_t if lock_t is None else round(lock_t, 2)}s "
                  f"(echo_start={es:.2f})")
        # clean 无回声：必须零改动（不得误锁）
        sa = StreamAEC()
        out = np.zeros_like(x)
        step = 960
        for k in range(0, len(x), step):
            u, a = x[k: k + step], full_agent[k: k + step]
            if len(u) < step:
                u = np.pad(u, (0, step - len(u)))
                a = np.pad(a, (0, step - len(a)))
            o = sa.process(u, a)
            out[k: k + step] += o[: len(x) - k] if k + step <= len(x) else o[: len(x) - k]
        diff = float(np.linalg.norm(out - x) / (np.linalg.norm(x) + 1e-12))
        print(f"{rec['id']} clean: 误锁={sa.locked} 相对改变={diff:.6f}")


if __name__ == "__main__":
    main()
