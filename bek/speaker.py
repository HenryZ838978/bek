"""P1-5 说话人条件化：wespeaker-resnet34（pyannote 4.x wrapper，本地 ckpt）。

验证（bek/speaker_check.py + 2026-12-04 实测，duplex-cue 分轨，注册 10s vs 探针 3s）：
  同人 cos 均值 0.617（p5 0.241）/ 异人 0.093（p95 0.310）；thr 0.3 → 异人误收 6%。
不是干净分类器，但 0.5+ 的均值间隔作为逐帧条件特征够用（头自己学阈值）。
注意：perit 不能当「异人」测试集（8 说话人，客服跨通话重复 → 异人对高相似）。

用法：
  spk = SpeakerNet(device)
  e_reg = spk.enroll(wav)                    # (256,) L2 归一
  sim = spk.frame_sims(wav, e_reg)           # (93,) 逐帧 cos（帧网格同 model_v1）

流式注意：frame_sims 的每帧感受野对称（±~150ms，ResNet 卷积栈），与 chunk 编码器
的 ≤192ms 未来泄漏同量级，训练=推理一致即可接受。生产增量推理需喂拖尾窗取末帧。
"""
from __future__ import annotations

import numpy as np
import torch

CKPT = "/cache/zhangjing/voiceagent/models/wespeaker-resnet34/pytorch_model.bin"
SR = 16000


class SpeakerNet:
    def __init__(self, device: str, centering_span: float = 3.0, causal: bool = False,
                 cross: bool = False):
        from pyannote.audio.models.embedding import WeSpeakerResNet34
        import types
        torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
        # fbank 中心化三种模式（v1.11→v1.12 的关键修复）：
        # ①默认整段 CMVN：特征依赖段长——frame_sims 非时不变（全流 0.24 vs 分段
        #   0.38–0.50），且训练 6s 窗 vs 评测整通话统计不一致（v1.11 负结果主因）。
        # ②causal=False：pyannote 的对称滑动窗（±span/2）——时不变，但决策时刻 t
        #   会用到 [t, t+span/2] 的未来音频，只适合离线分析。
        # ③causal=True：纯拖尾运行均值（只用过去 span 秒，cumsum 实现，左边界自然
        #   收缩）——生产可部署口径。离线正结果必须用它复核。
        self.m = WeSpeakerResNet34(sample_rate=SR, num_channels=1, num_mel_bins=80,
                                   frame_length=25, frame_shift=10, dither=0.0,
                                   window_type="hamming", use_energy=False)
        self.m.hparams.fbank_centering_span = None if causal else centering_span
        if causal:
            k = int(round(centering_span / 0.01))      # fbank 帧移 10ms

            def causal_fbank(self_m, waveforms):
                feats = torch.vmap(self_m._fbank)(waveforms * (1 << 15))
                if k <= 0:                              # span=0 → raw fbank（无中心化）
                    return feats
                n = feats.shape[1]
                cs = torch.cumsum(feats, 1)
                cnt = torch.arange(1, n + 1, device=feats.device).clamp_max(k)
                # 拖尾窗和 s[t] = cs[t] − cs[t−k]（t<k 当 0）：右移 k 拼零
                s = (torch.cat([torch.zeros_like(cs[:, :k]), cs[:, :-k]], 1)
                     if n > k else torch.zeros_like(cs))
                return feats - s / cnt.unsqueeze(-1)

            self.m.compute_fbank = types.MethodType(causal_fbank, self.m)
        self.cross = cross
        if cross:
            # cross：流端 fbank 减注册片段自己的均值向量（diag4 实测，FD-Bench）：
            # 旁人 p90 0.07–0.10 / 主叫 p10 0.25–0.32，δ=0.6s 即分层，且纯因果
            # （注册=历史数据，均值向量在通话内固定）。注册端须先 set_cross_mean()。
            self.m.hparams.fbank_centering_span = None

            def cross_fbank(self_m, waveforms):
                feats = torch.vmap(self_m._fbank)(waveforms)
                return feats - self_m._cross_mean

            self.m.compute_fbank = types.MethodType(cross_fbank, self.m)
            self.m._cross_mean = torch.zeros(80)
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        if any(k.startswith("pyannote.") for k in sd):
            sd = {k[9:]: v for k, v in sd.items() if k.startswith("pyannote.")}
        self.m.load_state_dict(sd)
        self.m = self.m.to(device).eval()
        self.device = device

    @torch.no_grad()
    def cross_mean(self, wav: np.ndarray):
        """cross 模式：注册片段的 fbank 均值向量，(1, 80)。"""
        assert self.cross, "cross=False"
        x = torch.from_numpy(np.ascontiguousarray(wav)).float().to(self.device).view(1, 1, -1)
        return torch.vmap(self.m._fbank)(x).mean(1)

    @torch.no_grad()
    def set_cross_mean(self, wav: np.ndarray) -> None:
        """cross 模式：用注册片段的 fbank 均值向量中心化后续所有特征。"""
        self.m._cross_mean = self.cross_mean(wav)

    @torch.no_grad()
    def embed(self, wav: np.ndarray) -> np.ndarray:
        """wav (N,) float [-1,1] → (256,) L2 归一。静音/极短输入返回 None。"""
        if len(wav) < SR // 2 or float(np.sqrt((wav ** 2).mean())) < 1e-3:
            return None
        x = torch.from_numpy(np.ascontiguousarray(wav)).float().to(self.device)
        x = x.unsqueeze(0).unsqueeze(0)
        e = self.m(x)[0]
        return (e / (e.norm() + 1e-8)).cpu().numpy()

    @torch.no_grad()
    def frame_sims(self, wav: np.ndarray, e_reg: np.ndarray,
                   trail_s: float = 1.5) -> np.ndarray:
        """逐帧说话人相似度（网格 = model_v1 的 93 帧，6s 窗，严格因果）。

        路径（与 enroll 同构）：forward_frames → (256, F'=10, K) 展平 (2560, K)，
        对每个输出帧取拖尾 ~trail_s 秒窗（≈19 帧）→ TSTP 统计 → seg_1 投影 →
        L2 → 与注册余弦 → 按 93 个帧中心取最近输出帧。向量化（掩码窗，边界帧
        窗收缩）。e_reg 为 None（无注册）返回全 0。
        每帧只用过去 trail_s 秒（resnet 帧自身 ±~150ms 感受野，训练=推理一致）。"""
        from model_v1 import CHUNK_SAMPLES, FRAME_CENTERS_MS, FRAMES_PER_CHUNK
        n_chunk = len(wav) // CHUNK_SAMPLES
        T = n_chunk * FRAMES_PER_CHUNK
        if e_reg is None:
            return np.zeros(T, np.float32)
        x = torch.from_numpy(np.ascontiguousarray(wav[: n_chunk * CHUNK_SAMPLES])).float()
        x = x.to(self.device).unsqueeze(0).unsqueeze(0)
        fr = self.m.forward_frames(x)[0]            # (256, F', K)
        C, Fq, K = fr.shape
        fr = fr.reshape(C * Fq, K)                   # (2560, K)
        # 输出帧时间中心：fbank 10ms 移 × resnet 累计 stride 8
        STEP, W = 0.08, int(round(trail_s / 0.08))   # W=19
        # 窗矩阵：输出帧 k 用 [k-W+1, k]，边界收缩（掩码）
        k = torch.arange(K, device=self.device)
        off = torch.arange(W, device=self.device)
        idx = (k.unsqueeze(1) - off.unsqueeze(0)).clamp_min(0)      # (K, W)
        mask = (k.unsqueeze(1) - off.unsqueeze(0)) >= 0               # (K, W) 有效位
        cnt = mask.sum(1).clamp_min(1).float()                        # (K,)
        sel = fr[:, idx]                                              # (2560, K, W)
        sel = sel * mask.unsqueeze(0)
        mean = sel.sum(-1) / cnt                                      # (2560, K)
        var = (sel ** 2).sum(-1) / cnt - mean ** 2
        std = torch.sqrt(torch.clamp(var, min=0) * cnt / (cnt - 1).clamp_min(1))
        stats = torch.cat([mean, std], 0).T                           # (K, 5120)
        e = self.m.resnet.seg_1(stats)                                # (K, 256)
        e = e / (e.norm(dim=1, keepdim=True) + 1e-8)
        sim = e @ torch.from_numpy(e_reg).float().to(self.device)     # (K,)
        # 93 帧中心 → 最近输出帧
        centers = torch.tensor(
            [c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
             for j in range(T) for c, i in [divmod(j, FRAMES_PER_CHUNK)]],
            device=self.device)
        pos = ((centers - 0.05) / STEP).round().long().clamp(0, K - 1)
        out = sim[pos]
        return out.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def batch_frame_sims(self, wavs: np.ndarray, regs: list) -> np.ndarray:
        """批量版：wavs (B, N) 同长波形，regs: B 个 (256,) 或 None。
        返回 (B, T) 逐帧注册余弦（T = N//CHUNK*3）。cumsum 实现，不实体化滑窗。
        训练循环用（~60ms/批 24 窗 GPU）。"""
        from model_v1 import CHUNK_SAMPLES, FRAME_CENTERS_MS, FRAMES_PER_CHUNK
        B, Nlen = wavs.shape
        n_chunk = Nlen // CHUNK_SAMPLES
        T = n_chunk * FRAMES_PER_CHUNK
        STEP, W = 0.08, int(round(1.5 / 0.08))
        x = torch.from_numpy(np.ascontiguousarray(wavs[:, : n_chunk * CHUNK_SAMPLES])).float()
        x = x.to(self.device).unsqueeze(1)                      # (B, 1, N)
        fr = self.m.forward_frames(x)                            # (B, 256, F', K)
        Bb, C, Fq, K = fr.shape
        fr = fr.reshape(Bb, C * Fq, K)                           # (B, 2560, K)
        cs = torch.cat([torch.zeros(Bb, C * Fq, 1, device=fr.device),
                        fr.cumsum(2)], 2)                         # (B, 2560, K+1)
        css = torch.cat([torch.zeros(Bb, C * Fq, 1, device=fr.device),
                         (fr ** 2).cumsum(2)], 2)
        k = torch.arange(K, device=fr.device)
        lo = (k - W + 1).clamp_min(0)                             # (K,) 窗起点
        cnt = (k - lo + 1).float()                                # (K,)
        s = cs[:, :, 1:] - cs[:, :, lo]                           # (B, 2560, K) 窗和
        ss = css[:, :, 1:] - css[:, :, lo]
        mean = s / cnt
        var = (ss / cnt - mean ** 2).clamp_min(0)
        std = torch.sqrt(var * cnt / (cnt - 1).clamp_min(1))
        stats = torch.cat([mean, std], 1).transpose(1, 2)         # (B, K, 5120)
        e = self.m.resnet.seg_1(stats)                            # (B, K, 256)
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-8)
        # 注册矩阵（None → 0 向量，sim=0）
        R = torch.zeros(Bb, 256, device=fr.device)
        for i, r in enumerate(regs):
            if r is not None:
                R[i] = torch.from_numpy(r).float().to(fr.device)
        sim = torch.einsum("bkd,bd->bk", e, R)                    # (B, K)
        centers = torch.tensor(
            [c * (CHUNK_SAMPLES / SR) + FRAME_CENTERS_MS[i] / 1000
             for j in range(T) for c, i in [divmod(j, FRAMES_PER_CHUNK)]],
            device=fr.device)
        pos = ((centers - 0.05) / STEP).round().long().clamp(0, K - 1)
        return sim[:, pos].cpu().numpy().astype(np.float32)
