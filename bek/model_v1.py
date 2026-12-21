"""Bek v1：因果流式头（P1-4）。

与 v0 的区别
- 双流输入：user 上行 + agent 参考轨（生产中 = TTS 播放信号；perit 中 = 对方声道）。
- 编码器按 192ms chunk 分块（块内注意力，无跨块）：每块 3 个 LFR 帧，帧中心
  = chunk 起点 + i*60+35ms。chunk 内未来泄漏 ≤192ms，训练=推理，无失配。
- 头 = 严格因果 GRU（增量状态），逐帧出 4 类：
  0 quiet（用户无声，含「agent 在说+回声在漏」——不许触发）
  1 backchannel（用户在附和——不许触发）
  2 interrupt（用户真打断——立刻触发）
  3 speech（用户在安静中开口，正常轮次——不触发但要知道）
触发规则（生产）：P(interrupt) ≥ 0.5 持续 ≥100ms。
"""
from __future__ import annotations

import torch
import torch.nn as nn

CHUNK_MS = 192           # 每 chunk 的音频时长 → 恰好 3 个 LFR 帧
CHUNK_SAMPLES = int(CHUNK_MS / 1000 * 16000)   # 3072
FRAMES_PER_CHUNK = 3
FRAME_CENTERS_MS = [i * 60 + 35 for i in range(FRAMES_PER_CHUNK)]   # 块内帧中心


class StreamHead(nn.Module):
    """v1.4：加延迟余弦（回声对消）特征。

    消融结论（v1.3 FD-Bench 后诊断）：v1.x 把 agent 参考轨当门控用（agent 在说 +
    用户流有语音形状 → interrupt），-35dB 回声照样触发——能量特征分不开「延迟副本」
    和「真人」。故每帧额外算 cos(proj_u(user_t), proj_a(agent_{t-d}))，d=1..5 帧
    （60–300ms）：回声副本 → 余弦≈1（任意电平），真人 → ≈0。尺度不变。
    """

    LAGS = tuple(range(1, 6))   # 60/120/180/240/300ms

    def __init__(self, d_in: int = 512, d: int = 256, layers: int = 2, n_cls: int = 4,
                 p_drop: float = 0.1, prosody_dim: int = 0, spk_dim: int = 0):
        """prosody_dim: v1.10 韵律特征维度（0=关，旧 checkpoint 兼容）。
        每流 4 维因果拖尾窗 log-RMS/F0（bek/prosody.py），user+agent 各一份。
        spk_dim: v1.11 说话人条件化维度（1=逐帧注册余弦，bek/speaker.py）。"""
        super().__init__()
        self.p_dim = prosody_dim
        self.s_dim = spk_dim
        self.proj_u = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.proj_a = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.fuse = nn.Sequential(
            nn.Linear(2 * d + len(self.LAGS) + 2 * prosody_dim + spk_dim, d),
            nn.GELU(), nn.Dropout(p_drop))
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True,
                          dropout=p_drop if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p_drop), nn.Linear(d, n_cls))

    def forward(self, hu: torch.Tensor, ha: torch.Tensor,
                pu: torch.Tensor | None = None, pa: torch.Tensor | None = None,
                spk: torch.Tensor | None = None) -> torch.Tensor:
        """hu/ha: (B, T, d_in) 用户/agent 帧特征（同一时间轴）；pu/pa: (B, T, p_dim)
        因果韵律特征；spk: (B, T, s_dim) 逐帧注册余弦（可选）。返回 (B, T, n_cls)。

        余弦算在原始编码器特征上（两路过同一冻结编码器，延迟副本特征天然同空间，
        无需学习对齐）。"""
        feats = [self.proj_u(hu), self.proj_a(ha)]
        for d in self.LAGS:
            shift = torch.roll(ha, d, dims=1)
            shift[:, :d] = 0
            feats.append(torch.nn.functional.cosine_similarity(hu, shift, dim=-1, eps=1e-6).unsqueeze(-1))
        if self.p_dim > 0:
            B, T, _ = hu.shape
            z = hu.new_zeros(B, T, self.p_dim)
            feats.append(pu if pu is not None else z)
            feats.append(pa if pa is not None else z)
        if self.s_dim > 0 and spk is not None:
            feats.append(spk)
        x = self.fuse(torch.cat(feats, -1))
        o, _ = self.gru(x)
        return self.out(o)


class StreamBek(nn.Module):
    """冻结 SenseVoice 编码器 + StreamHead。训练时批量编码 chunk，推理时增量。"""

    def __init__(self, device: str, prosody_dim: int = 0, spk_dim: int = 0):
        super().__init__()
        from model import load_encoder
        self.encoder = load_encoder(device)
        self.head = StreamHead(prosody_dim=prosody_dim, spk_dim=spk_dim).to(device)
        self.device = device

    @torch.no_grad()
    def encode_chunks(self, wavs: list[torch.Tensor]) -> torch.Tensor:
        """wavs: 每条恰好 CHUNK_SAMPLES 长。返回 (N, FRAMES_PER_CHUNK, 512)。"""
        from data import frontend
        from funasr.utils.load_utils import extract_fbank
        feats, flen = extract_fbank(wavs, data_type="sound", frontend=frontend())
        return self.encode_feats(feats, flen)

    @torch.no_grad()
    def encode_feats(self, feats: torch.Tensor, flen: torch.Tensor) -> torch.Tensor:
        """feats: worker 预计算的 (N, 3, 560)。返回 (N, 3, 512)。"""
        assert int(flen[0]) == FRAMES_PER_CHUNK, f"chunk LFR 帧数 {int(flen[0])} != {FRAMES_PER_CHUNK}"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, hl = self.encoder(feats.to(self.device), flen.to(self.device))
        return h.float()
