"""Bek v0：冻结 SenseVoiceSmall 编码器 + 小判断头。

头结构：512→256 投影 → 2 层 Transformer（带可学习位置）→ [注意力池化 ‖ 末帧均值] → MLP → 4 类。
P(eot) = P(complete) + P(wait)。
"""
from __future__ import annotations

import torch
import torch.nn as nn

ROOT = "/cache/zhangjing/voiceagent"


def load_encoder(device: str):
    from funasr import AutoModel

    am = AutoModel(model=f"{ROOT}/models/SenseVoiceSmall", device=device, disable_update=True)
    enc = am.model.encoder.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


class BekHead(nn.Module):
    def __init__(self, d_in: int = 512, d: int = 256, layers: int = 2, n_cls: int = 4, max_t: int = 160, tail: int = 8):
        super().__init__()
        self.tail = tail
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.pos = nn.Parameter(torch.zeros(1, max_t, d))
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, n_cls))

    def forward(self, h: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        # 右对齐：取每条最后 max_t 帧，保证「末尾」在固定位置
        B, T, _ = h.shape
        max_t = self.pos.shape[1]
        x = self.proj(h)
        aligned = x.new_zeros(B, max_t, x.shape[-1])
        mask = torch.ones(B, max_t, dtype=torch.bool, device=x.device)   # True = padding
        for b in range(B):
            L = int(lens[b])
            seg = x[b, max(0, L - max_t):L]
            aligned[b, max_t - len(seg):] = seg
            mask[b, max_t - len(seg):] = False
        z = self.tf(aligned + self.pos, src_key_padding_mask=mask)
        q = self.query.expand(B, -1, -1)
        pooled, _ = self.attn(q, z, z, key_padding_mask=mask)
        tail = z[:, -self.tail:].mean(1)
        return self.out(torch.cat([pooled.squeeze(1), tail], -1))


class Bek(nn.Module):
    def __init__(self, device: str):
        super().__init__()
        self.encoder = load_encoder(device)
        self.head = BekHead().to(device)

    @torch.no_grad()
    def encode(self, feats, flen):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, hl = self.encoder(feats, flen)
        return h.float(), hl

    def forward(self, feats, flen):
        h, hl = self.encode(feats, flen)
        return self.head(h, hl)

    @staticmethod
    def p_eot(logits: torch.Tensor) -> torch.Tensor:
        p = logits.softmax(-1)
        return p[:, 0] + p[:, 3]
