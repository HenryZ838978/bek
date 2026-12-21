"""P2-7 Bek v1 CPU 单帧推理时延（KPI：192ms chunk 预算内实时）。

增量路径（v1.10/v1.11 全特征）：每 192ms chunk =
  fbank(3072 样本) + 编码器 ×2 流（user/agent）
  + 延迟余弦（agent 帧历史 5 帧）
  + 韵律 ×2 流（拖尾 160ms 窗，滚动缓冲，prosody_frames_at）
  + GRU 增量步（缓存 hidden，每 chunk 3 帧）+ 输出层
  [+ spk 附加项单列：wespeaker 拖尾 1.5s 窗（v1.11），单独计时]

测 1 线程 / 全核两种，各 200 chunk，报 p50/p90（预热 20 chunk）。
用法：python -I bench_cpu.py --ckpt ../runs/bek_v110/head_last.pt [--spk]
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from model_v1 import CHUNK_SAMPLES, FRAMES_PER_CHUNK, StreamBek, StreamHead  # noqa: E402
from prosody import WIN as PROS_WIN, prosody_frames_at  # noqa: E402

SR = 16000


def bench(model: StreamBek, head: StreamHead, use_spk: bool, n: int = 200, warm: int = 20):
    rng = np.random.default_rng(0)
    chunks = [torch.from_numpy((rng.standard_normal(CHUNK_SAMPLES) * 0.05).astype(np.float32))
              for _ in range(n + warm)]
    # 语音状信号（韵律/F0 路径真实开销）
    speech = np.cumsum(rng.standard_normal((n + warm) * CHUNK_SAMPLES)).astype(np.float32)
    speech = (speech / (np.abs(speech).max() + 1e-9) * 0.3)
    schunks = [torch.from_numpy(speech[i * CHUNK_SAMPLES:(i + 1) * CHUNK_SAMPLES])
               for i in range(n + warm)]
    spk_net = None
    if use_spk:
        from speaker import SpeakerNet
        spk_net = SpeakerNet("cpu")
        rng2 = np.random.default_rng(3)
        reg_wav = (rng2.standard_normal(SR * 2) * 0.1).astype(np.float32)
        e_reg = spk_net.embed(reg_wav)

    h = torch.zeros(2, 1, 256)
    u_hist = np.zeros(0, np.float32)     # 韵律滚动缓冲
    a_hist = np.zeros(0, np.float32)
    ha_hist = torch.zeros(1, 8, 512)     # agent 帧历史（余弦 lag；头 8 帧，前几帧零填充）
    ts = []
    for i, (c, sc) in enumerate(zip(chunks, schunks)):
        t0 = time.perf_counter()
        hu = model.encode_chunks([sc])            # (1,3,512)
        ha = model.encode_chunks([c])
        ha_hist = torch.cat([ha_hist, ha], 1)[:, -8:]   # 5 帧余弦滞后 + 3 当前帧
        feats = [head.proj_u(hu), head.proj_a(ha)]
        for d in head.LAGS:                       # cos(hu_t, ha_{t-d})，帧网格对齐
            k = 5 + torch.arange(3) - d            # 当前 3 帧在 hist 中的位置 5..7
            feats.append(torch.nn.functional.cosine_similarity(
                hu[0], ha_hist[0, k], dim=-1, eps=1e-6).unsqueeze(0).unsqueeze(-1))
        u_hist = np.concatenate([u_hist, sc.numpy()])[-PROS_WIN - CHUNK_SAMPLES:]
        a_hist = np.concatenate([a_hist, c.numpy()])[-PROS_WIN - CHUNK_SAMPLES:]
        off = len(u_hist) / SR - CHUNK_SAMPLES / SR   # 块起点在缓冲里的秒偏移
        pu = torch.from_numpy(prosody_frames_at(u_hist, [off + 0.035, off + 0.095, off + 0.155])).unsqueeze(0)
        pa = torch.from_numpy(prosody_frames_at(a_hist, [off + 0.035, off + 0.095, off + 0.155])).unsqueeze(0)
        if head.p_dim > 0:
            feats += [pu, pa]
        if spk_net is not None:
            trail = np.concatenate([u_hist, sc.numpy()])[-int(1.5 * SR):]
            sims = spk_net.frame_sims(np.pad(trail, (CHUNK_SAMPLES, 0)), e_reg)[-3:]
            feats.append(torch.from_numpy(sims).view(1, 3, 1))
        x = head.fuse(torch.cat(feats, -1))
        o, h = head.gru(x, h)
        logits = head.out(o)
        _ = logits.softmax(-1)[0, -1].argmax().item()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts[warm:])
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../runs/bek_v110/head_last.pt")
    ap.add_argument("--spk", action="store_true", help="加测 v1.11 声纹路（wespeaker 拖尾窗）")
    args = ap.parse_args()
    model = StreamBek("cpu")
    head = StreamHead(prosody_dim=4, spk_dim=1 if args.spk else 0)
    head.load_state_dict(torch.load(args.ckpt, map_location="cpu")["head"])
    head.eval()
    for nthreads in (1, torch.get_num_threads()):
        torch.set_num_threads(nthreads)
        ts = bench(model, head, use_spk=args.spk)
        print(f"threads={nthreads:2d}  per-192ms-chunk: p50={np.percentile(ts,50):.1f}ms "
              f"p90={np.percentile(ts,90):.1f}ms max={ts.max():.1f}ms "
              f"({'%.2f×' % (192/np.percentile(ts,50))} 实时){' [含声纹路]' if args.spk else ''}",
              flush=True)


if __name__ == "__main__":
    main()
