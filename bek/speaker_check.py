"""P1-5 前置验证：本地 wespeaker-resnet34（pyannote 4.x）加载 + 说话人判别力 + 时延。

  python speaker_check.py [--gpu 6]
输出：
  1. checkpoint 加载（state_dict 对齐）
  2. 判别力：同人跨段 vs 异人 余弦（duplex-cue 分轨 = 天然同人配对；跨对话 = 异人）
  3. 时延：3s 注册段 GPU/CPU 前向 + 逐帧 forward_frames 时延（流式用的路径）
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import soundfile as sf
import torch

ROOT = "/cache/zhangjing/voiceagent"
CKPT = f"{ROOT}/models/wespeaker-resnet34/pytorch_model.bin"
SR = 16000


def load_model(device: str):
    from pyannote.audio.models.embedding import WeSpeakerResNet34
    m = WeSpeakerResNet34(sample_rate=SR, num_channels=1, num_mel_bins=80,
                          frame_length=25, frame_shift=10, dither=0.0,
                          window_type="hamming", use_energy=False)
    # ModelScope 本地 checkpoint（pyannote hub 格式，含 TorchVersion 元数据）
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    # pyannote hub 格式可能带 "pyannote." 前缀
    if any(k.startswith("pyannote.") for k in sd):
        sd = {k[9:]: v for k, v in sd.items() if k.startswith("pyannote.")}
    n = m.load_state_dict(sd, strict=False)
    print("load_state_dict missing:", len(n.missing_keys), "unexpected:", len(n.unexpected_keys))
    if n.unexpected_keys:
        print("  unexpected sample:", n.unexpected_keys[:5])
    if n.missing_keys:
        print("  missing sample:", n.missing_keys[:5])
    return m.to(device).eval()


def emb(m, wav: np.ndarray, device: str) -> np.ndarray:
    """wav (N,) → (256,) L2 归一"""
    x = torch.from_numpy(wav).float().to(device).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        e = m(x)[0]
    e = e / (e.norm() + 1e-8)
    return e.cpu().numpy()


def read_slice(path: str, start: float, dur: float) -> np.ndarray:
    with sf.SoundFile(path) as f:
        f.seek(int(start * SR))
        x = f.read(int(dur * SR), dtype="float32", always_2d=False)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="6")
    args = ap.parse_args()
    device = f"cuda:{args.gpu}"

    m = load_model(device)

    # 1) 判别力：同人跨段（conversation_014.0 前后两段）vs 异人（014.0 vs 032.0）
    p0 = f"{ROOT}/data/duplex-cue/16k/conversation_014.0.wav"
    p1 = f"{ROOT}/data/duplex-cue/16k/conversation_032.0.wav"
    a1, a2 = emb(m, read_slice(p0, 5, 3), device), emb(m, read_slice(p0, 60, 3), device)
    b = emb(m, read_slice(p1, 5, 3), device)
    print(f"同人跨段 cos = {float(a1 @ a2):.3f}   异人 cos = {float(a1 @ b):.3f}")

    # 2) 更硬的配对：10 个对话 × 声道，同人=同轨不同时段，异人=全部跨轨
    import glob
    files = sorted(glob.glob(f"{ROOT}/data/duplex-cue/16k/*.0.wav"))[:10]
    same, diff = [], []
    embs = {}
    for p in files:
        embs[p] = [emb(m, read_slice(p, t, 3), device) for t in (10, 40, 90)]
        for i in range(3):
            for j in range(i + 1, 3):
                same.append(float(embs[p][i] @ embs[p][j]))
    ps = list(embs)
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            for e1 in embs[ps[i]]:
                for e2 in embs[ps[j]]:
                    diff.append(float(e1 @ e2))
    same, diff = np.array(same), np.array(diff)
    print(f"同人 n={len(same)}: 均值 {same.mean():.3f} p5 {np.percentile(same,5):.3f}")
    print(f"异人 n={len(diff)}: 均值 {diff.mean():.3f} p95 {np.percentile(diff,95):.3f}")
    # 可分性：同人 p5 > 异人 p95 才有余量
    print(f"判别裕度 = 同人p5 - 异人p95 = {np.percentile(same,5)-np.percentile(diff,95):+.3f}")

    # 3) 时延
    wav = read_slice(p0, 5, 3)
    x = torch.from_numpy(wav).float().to(device).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        for _ in range(3):
            m(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        print(f"GPU 3s 段前向: {(time.time()-t0)/20*1000:.1f}ms")
        xf = forward_frames_test(m, x)
        print(f"forward_frames 输出 {tuple(xf.shape)}")
    mc = load_model("cpu")
    xc = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        t0 = time.time()
        for _ in range(5):
            mc(xc)
        print(f"CPU 3s 段前向: {(time.time()-t0)/5*1000:.1f}ms")


def forward_frames_test(m, x):
    return m.forward_frames(x)


if __name__ == "__main__":
    main()
