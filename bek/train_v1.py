"""Bek v1 训练：因果流式头（只训头，编码器冻结）。

  python train_v1.py --steps 3000 --bs 24 --gpu 3 --out ../runs/bek_v1
验证指标（KPI 对齐，非帧准确率）：
  - P(interrupt)≥0.5 持续 ≥100ms 触发；统计附和误打断率 / 打断检出率+时延 /
    安静窗误触发率（echo 版测回声自打断）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_v1 import CLASSES, N_CHUNK, PeritStream, PeritVal, collate_chunks  # noqa: E402
from model_v1 import FRAMES_PER_CHUNK, StreamBek  # noqa: E402

T_TOTAL = N_CHUNK * FRAMES_PER_CHUNK
TRIG = 2                       # interrupt 类 id
THR = 0.5
SUSTAIN_MS = 100


def frames_to_time(j: int) -> float:
    c, i = divmod(j, FRAMES_PER_CHUNK)
    return c * 0.192 + (i * 60 + 35) / 1000


def stream_metrics(probs: np.ndarray, labs: np.ndarray):
    """单窗 93 帧 → 触发 + 指标。probs (93,4), labs (93,)。"""
    p_int = probs[:, TRIG]
    on = p_int >= THR
    # 持续 100ms ≈ 2 帧
    ok = on.copy()
    ok[:-1] &= on[1:]
    fires = np.where(ok)[0]
    out = {}
    has_bc = (labs == 1).any()
    has_int = (labs == 2).any()
    ev_onset = None
    for cls in (1, 2, 3):
        idx = np.where(labs == cls)[0]
        if len(idx):
            ev_onset = frames_to_time(idx[0])
            break
    out["false_fire_quiet"] = bool(len(fires) and not (has_bc or has_int or (labs == 3).any()))
    if has_bc:
        out["bc_stop"] = bool(len(fires))
    if has_int:
        f = [j for j in fires if frames_to_time(j) >= ev_onset - 0.05]
        out["int_detect"] = bool(f)
        out["int_latency"] = frames_to_time(f[0]) - ev_onset if f else None
    return out




def spk_feats(spk_net, ur, en, eok, B):
    """逐窗 spk 特征（B, T)。cross 模式：注册均值向量逐窗算，
    embed 时单设，批量 forward_frames 时拼 (B,1,80) 广播减。"""
    if not spk_net.cross:
        regs = [spk_net.embed(en[i].numpy()) if eok[i] else None for i in range(B)]
        return spk_net.batch_frame_sims(ur.numpy(), regs)
    ms, regs = [], []
    for i in range(B):
        if eok[i]:
            m_ = spk_net.cross_mean(en[i].numpy())
            spk_net.m._cross_mean = m_
            regs.append(spk_net.embed(en[i].numpy()))
            ms.append(m_)
        else:
            regs.append(None)
            ms.append(torch.zeros(1, 80, device=spk_net.device))
    spk_net.m._cross_mean = torch.cat(ms, 0).unsqueeze(1)
    return spk_net.batch_frame_sims(ur.numpy(), regs)


@torch.no_grad()
def evaluate(model: StreamBek, loader, device, use_prosody: bool = False, spk_net=None):
    model.head.eval()
    agg = {}
    n = 0
    for (fu, lu), (fa, la), (pu, pa), ur, en, eok, ys in loader:
        B = ys.shape[0]
        hu = model.encode_feats(fu, lu)
        ha = model.encode_feats(fa, la)
        # (B*N_CHUNK,3,512) → (B,93,512)
        hu = hu.view(B, N_CHUNK * FRAMES_PER_CHUNK, -1)
        ha = ha.view(B, N_CHUNK * FRAMES_PER_CHUNK, -1)
        pu, pa = (pu.to(device), pa.to(device)) if use_prosody else (None, None)
        spk = None
        if spk_net is not None:
            sims = spk_feats(spk_net, ur, en, eok, B)
            spk = torch.from_numpy(sims).unsqueeze(-1).to(device)
        logits = model.head(hu, ha, pu, pa, spk).cpu().numpy()
        probs = torch.softmax(torch.from_numpy(logits), -1).numpy()
        for p, l in zip(probs, ys.numpy()):
            m = stream_metrics(p, l)
            for k, v in m.items():
                if isinstance(v, bool):
                    agg.setdefault(k, [0, 0])
                    agg[k][0] += int(v)
                    agg[k][1] += 1
                elif v is not None:
                    agg.setdefault(k, []).append(v)
            n += 1
    model.head.train()
    out = {"n": n}
    for k, v in agg.items():
        out[k] = round(100 * v[0] / v[1], 1) if isinstance(v, list) and len(v) == 2 and isinstance(v[0], int) else v
    if "int_latency" in out and isinstance(out["int_latency"], list):
        lat = sorted(out["int_latency"])
        out["int_latency_p50"] = round(lat[len(lat) // 2], 3)
        out["int_latency_p90"] = round(lat[int(0.9 * (len(lat) - 1))], 3)
        out["int_latency"] = round(sum(lat) / len(lat), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--eval_every", type=int, default=300)
    ap.add_argument("--val_limit", type=int, default=0, help="验证集截断（冒烟用）")
    ap.add_argument("--out", default="../runs/bek_v1")
    ap.add_argument("--onset_k", type=int, default=0,
                    help="对比帧加权：事件起始（0/3→1/2 转移）前后 K 帧加 onset_lambda 权重。0=关")
    ap.add_argument("--onset_lambda", type=float, default=2.0)
    ap.add_argument("--prosody", type=int, default=0,
                    help="韵律特征维度（v1.10）：4=开（拖尾窗 log-RMS/F0 进 fuse），0=关")
    ap.add_argument("--spk", type=int, default=0,
                    help="说话人条件化维度（v1.11）：1=开（逐帧注册余弦进 fuse），0=关")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    torch.manual_seed(1234)
    model = StreamBek(device, prosody_dim=args.prosody, spk_dim=args.spk)
    spk_net = None
    if args.spk:
        from speaker import SpeakerNet
        spk_net = SpeakerNet(device, cross=os.environ.get("BEK_SPK_CROSS") == "1")

    # 类别帧权重：quiet 压低（占多数），事件类提升
    w = torch.tensor([0.25, 3.0, 3.0, 1.0], device=device)

    opt = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)

    train = DataLoader(PeritStream(train=True, seed=17), batch_size=args.bs,
                       num_workers=args.workers, collate_fn=collate_chunks,
                       prefetch_factor=4, persistent_workers=True)
    val = DataLoader(PeritVal(echo=False), batch_size=16, num_workers=4, collate_fn=collate_chunks)
    val_echo = DataLoader(PeritVal(echo=True), batch_size=16, num_workers=4, collate_fn=collate_chunks)
    if args.val_limit:
        def stratify(items):
            by = {}
            for it in items:
                by.setdefault(it[1][it[2]]["label"], []).append(it)
            take = []
            for lab in ("backchannel", "interruption", "turn_start"):
                take += by.get(lab, [])[: max(1, args.val_limit // 3)]
            return take[: args.val_limit]
        val.dataset.items = stratify(val.dataset.items)
        val_echo.dataset.items = stratify(val_echo.dataset.items)

    os.makedirs(args.out, exist_ok=True)
    log = open(f"{args.out}/log.jsonl", "a")
    it = iter(train)
    t0 = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        uc, ac, pr, ur, en, eok, ys = next(it)
        (fu, lu), (fa, la) = uc, ac
        B = ys.shape[0]
        with torch.no_grad():
            hu = model.encode_feats(fu, lu)
            ha = model.encode_feats(fa, la)
        pu, pa = (pr[0].to(device), pr[1].to(device)) if args.prosody else (None, None)
        spk = None
        if spk_net is not None:
            sims = spk_feats(spk_net, ur, en, eok, B)
            spk = torch.from_numpy(sims).unsqueeze(-1).to(device)
        logits = model.head(hu.view(B, N_CHUNK * FRAMES_PER_CHUNK, -1),
                            ha.view(B, N_CHUNK * FRAMES_PER_CHUNK, -1), pu, pa, spk)
        if args.onset_k > 0:
            # 对比帧加权：bc/int 排序能力瓶颈在事件起始边界（早期声学同构），
            # 对起始前后 K 帧的 loss 加权。标签侧实现，不动数据管线。
            k = args.onset_k
            y = ys.to(device)
            prev, cur = y[:, :-1], y[:, 1:]
            onset = ((cur == 1) | (cur == 2)) & (cur != prev)   # 0/3 → 1/2 转移
            near = onset.clone()
            for s in range(1, k):
                near[:, s:] |= onset[:, :-s]   # 起始后 k 帧
                near[:, :-s] |= onset[:, s:]   # 起始前 k 帧
            fw = torch.ones_like(y, dtype=torch.float)
            fw[:, 1:] += args.onset_lambda * near.float()
            losses = F.cross_entropy(logits.view(-1, len(CLASSES)), y.view(-1),
                                     weight=w, label_smoothing=0.05, reduction="none")
            loss = (losses * fw.view(-1)).sum() / fw.sum()
        else:
            loss = F.cross_entropy(logits.view(-1, len(CLASSES)), ys.to(device).view(-1),
                                  weight=w, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
        opt.step()
        sched.step()
        run += loss.item()
        if step % 50 == 0:
            print(f"step {step} loss {run/50:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{step*args.bs/(time.time()-t0):.1f} win/s", flush=True)
            log.write(json.dumps({"step": step, "loss": run / 50}) + "\n")
            log.flush()
            run = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            r = evaluate(model, val, device, use_prosody=bool(args.prosody), spk_net=spk_net)
            re = evaluate(model, val_echo, device, use_prosody=bool(args.prosody), spk_net=spk_net)
            r["echo"] = {k: v for k, v in re.items() if k != "n"}
            r["step"] = step
            print("EVAL", json.dumps(r), flush=True)
            log.write(json.dumps({"eval": r}) + "\n")
            log.flush()
            torch.save({"head": model.head.state_dict(), "step": step, "args": vars(args)},
                      f"{args.out}/head_last.pt")
    log.close()


if __name__ == "__main__":
    main()
