"""Bek v0 训练（torchrun 多卡 DDP，只训头）。

  torchrun --nproc_per_node=8 bek/train.py --steps 8000 --bs 64 --out runs/bek_v0
  python bek/train.py --steps 50 --bs 16 --out runs/smoke         # 单卡冒烟
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CLASSES, BekTrainSet, BekValSet, collate  # noqa: E402
from model import Bek  # noqa: E402


def evaluate(model, loader, device):
    model.head.eval()
    n = correct = 0
    cm = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    eot_t, eot_p = [], []
    with torch.no_grad():
        for feats, flen, y in loader:
            logits = model(feats.to(device), flen.to(device))
            pred = logits.argmax(-1).cpu()
            for t, p in zip(y, pred):
                cm[t, p] += 1
            correct += (pred == y).sum().item()
            n += len(y)
            eot_t += [int(t in (0, 3)) for t in y.tolist()]
            eot_p += Bek.p_eot(logits).cpu().tolist()
    model.head.train()
    per_cls = {c: round(cm[i, i].item() / max(1, cm[i].sum().item()), 3) for i, c in enumerate(CLASSES)}
    bin_acc = sum(int((p >= 0.5) == t) for p, t in zip(eot_p, eot_t)) / max(1, len(eot_t))
    return {"acc4": round(correct / max(1, n), 4), "eot_acc": round(bin_acc, 4), "per_class": per_cls, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--out", default="runs/bek_v0")
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    device = f"cuda:{local}"
    torch.cuda.set_device(device)
    torch.manual_seed(1234 + rank)

    model = Bek(device)
    head = model.head
    if ddp:
        head = torch.nn.parallel.DistributedDataParallel(head, device_ids=[local])
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))

    train = DataLoader(BekTrainSet(seed=17, rank=rank, world=world), batch_size=args.bs,
                       num_workers=args.workers, collate_fn=collate, prefetch_factor=4, persistent_workers=True)
    val = DataLoader(BekValSet(), batch_size=64, num_workers=4, collate_fn=collate) if rank == 0 else None

    os.makedirs(args.out, exist_ok=True)
    log = open(f"{args.out}/log.jsonl", "a") if rank == 0 else None
    it = iter(train)
    t0 = time.time()
    run_loss = 0.0
    for step in range(1, args.steps + 1):
        feats, flen, y = next(it)
        feats, flen, y = feats.to(device, non_blocking=True), flen.to(device), y.to(device)
        h, hl = model.encode(feats, flen)
        logits = head(h, hl)
        loss = F.cross_entropy(logits, y, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        if rank == 0 and step % 50 == 0:
            rate = step * args.bs * world / (time.time() - t0)
            print(f"step {step} loss {run_loss / 50:.4f} lr {sched.get_last_lr()[0]:.2e} {rate:.0f} clips/s", flush=True)
            log.write(json.dumps({"step": step, "loss": run_loss / 50, "clips_per_s": rate}) + "\n"); log.flush()
            run_loss = 0.0
        if rank == 0 and (step % args.eval_every == 0 or step == args.steps):
            r = evaluate(model, val, device)
            r["step"] = step
            print("EVAL", json.dumps(r, ensure_ascii=False), flush=True)
            log.write(json.dumps({"eval": r}, ensure_ascii=False) + "\n"); log.flush()
            sd = (head.module if ddp else head).state_dict()
            torch.save({"head": sd, "step": step, "args": vars(args)}, f"{args.out}/head_step{step}.pt")
            torch.save({"head": sd, "step": step, "args": vars(args)}, f"{args.out}/head_last.pt")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
