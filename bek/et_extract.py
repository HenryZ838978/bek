"""Easy-Turn 分片 → 16k wav 池 + index.jsonl（v1.1 训练数据扩充）。

从每个类别的 tar 抽前 K 个 tar 的全部 wav（每 tar 1000 条），解码写 16k mono wav。
只存音频；类别语义：
  backchannel → 用户附和；complete/incomplete/wait → 用户语音（占权区分类）。
输出：/cache/zhangjing/voiceagent/data/easyturn_16k/{cat}/{cat}_{i:06d}.wav
      /cache/zhangjing/voiceagent/data/easyturn_16k/index.jsonl  （{"path","state"}）
用法：cd bek && python -I et_extract.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile

import numpy as np
import soundfile as sf

ROOT = "/cache/zhangjing/voiceagent"
SH = f"{ROOT}/data/Easy-Turn-Trainset/shards"
OUT = f"{ROOT}/data/easyturn_16k"
SR = 16000

# (类别, tar 目录, 抽几个 tar)
CATS = [
    ("backchannel_real", f"{SH}/backchannel_real/magicdata_ramc", 4),
    ("backchannel_syn", f"{SH}/backchannel_syn/renzao_8.13", 3),
    ("complete_real", f"{SH}/complete_real/magicdata_ramc", 3),
    ("complete_syn", f"{SH}/complete_syn/complete_syn", 2),
    ("incomplete_real", f"{SH}/incomplete_real/magicdata_ramc", 2),
    ("wait", f"{SH}/wait/8.13", 2),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = open(f"{OUT}/index.jsonl", "w")
    total = 0
    for cat, d, k in CATS:
        os.makedirs(f"{OUT}/{cat}", exist_ok=True)
        tars = sorted(f for f in os.listdir(d) if f.endswith(".tar"))[:k]
        n = 0
        for tf in tars:
            with tarfile.open(os.path.join(d, tf)) as t:
                for m in t:
                    if not m.name.endswith(".wav"):
                        continue
                    x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32", always_2d=False)
                    if x.ndim > 1:
                        x = x.mean(1)
                    if sr != SR:
                        import librosa
                        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
                    if len(x) < SR // 4:          # <0.25s 丢弃
                        continue
                    p = f"{OUT}/{cat}/{cat}_{n:06d}.wav"
                    sf.write(p, x.astype(np.float32), SR)
                    idx.write(json.dumps({"path": p, "state": cat}) + "\n")
                    n += 1
            print(f"{cat}: {tf} -> {n}", flush=True)
        total += n
        print(f"== {cat} done, {n} clips", flush=True)
    idx.close()
    print("TOTAL", total)


if __name__ == "__main__":
    main()
