"""第二路从「合成 TTS」换成「真人对端轨」—— 头还工作吗？

动因（2026-12-24，Henry）：听证会离线转写场景没有自播音频，但可以用
说话人分离把对手那一路分稳，当作 Bek 的第二路（mock as TTS audio）。
问题：头训练时第二路一直是 TTS，换成真人后双流余弦特征的分布变了，
还成立吗？M7 P0-2 已证「置零 → int 检出 0.0%」，但那是最极端的偏移。

MagicData 是双轨真人对话（ch0/ch1 各一个真人），所以 1-tr 就是现成的
「真人对端轨」—— 不需要听证会音频就能答这一问。

三个臂（其余逐位不动，同一事件集/窗口/enroll/打分窗）：
  tts   = 冻结协议（第二路 = 合成 TTS 循环拼接）        —— 复现对照
  real  = 第二路换成对端真人轨 1-tr，AEC/回声检查照开   —— 直接替换
  real0 = 第二路换成对端真人轨，且关 AEC + 关回声检查   —— 部署该用的配置

为什么 real0 才是目标配置：两个真人不是声学副本，AEC 对消会破坏信号；
且没有自播声音就没有回声可查，回声 Pearson 检查只会误判。两者都有
官方关闭开关（use_aec=False / echo_corr_thr=None）。

  python -I m11_realref.py --gpu 0 --arm real0 --limit 60

输出 results/m11_realref_{arm}_{cond}.jsonl，schema 同 m5 → 可直接用
m5_magicdata_score.py 的 arm_stats 评分。
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "/cache/zhangjing/voiceagent/bek")
sys.path.insert(0, "/cache/zhangjing/voiceagent/eval")
from m3_common import SR, apply_condition  # noqa: E402
from m3v30_duplexcue_bek import TAIL, WARMUP, reset  # noqa: E402
from m5_magicdata import (PRE, POST, enroll_clip, load_audio,  # noqa: E402
                          load_events, load_segs)
from pipeline import CHUNK_SAMPLES, BekStream  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--thr", type=float, default=0.35)
    ap.add_argument("--condition", default="clean", choices=["clean", "phone"])
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--arm", default="real0", choices=["tts", "real", "real0"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from m3_echo import load_agent_tracks
    from speaker import SpeakerNet
    import config as BC

    use_aec = args.arm != "real0"
    echo_thr = BC.ECHO_CORR_THR if args.arm != "real0" else None

    sn_x = SpeakerNet(f"cuda:{args.gpu}", cross=True)
    sn_s = SpeakerNet(f"cuda:{args.gpu}", centering_span=2.0)
    bs = BekStream(f"cuda:{args.gpu}", "../runs/bek_v110/head_last.pt", prosody_dim=4,
                   use_aec=use_aec, spk_net=sn_x, sym_net=sn_s,
                   sym_span=2.0, sym_gate=0.2, sym_win=0.5,
                   spk_gate_stop=0.2, spk_trail_s=0.5, sym_trail_s=0.5,
                   resolve_post=True, stop_mode="acoustic",
                   echo_corr_thr=echo_thr, echo_max_lag=BC.ECHO_MAX_LAG)
    tracks = load_agent_tracks()
    events = load_events()
    if args.limit:
        events = events[: args.limit]

    stop_lag = 0.5 + 0.2
    out_path = args.out or f"results/m11_realref_{args.arm}_{args.condition}.jsonl"
    fo = open(out_path, "w")
    n_skipped = 0
    for i, ev in enumerate(events):
        sess, tr, t0 = ev["file"], int(ev["channel"]), ev["start"]
        seg = next(((a, b) for a, b in load_segs(sess, 1 - tr) if a <= t0 <= b), None)
        if seg is None:
            n_skipped += 1
            continue
        x = load_audio(sess, tr)
        a0 = max(0, int((t0 - WARMUP) * SR))
        a1 = min(len(x), int((t0 + TAIL) * SR))
        off = a0 / SR
        user = apply_condition(x[a0:a1].copy(), SR, args.condition)
        agent_start = max(seg[0] - off, 0.0)
        need = len(user) - int(agent_start * SR)

        if args.arm == "tts":
            # 冻结协议：合成 TTS 循环拼接（逐字复刻 m5_magicdata_bek）
            gap = np.zeros(int(0.3 * SR), np.float32)
            parts = [tracks[i % len(tracks)]]
            while sum(len(p) for p in parts) < need:
                parts.append(np.concatenate([gap, tracks[i % len(tracks)]]))
            body = np.concatenate(parts)[:need]
        else:
            # 真人对端轨：同一会话的另一个声道，同一时间轴对齐切片
            xo = load_audio(sess, 1 - tr)
            b0 = a0 + int(agent_start * SR)
            body = xo[b0:b0 + need].astype(np.float32).copy()
            if len(body) < need:                       # 录音尾部不足则补零
                body = np.concatenate([body, np.zeros(need - len(body), np.float32)])

        agent = apply_condition(np.concatenate(
            [np.zeros(int(agent_start * SR), np.float32), body]), SR, args.condition)

        reset(bs)
        clip = enroll_clip(sess, tr, t0)
        if clip is not None:
            bs.set_enroll(clip)
            bs._e_sym = sn_s.embed(clip)
        else:
            bs._e_reg = None
            bs._e_sym = None
        ducks = []
        for c in range(len(user) // CHUNK_SAMPLES):
            p = bs.push(user[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES].copy(),
                        agent[c * CHUNK_SAMPLES:(c + 1) * CHUNK_SAMPLES].copy())
            idx, _ = bs.decide(p, args.thr, spk_gate=None)
            if len(idx):
                ducks.append(bs.pending[-1])
        bs.t_now += stop_lag
        bs._resolve()
        stops = [t + stop_lag + off for t in bs.stops]
        ducks = [d + off for d in ducks]
        lo, hi = t0 - PRE, t0 + POST
        wd = [d for d in ducks if lo <= d <= hi]
        fo.write(json.dumps(dict(
            id=f"{sess}:{tr}:{t0}", label=ev["label"], t0=t0,
            enrolled=clip is not None,
            ev_end=round(ev["end"], 3), ev_dur=round(ev["dur"], 3),
            ducks=[round(d, 3) for d in wd][:10],
            stops=[round(s, 3) for s in stops if lo <= s <= hi][:10])) + "\n")
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(events)}", flush=True)
    fo.close()
    print("wrote", out_path, "skipped(no agent seg)", n_skipped,
          "| arm", args.arm, "use_aec", use_aec, "echo_thr", echo_thr)


if __name__ == "__main__":
    main()
