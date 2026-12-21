"""MagicData-zh-multistream → 打断/附和事件标签表（M5-1 中文主指标）。

照 duplexcue_labels.py 的 schema 和判据（BC_MAX_DUR 2.0 / FLOOR_GAP 0.7 /
AFTER_SILENT 1.0），TXT 段标注直接当转录段用（不跑 VAD 重切）：
- 段起点落在对方说话中 → 候选
- backchannel：段长 < 2.0s 且对方在其结束后 +0.5s 内仍在说
- interruption：对方在其结束前停 ≥0.7s 且此后 ≥1s 静默，或段长 ≥ 2.0s
- 其余丢弃；不重叠 → turn_start
TXT 里 speaker=0 的行（[ENS]/[*]/[SONANT]/[SYSTEM]）是非语音段，必须过滤，
否则会被当成说话段污染 floor 判断。音频已是 16k mono 双轨对齐，直接读 WAV/
原始文件，不落中间副本（磁盘 88%）。
输出：eval/results/magicdata_events.jsonl（schema 同 duplexcue_events.jsonl：
file=会话 id，channel 0/1 = 说话人 id 升序）。

  python -I magicdata_labels.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m3_common import ROOT  # noqa: E402

MD = f"{ROOT}/data/magicdata-zh-multistream"
BC_MAX_DUR = 2.0
FLOOR_GAP = 0.7
AFTER_SILENT = 1.0
LINE = re.compile(r"^\[([\d.]+),([\d.]+)\]\t(\S+)\t(\S+)\t(.*)$")


def load_segs(txt_path: str) -> list[tuple[float, float]]:
    """TXT → 说话段（speaker=0 非语音行过滤）。"""
    out = []
    for l in open(txt_path, encoding="utf-8-sig"):
        m = LINE.match(l.strip())
        if not m or m.group(3) == "0":
            continue
        out.append((float(m.group(1)), float(m.group(2))))
    return sorted(out)


def other_speaking_at(segs, t):
    return any(a <= t <= b for a, b in segs)


def other_silence_after(segs, t_end, gap=AFTER_SILENT):
    for a, b in segs:
        if a <= t_end + gap - 0.2 and b >= t_end:
            return False
    return True


def main():
    sess = {}
    for w in sorted(glob.glob(f"{MD}/WAV/*.wav")):
        stem = os.path.basename(w)[:-4]
        m = re.match(r"^(.*)_G(\d+)$", stem)
        sess.setdefault(m.group(1), []).append(m.group(2))
    n = {"backchannel": 0, "interruption": 0, "turn_start": 0, "dropped": 0}
    onset_during_other = 0
    out = open(f"{ROOT}/eval/results/magicdata_events.jsonl", "w")
    for s, spks in sorted(sess.items()):
        assert len(spks) == 2, s
        segs = {tr: load_segs(f"{MD}/TXT/{s}_G{g}.txt")
                for tr, g in enumerate(sorted(spks))}
        for tr in (0, 1):
            oth = segs[1 - tr]
            for a, b in segs[tr]:
                dur = b - a
                ev = dict(file=s, channel=str(tr), start=round(a, 3),
                          end=round(b, 3), dur=round(dur, 3))
                if not other_speaking_at(oth, a):
                    ev["label"] = "turn_start"
                    n["turn_start"] += 1
                else:
                    onset_during_other += 1
                    if dur < BC_MAX_DUR and other_speaking_at(oth, b + 0.5):
                        ev["label"] = "backchannel"
                        n["backchannel"] += 1
                    elif other_silence_after(oth, b) or dur >= 2.0:
                        ev["label"] = "interruption"
                        n["interruption"] += 1
                    else:
                        n["dropped"] += 1
                        continue
                out.write(json.dumps(ev) + "\n")
    out.close()
    print("SESSIONS", len(sess))
    print("ONSET_DURING_OTHER", onset_during_other,
          "| <1s:", sum(1 for l in open(
              f"{ROOT}/eval/results/magicdata_events.jsonl")
              if (e := json.loads(l))["label"] != "turn_start"
              and e["dur"] < 1.0))
    print("EVENTS", json.dumps(n))


if __name__ == "__main__":
    main()
