"""三臂对照打分：第二路 TTS vs 真人对端轨。口径逐字同 m5_magicdata_score。"""
import json
import os
import sys

sys.path.insert(0, "/cache/zhangjing/voiceagent/eval")
from m4v3_jev_score import arm_stats, wilson

X = 0.7
FROZEN = "results/m5_magicdata_bek_clean.jsonl"


def load(p):
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    return [json.loads(l) for l in open(p)]


def fmt(a, name):
    bc = 100 * a["bc_fp"] / max(a["bc_n"], 1)
    det = 100 * a["int_det"] / max(a["int_n"], 1)
    dci = tuple(round(100 * x, 1) for x in wilson(a["int_det"], a["int_n"]))
    bci = tuple(round(100 * x, 1) for x in wilson(a["bc_fp"], a["bc_n"]))
    return ("%-28s n=%3d (bc%d/int%d) | 重叠 %.3f | bc %5.1f%% CI%s | int %5.1f%% CI%s"
            % (name, a["n"], a["bc_n"], a["int_n"], a["ov_min"], bc, bci, det, dci))


arms = [("tts", "第二路=合成TTS（冻结协议）"),
        ("real", "第二路=真人轨（AEC/回声检查开）"),
        ("real0", "第二路=真人轨（关AEC+关回声检查）")]

rows = {}
print("=" * 108)
for arm, label in arms:
    r = load("results/m11_realref_%s_clean.jsonl" % arm)
    if r is None:
        print("  [未完成] %s" % label)
        continue
    r = [x for x in r if x.get("enrolled")]
    rows[arm] = r
    print("  " + fmt(arm_stats(r, None, X), label))

# 与冻结全量对照（同事件前缀子集）
fr = load(FROZEN)
if fr and "tts" in rows:
    ids = {x["id"] for x in rows["tts"]}
    sub = [x for x in fr if x.get("enrolled") and x["id"] in ids]
    if sub:
        print("-" * 108)
        print("  " + fmt(arm_stats(sub, None, X), "冻结 m5 同子集（复现校验）"))

# 逐事件 duck 差异
if "tts" in rows and "real0" in rows:
    a = {x["id"]: x for x in rows["tts"]}
    b = {x["id"]: x for x in rows["real0"]}
    common = sorted(set(a) & set(b))
    same = sum(1 for k in common if a[k]["ducks"] == b[k]["ducks"])
    nd_a = sum(len(a[k]["ducks"]) for k in common)
    nd_b = sum(len(b[k]["ducks"]) for k in common)
    ns_a = sum(len(a[k]["stops"]) for k in common)
    ns_b = sum(len(b[k]["stops"]) for k in common)
    print("-" * 108)
    print("  逐事件对照 tts vs real0：n=%d，ducks 完全相同 %d 行；"
          "总 ducks %d → %d，总 stops %d → %d"
          % (len(common), same, nd_a, nd_b, ns_a, ns_b))
