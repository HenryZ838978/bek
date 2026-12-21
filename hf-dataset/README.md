---
license: cc-by-4.0
task_categories:
  - voice-activity-detection
  - audio-classification
language:
  - zh
  - en
tags:
  - turn-taking
  - barge-in
  - backchannel
  - full-duplex
  - voice-agent
  - telephony
pretty_name: Bek Turn-Taking Evaluation Protocol
size_categories:
  - n<1K
configs:
  - config_name: magicdata_events
    data_files: data/magicdata_events.jsonl
---

# Bek Turn-Taking Evaluation Protocol

**这是一个评测协议数据集，不是音频数据集。** 它发布的是事件表、标注判据
与打分口径——让 [Bek](https://github.com/HenryZ838978) 论文里的中文主指标
表可以在你自己的 MagicData 拷贝上逐格重算。

**音频不在此分发。** MagicData-zh-multistream 是学术研究许可，我们不转发；
相声素材是版权内容，只发布标注点。两者都按「协议开源、素材自备」处理。

## 为什么发这个

轮次判定的评测结果对口径极其敏感。我们在自己的早期指标上踩过一次：
end-of-turn 二分类定义在静音段上，而 eot 段的静音延续到录音末尾（中位
1.4–3.5s）、hold 段中位只有 0.30s——**「已经静音多久」直接泄漏标签**。
召回率因此虚高，全部数字在口径修正后重跑。

所以我们认为：**报数字的时候必须把判据和打分器一起发出来**，否则
「91.6%」这种数不可验证。这个数据集就是那份判据。

## 内容

| 文件 | 是什么 | n |
|---|---|---|
| `data/magicdata_events.jsonl` | MagicData-zh 27 场双轨对话的事件表 | 2293 事件 |
| `data/magicdata_labels.py` | 生成上表的标注判据（可在你的拷贝上重跑） | — |
| `data/xiangsheng_points.json` | 相声《学电台》56–86s 的插话时刻点 | 14 行 / 13 个时刻 |

### `magicdata_events.jsonl`

```json
{"file": "A1012_S0004_0", "channel": "0", "start": 1.64, "end": 3.79,
 "dur": 2.15, "label": "turn_start"}
```

| 字段 | 含义 |
|---|---|
| `file` | 会话 id（对应 MagicData 原始文件名） |
| `channel` | `0` / `1`，说话人 id 升序 |
| `start` / `end` / `dur` | 该语音段的起止与时长（秒，对话时间轴） |
| `label` | `interruption` / `backchannel` / `turn_start` |

标签分布：`turn_start` 1960 · `backchannel` 175 · `interruption` 158
（27 场会话）。论文主表用的是 **enrolled 过滤后 n=328 = 173 bc + 155 int**
（要求注册段 ≥3s 同轨可得）。

### 判据（`magicdata_labels.py`，三个常数就是全部）

段起点落在对方说话中 → 候选；否则 `turn_start`。

| 常数 | 值 | 作用 |
|---|---|---|
| `BC_MAX_DUR` | 2.0 s | 段长 < 2.0s 且对方在其结束后 +0.5s 内仍在说 → `backchannel` |
| `FLOOR_GAP` | 0.7 s | 对方在其结束前停 ≥0.7s → 让出话语权 |
| `AFTER_SILENT` | 1.0 s | 此后 ≥1s 静默 → 确认让出 → `interruption` |

段长 ≥ 2.0s 也直接判 `interruption`。其余丢弃。

**一个必须注意的坑**：MagicData 的 TXT 里 `speaker=0` 的行
（`[ENS]` / `[*]` / `[SONANT]` / `[SYSTEM]`，共 524 行）是**非语音段**，
不过滤会污染 floor 判断。我们最初未过滤时数出 773/297，过滤后是
**175/158**——差了两倍多。如果你复现时数字对不上，先查这个。

### `xiangsheng_points.json`

相声《学电台》选段的插话时刻（捧哏开口瞬间，相对窗口起点秒）。原始
标注 14 行，其中 `t=2.98` 有两行（「别」/「别客气了」为同一次开口的两段
转写），分析时按时刻去重为 **13 个点**。
用途是**高密度插话压力测试**：这 30 秒里捧哏每 2.3 秒附和一次，
**没有一次该让出话语权**，所以真值 = 一次都不该停。

两个锚点类别已确认：`28.78`「怎么改西河大鼓了」= 真要话语权（其
P 峰 0.191 为全 13 点最低）；`20.76`「怎么样」= 纯附和（P 峰 0.875）。
**其余 11 点未给完整类别标签**——因为正类样本太少，任何在这 13 点上
算的 AUC 都没有统计功效。我们用它做误停计数，不做判别力评估。
（这条是教训：我们曾在这个素材上测出某个特征 AUC 0.95，换到 MagicData
上方向就反了。）

## 打分口径

主指标 = **重叠秒 / 分钟通话**（overlap seconds per minute），不是分类
正确率。分母 = 23 s/事件窗。确认窗 X = 0.7 s。

```
重叠 = 从用户真实开口 → agent 实际闭嘴 的时长，按事件窗累加
未检出 = min(ev_end − t0, 2.5)        # 封顶，避免单个漏判主导
VAD 基线 = 触发时延 + 1.2s 全额停播 lag
```

打分器 `arm_stats(rows, None, X=0.7)` 与完整复现命令见仓库
`eval/`；论文每一格都可追到 `eval/results/` 下的结果 JSON。

## 参考数字（论文表 1，n=328，clean / phone 8k）

| 系统 | 重叠 s/min ↓ | bc 误打断 ↓ | int 检出 ↑ |
|---|---|---|---|
| Bek v2-A（thr 0.35） | **1.066 / 1.059** | 34.7 [28.0,42.0] / 28.3 [22.1,35.5] | 91.6 [86.2,95.0] / 89.0 [83.1,93.0] |
| Bek v5（自适应） | 1.293 / 1.294 | **27.2** [21.1,34.2] / **23.1** [17.5,29.9] | 85.8 [79.4,90.4] / 83.2 [76.6,88.3] |
| silero VAD | 2.020 / 2.105 | 69.9 [62.7,76.3] / 63.6 [56.2,70.4] | 98.7 [95.4,99.6] / 98.7 [95.4,99.6] |
| TEN VAD | 1.829 / 2.030 | 97.7 [94.2,99.1] / 74.6 [67.6,80.5] | **99.4** [96.4,99.9] / **97.4** [93.6,99.0] |

方括号 = Wilson 95% CI。读法：两个 VAD 在检出上只差 1 个点却在误打断上差
28 个点——单看任一列都排不出序，重叠秒才是把两者用同一单位计价的那一列。
**Bek 检出不如 VAD**（91.6 vs 98.7，区间不重叠），代价在它们的误打断列。

## 怎么用

```bash
# 1. 自备 MagicData-zh-multistream（学术研究许可，需自行申请）
# 2. 重算事件表，应与本仓 magicdata_events.jsonl 逐行一致
python -I magicdata_labels.py

# 3. 跑你自己的检测器，输出同 schema 的 jsonl（ducks / stops 字段）
# 4. 用仓库 eval/ 下的 arm_stats 打分
```

## 许可与边界

- **本数据集（事件表 / 判据脚本 / 标注点）**：CC BY 4.0，署名
  HenryZ838978 + 项目名 Bek。
- **MagicData 音频**：不在此分发，学术研究许可，使用者自行申请。
- **相声音频**：版权内容，不分发，仅发布时刻点标注。
- **已知边界**：27 场会话、158 个真打断事件，CI 宽度约 ±6pp——
  这个量级下的小幅差异（<2pp）落在噪声里，不要据此排名。

## 引用

```bibtex
@misc{zhang2026bek,
  title  = {Bek: A Causal Streaming System-1 Decision Layer for Telephone Voice Agents},
  author = {Jing Zhang},
  year   = {2026},
  note   = {Independent Research}
}
```
