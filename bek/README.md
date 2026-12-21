# Bek — 技术文档

> 主页与主图见 [仓库根 README](../README.md)。本文是完整技术文档：
> 问题定义、架构、复现、接口、失效边界。

## 命名

**Bek** 取自 Georg von Békésy（1961 诺奖，耳蜗行波理论）：耳蜗在神经之前，
用一次机械「前向」就把声音分解成部位编码——Bek 也是这样，一次前向直接
给出判断，不转写、不生成。

同时 Bek 是 **bREaK** 的骨架（b·e·k）：它每一帧回答的就是这个 break 的
性质——**这口气是换气，还是让位**。这正是 M1 测出来的难点所在：1–2 秒的
停顿区间，四家现成方案误截断率全在 39–84%。

两层分工：**Békésy 讲怎么做**（神经之前的一次前向、System 1、不生成）；
**break 讲做什么**（判停顿性质）。互补不重叠。

**在 audio-Jev 这条路线（音频 + 问题 + 显式答案空间 → 一次前向出结构化决策）
上，把电话 agent 需要的那个决策做到 SOTA。** 刻意**又窄又硬**：窄 = 只做
System 1 声学决策，不碰语义、不碰生成、不做对话系统；硬 = 每格有数字、
有 CI、有失效边界、可复现。失效条目在 §5——**有失效和边界条件才是好
系统**，它们是交付物的一部分。

## 1. 问题定义（从 Jev 切出来）

Jev（Qwen-Audio-Jev）把问题定义成：**音频 + 自然语言问题 + 显式答案空间 →
一次前向出结构化决策**（Choice / Noul / Score 头，无自回归生成）。它把
**turn completion 列为 31 个任务里的一个 noul 命题**，整段 clip 口径
（`vendor/Qwen-Audio-Jev/examples/TASKS.md:88`）。

> Jev 把轮次完成当作「整段音频上的一个命题」。电话 agent 需要的是**同一个
> 命题的因果流式版本**：每 160–200ms、只看历史、还要同时回答「这是附和还是
> 真打断」「是主叫、旁人还是我自己的回声」，并且输出要能直接驱动停播动作。

这不是嘴上说的切法，有数字证明整段口径在电话场景不可用（Jev 是**同路线的
前作**，Bek 是它在电话场景的因果流式特化）：

- Jev-Tiny 在 eot-bench 中文 hold 误截断 **37–60%**（自家 benchmark 95.49%）；
- Jev-Tiny 流式只训了 VAD/SNR，轮次只有整段版，每步重算前缀无 KV cache；
- 它没有第二路（自身 TTS）输入，**结构上无法区分回声和用户**——电话免提的
  第一失败模式。

Bek 只回答**此刻声学上是什么情况**：有没有人说话、来源（主叫/旁人/回声/
噪声）、韵律结束感、附和 vs 真打断、播放中要不要立刻闭嘴。语义问题
（答案对不对、改口语义、用户意图）归文本层（Jev/LLM），见 `INTERFACE.md`。

## 2. 架构与部署形态（duck-then-stop）

```
   上行 16k mono（电话/麦克风）        agent 自己正在播的 TTS 波形（第二路）
          │                                   │
     ┌────▼─────┐        流式 AEC        ┌────▼──────┐
     │ 分帧/特征 │◄───────────────────────│ 参考对齐   │
     └────┬─────┘                        └───────────┘
   ┌──────┼───────────┬──────────────┬─────────────┐
   │      │           │              │             │
 SenseVoice 编码器   韵律 rms/f0/Δ   wespeaker     sym 门
 （冻结）           （v1.10 消融）    （软字段）    （v1 口径）
   │      │           │              │             │
   └──────┴────► BekHead（因果判头：GRU + 2 层 Transformer）
                      │
              P(interrupt) 每 60ms 一个判定点
                      │
  thr=0.35 ──► DUCK：压音量 ×0.3（−10.5dB）不停播，发事件请示 Jev
                      │   确认窗 [t+0.1, t+0.5] + 回声 Pearson 检查
  X=0.7s   ──► STOP：停播（Jev 超时未回 → 声学兜底）
```

- **两级形态**：duck（快路径，即时）→ stop（确认 + 仲裁）。闭嘴时延比换模型
  是 5.5× 的杠杆（OVERLAP-RESULTS），所以快路径不等任何未来音频。
- **回声检查**：stop 前查确认窗原始上行 vs agent 参考在 [0, 0.35s] 延迟上的
  Pearson 相关 ≥ 0.7（或上行 RMS < 1e-4）→ 判回声，不 stop。阈值不敏感
  （0.5–0.95 全档 SI 零残留），`ECHO_CORR_THR=None` 一键可退。
- **参数单一事实源** = `config.py`；`BekStream.from_config()` 与
  `agent/lk_agent.py` 默认值直接 import 它——裸跑 = 定稿。

## 3. Quickstart

```bash
# 环境：/cache/zhangjing/miniconda3/envs/voiceagent（funasr + torch + wespeaker）
export HOME=/cache/zhangjing PYTHONNOUSERSITE=1
P=/cache/zhangjing/miniconda3/envs/voiceagent/bin/python

# ① 自检：增量 push vs 整段前向逐帧对齐（GRU 严格因果应 <1e-3）
cd bek && $P -I pipeline.py --gpu 6

# ② 离线最小示例：事件抽取 / 阈值扫描口径见 eval/m3_bekv1.py
#    全量 KPI 复现（BEK-REPORT §7 命令表的一键入口）：
cd ../eval && ./run_final.sh offline          # 离线 KPI（GPU 6/7 可并行）

# ③ LiveKit 实环（定稿配置零旗标）：
cd ../agent && $P -I lk_agent.py              # 含 duck/stop/回声检查/软字段
```

权重与依赖：
- 判头 ckpt：`runs/bek_v110/head_last.pt`（**BekHead only，4.8 MB，随仓发布**，
  **CC BY 4.0**，R17 拍定——全文见仓库根 `LICENSE`；署名 HenryZ838978 /
  henryZ838978@aliyun.com + 项目名 Bek；训练数据三源均 CC BY 4.0；编码器
  不在许可范围、自备）——Bek 的全部贡献就是这个因果判头；
- 仓库为双许可（R19 拍定）：**代码（eval/、bek/*.py、agent/*.py 等实现与
  复现脚本）= Apache-2.0**（全文见仓库根 `LICENSE-CODE`）；权重与文档 =
  CC BY 4.0（见上）；
- 编码器：`models/SenseVoiceSmall`（**使用者自备**，从 FunASR / ModelScope
  下载到该路径；上游许可 `other`，本仓不转发第三方权重）；
- 说话人（软字段）：`models/wespeaker-resnet34`。

## 4. 接口摘要

详细契约（事件字段、时序、Bek↔Jev 仲裁协议、软字段 AUC/EER）= `INTERFACE.md`。

| 事件 | 产生条件 | 下游动作 |
|---|---|---|
| `duck` | P(interrupt) > 0.35（无声纹门，即时） | 音量 ×0.3 + 发 Jev 请示；带软字段 `speaker_sim` / `is_enrolled_speaker` / `seg_dur` / `prosody` |
| `stop` | duck 后确认窗内仍说话（k-of-1）∧ 非回声 | 停播；Jev 回 STOP/RESUME/IGNORE_SOURCE，超时 X=0.7s 声学兜底 |

运行契约：`push(user, agent)` 每 **192ms**（各 3072 样本 @16k），返回最近 3 帧
P(interrupt)（判定点间隔 60ms，滞后 35–155ms）；注册 `set_enroll(clip)` 必须
与上行**同通道**；agent 起播后 0.5s 保护窗。

## 5. 失效与边界（交付物的一部分，不是欠债）

| 条目 | 数字 | 出处 / 归属 |
|---|---|---|
| **P-1 GSM 编解码破时延线** | duck p90 **0.851s**（P-0 phone 0.467s；检出仍 199/200）；帧级丢包 2%/5% 几乎无损（0.483/0.499s，检出 200/200） | BEK-REPORT §1d。真实 AMR（码率自适应/DTX）行为不同，只有接 SIP 实测才能补 |
| **中文短打断缺口** | int 检出 **91.6/89.0%（clean/phone）**，英文 98.0/96.0%；重叠秒 = 英文 2.8×。漏判二分：55% 训练分布 + 25% 中文响应斜率 + 20% 评测口径 | BEK-REPORT §1b/§1b 漏判表。修复 = 补中文短打断数据重训头（M6 候选） |
| **babble 旁人误触发** | chorus babble FP **44.98%** | BEK-REPORT §3。声学上 babble 与打断同构，软字段 + 文本层兜 |
| **talking_to_other 声学同构地板** | stop 触发 100%（设计使然——v2 stop 不查声纹） | BEK-REPORT §3。「要不要理会」整条决策链在下游，靠软字段（clean 定点 FPR 3.7% / phone 12.1%）+ 文本层判定 |
| **附和误打断（自然 bc）** | duplex-cue v2-A **62.4/63.0%**（duck 口径；v1 gate 模式 0–2% 的对照在 BEK-REPORT §2） | v2 解耦说话人门的直接代价；Jev 仲裁救产品信任（重叠秒不赚，§4） |
| **丢包信道 duck 级自触发** | 2%/5% 丢包 SI duck 8.4%→**68.5%/85.9%**（SI stop 2% 档 0/298 零反弹；5% 档 **2/298 = 0.67% 破 <0.5% 线**——回声 Pearson 被丢包撕裂，corr 0.47/0.64 落阈值下方） | BEK-REPORT §1d。免提+丢包场景频繁音量抖动，可恢复（0.5s hang）。**stop 层 128× 衰减正是两级设计的效果**——5% 档确认层把 256 个 duck 误触发拦下 254 个（单层系统会抢话 256 次），失效点在 5%（3G 语音典型 <2%），修复（丢包感知阈值）列 M6 |

## 6. KPI 一句话版（全表 + CI 见 BEK-REPORT.md §2）

回声自打断 **0/298 = 0.00%**（2% 丢包下同；5% 档 2/298 失效点见 §5）；端到端 duck p90 **0.588s（clean，≤0.7 线）**；
实环 tick p90 **88.0ms**（5 分钟长通话零漂移）；单帧 **CPU 115.4ms / GPU
73.0ms**；主指标重叠秒/分钟 = silero 的 1/2（英文）、TEN 的 1/1.7（中文）。
对照口径注意：与 Nemotron VoiceChat 的 480ms **不可直接比**（端到端含语音
生成 vs 决策层，BEK-REPORT §1c）。

## 7. 复现与许可

- **showcase（离线可开，`showcase/`）**：`main.html` 主展示（一屏三区：问句 /
  three.js 3D 架构 / 左右对照——左 = silero/TEN 实测时序，右 = Bek，同一窗
  44s 六事件，`m5_magicdata_*.jsonl` 逐事件实测行驱动，事件 id 对齐，
  `baseline.lag=1.2`）；`index.html` 逐帧 P(interrupt) 案例（miss-a/b-late/
  ctrl-hi/ctrl-lo × clean/phone）；`echo.html` 丢包三档（duck/stop 两层分离）；
  `internal.html` 对内动因页（证据四等表）。音频素材由
  `eval/m5_showcase_dump.py` / `m5_showcase_echo.py` / `m5_showcase_main.py`
  重放生成（MagicData 学术许可，仅演示不进交付物）；three.js 已 vendor 进
  `showcase/vendor/`（不用 CDN）。
- 全部 KPI 一键复现：`eval/run_final.sh`；每格数字可追到 `eval/results/`
  下的结果 json（BEK-REPORT §7 有逐行命令表）。
- **数据合规**：MagicData（中文基线）限学术研究、禁止商用、**不进交付物**，
  只作内部基线（BEK-REPORT §1b 注记）；Jev 权重 CC BY-NC-SA，只做问题定义
  参照与基线；Nemotron（OpenMDW-1.1）仅作同 benchmark 报数参照，不构成路线
  比较（口径声明见 BEK-REPORT §1c）。
- Bek 自身依赖：SenseVoiceSmall（FunASR，Apache-2.0 类）、wespeaker-resnet34；
  判头 ckpt（BekHead only 4.8 MB）随仓发布（R11 已决），编码器自备见 §3。

## 6. Showcase 口径与边界

`showcase/xiangsheng.html` 两个场景，三方时序**均为实测，非为演示编排**。

**相声《学电台》56–86s（极端场景）**
- 郭德纲＝agent（连续表演），于谦＝用户上行；**13 个插话时刻为人工标注**，
  真值＝一次都不该让出话语权。
- 原始为**单声道混轨**，双轨由那 13 个标注点重建 —— **重叠在切轨时已损失**
  （实测仅余 8%），故本页**不报重叠率**。
- 为什么是地狱：轮次 benchmark 都假设「重叠、打断、退让是干净的」。相声里郭
  只是换气、话没说完，于谦插在缝里 —— **声学上是空白，语义上不是**。VAD 只有
  「有声/无声」一个维度，必然每次都触发。
- 音频**仅作内部演示，不随交付物分发**。

**MagicData 客服段（假设成立的场景）**
- 真实双轨，对端声道作为 agent 位，**非客服话术**；学术研究许可，不随交付物分发。
- 送 ASR 口径：有 stop → 从首个 stop 切到事件结束；TEN 无 stop 用 duck + 1.2s 滞后。
- Qwen-Audio-Jev 的 turn completion 是**整段 clip 口径、非因果流式**（其流式头只训
  VAD/SNR），按事件窗调用，与 TEN / Bek 的流式逐帧口径**不可直接比较**。

**工作点（thr）可配置**
- 相声需 thr≈0.9（极高触发密度），客服需 thr≈0.35（要保住真打断）；
  **固定阈值没有一个值能同时满足** —— 这是 `thr` 必须可配的业务理由（同 YOLO 的 conf/NMS）。
- v5 在线自适应（`base 0.35 / kp 0.05 / target 0.55 / kick 0.5`）：触发密度反馈调 thr，
  **无需训练、无需标注**。相声 5×2 重复全部 1 次误打断；MagicData int 检出 85.8/83.2%、
  bc 误打断 27.2/23.1%。
- **如实记**：v5 的价值是**跨场景同时过线**，不是单场景更优 —— 在 MagicData 单场景上，
  同样 27.2% bc 处固定阈值插值可得 ~87.4% int，v5 的 85.8% 略低 1.6pp，
  即 v5 落在权衡曲线上而非上方。
- MagicData 全量口径 = `arm_stats`，X=0.7，enrolled 过滤（n=328 = 173bc + 155int）。
  数据来源：`results/m6_thr*`、`m6_xs_thr*`、`m6_magicdata_mod_v5_*`、`m6_xs_v5_*`
  （M6 独立验收通过，`agent/AUDIT_PASS.m6-1209`）。
