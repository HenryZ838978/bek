# Bek 接口文档（下游：Jev/LLM 文本层、Samantha Joi 路由）

Bek = 耳蜗：一次前向只回答**此刻声学上是什么情况**。本文定义它对外的事件、字段、
时序契约与 **Bek↔Jev 仲裁协议**（§3）。所有字段名与 `bek/pipeline.py` 的
`BekStream`、`agent/lk_agent.py` 的实环日志一一对应。

**版本**：v2（2026-12-06，H2 边界重划）。与 v1 的差别：
1. **stop 与说话人门解耦**（H2-1）：stop = 纯声学确认（`stop_mode="acoustic"`，
   duck 后确认窗内头输出 k-of-n 过 thr），不再查 sym/cross/ECAPA。旁人说话、
   talking_to_other 的「要不要理会」归 LLM/路由——Bek 只给**软字段**（§4）。
   MUSAN 旁人 / FD background / talking_to_other 不再是 Bek 的 stop KPI，
   改报字段区分度（AUC/EER）。
2. **duck 撤回语义升级为仲裁协议**（H2-2）：duck 后 Bek 请示 Jev 文本层
   STOP / RESUME / IGNORE_SOURCE，超时 X ms 兜底走自身声学 stop（§3）。
3. **时延第一优先**（H2-3）：duck→stop 从 1.2s 缩到 0.7s（声学确认无需 sym
   的未来音频）；实环 tick p90 88.0ms（5 分钟长通话 n=1567，滞后零漂移）。

参数单一事实源 = `bek/config.py`（`STOP_MODE="acoustic"`、`ACOUSTIC_K=1`、
`IS_ENROLLED_THR=0.20`）；`BekStream.from_config()` / `lk_agent.py` 默认即为定稿。
v1 定稿（gate 模式，E4 + 两级门）数字见 BEK-REPORT v1 对照列，评测脚本
`--stop-mode gate`（默认）保历史口径。

---

## 0. 运行契约（host 必须提供的东西）

| 项 | 值 / 规则 | 说明 |
|---|---|---|
| 帧节奏 | `push(user, agent)` 每 **192ms** 一次，各恰 `CHUNK_SAMPLES`(3072) @16k mono float32 | agent = 自己正在播的 TTS 波形（**第二路输入**，AEC/回声防护必需） |
| 返回 | 最近 3 帧 `P(interrupt)`（帧中心 = chunk 末 −0.157 / −0.095 / −0.035s） | 每 60ms 一个判定点，滞后 35–155ms |
| 注册 | `set_enroll(clip)`，取用户第一轮问候（≥3s，≤10s） | **必须与上行同通道**（phone 通话用 phone 音频注册——错配会把真打断相似度压到与旁人重叠，m3v34 实测 det 86.5→69%）。v2 里注册只喂软字段，不再拦 stop，但错配同样毁字段质量 |
| agent 起播沿 | Bek 自检（RMS>0.01），起播后 **0.5s 保护窗**内不触发 | AEC 锁定需要 ~0.5s，窗内自己的 TTS 起音会假触发 |

**Bek 不回答的问题**（给文本层）：语义/答案对错、「5…338」是否完整实体、改口语义、
用户意图、说话内容是否对着 agent、旁人说话要不要理会。

## 1. 事件（对话时钟 t = 通话开始起秒）

### `duck` —— 候选抢话，压音量不停播 + 请示 Jev（§3）
```
{"ev":"duck", "t_duck": 12.483, "p_int": 0.87,
 "speaker_sim": 0.14, "is_enrolled_speaker": false,
 "seg_dur": 0.61,
 "prosody": {"rms": 0.055, "conf": 0.645, "f0": 0.27, "f0_soft": 0.174,
             "rms_delta": 2.055, "f0_delta": 0.27}}
```
- 产生条件：P(interrupt) > thr(0.35)，**无声纹门**（acoustic 模式，即时，无滞后）。
- 下游动作：TTS 音量 ×0.3（−10.5dB），**不弃播**；同时把本事件发给 Jev 仲裁。
- 软字段（决策不依赖，给下游判来源/附和）：
  - `speaker_sim` = duck 时刻注册余弦（wespeaker cross，null = 未注册）；
  - `is_enrolled_speaker` = `speaker_sim ≥ 0.20`（`config.IS_ENROLLED_THR`）——
    区分度见 §4；
  - `seg_dur` = 该用户语音段**已持续**时长（AEC 后 RMS>5e-3 起算，0.38s 静音断段）；
  - `prosody` = duck 时刻韵律摘要（近 0.96s 用户流）：`rms`/`conf`/`f0`/`f0_soft`
    为末帧值（口径见 `prosody.py`），`*_delta` 为近 ~0.9s 走向——**rms 升 + f0
    上行 = 真打断侧；平/降 = 附和侧**（这是 v1.10 加韵律特征的依据）。
- 时延口径：**这就是「闭嘴时延」的主口径起点**（端到端 duck p90 ≤0.7s clean）。

### `stop` —— 确认真打断，停播
```
{"ev":"stop", "t_duck": 12.483, "s": 13.183, "p_conf": 0.91}
```
- 产生条件（两条路径，先到先得）：
  1. **Jev 提前 STOP**（§3，t < t_duck+X）；
  2. **声学兜底**：t_duck+X（X=0.7s）时，确认窗 [t_duck+0.1, t_duck+0.5] 内
     头 P(interrupt) 头 `ACOUSTIC_K`(1) 个值 > thr —— 「AEC 之后还在说话」。
     X = sym_win(0.5)+0.2 解算余量，纯头窗无需未来音频。
     声学确认过后还要过**回声检查**（v2-验收 P0-1，2026-12-06）：确认窗
     原始上行（AEC 前）vs 正在播的 agent 音频在延迟 [0, ECHO_MAX_LAG(0.35s)]
     上的最大 Pearson 相关 ≥ ECHO_CORR_THR(0.7)，或确认窗上行 RMS < 1e-4
     （近静音，无真人可能）→ 判为回声/自噪声，**不发 stop**（duck 照发
     可恢复）。回声源检测归 Bek 本职，不是说话人门。
     **一键可退（R7）**：`config.ECHO_CORR_THR = None`（部署侧
     `lk_agent.py --echo-corr-thr none`）即完全关闭回声检查、恢复旧行为——
     若部署侧选择把回声交给文本层（Jev 用 ASR 文本 vs 自播 TTS 文本匹配），
     无需改代码。R7（2026-12-07）已拍板本检查为定稿默认。
- 下游动作：停播。
- 字段：`p_conf` = 确认窗内最高 P(interrupt)。v1 的 sym/cross/v2/floor_uncertain
  字段随 gate 模式一并退役（软字段已在 duck 事件给过；stop 时刻不再重复算）。

### `unduck` / `resume` —— duck 未被确认，恢复音量
```
{"ev":"unduck", "t": 13.1, "ducked_for": 0.62}
```
- 产生条件：Jev 回 RESUME（§3），或无 stop 路径下头停火超 `duck_hang`(0.5s)。

### `fire`（单门退化模式，仅无声纹网络时）—— 定稿不用。

## 2. 状态机

```
IDLE ──duck──► DUCKED ──┬─Jev STOP（< X）──────────► STOP_CONFIRMED ──┐
                        ├─超时 X 且声学确认过门─────► STOP_CONFIRMED ──┤
                        ├─Jev RESUME─────────────────► IDLE（音量恢复）  │
                        └─Jev IGNORE_SOURCE / 停火───► IDLE（+源抑制窗） │
                                                                       │
                                     §3 撤回 or 停播完成 ◄──────────────┘
```

## 3. Bek↔Jev 仲裁协议（v2 核心）

**动机**：附和 vs 真打断的语义判断归文本层（H2-2），但文本层慢（ASR 出词要
几百 ms~1s）；Bek 的 duck 快但会错。协议把「duck 后停不停」拆成两级：
duck 立即执行（可恢复的保守动作），stop 交给仲裁。

**消息流**（事件总线 / 回调，字段与 §1 duck 事件一致）：

```
Bek → Jev： DUCK{t_duck, p_int, speaker_sim, is_enrolled_speaker,
                seg_dur, prosody{...}}
Jev → Bek（X ms 内，任选其一）：
  STOP            停播（早于兜底即生效）
  RESUME          恢复音量，取消本次兜底 stop（= v1 stop 撤回的产品化）
  IGNORE_SOURCE   判为旁人/回声：恢复音量 + 对该来源后续 ~2s 内的触发降权
```

- **超时兜底**：Jev 在 **X = 0.7s** 内未回复 → Bek 走自身声学 stop（§1 路径 2）。
  **X 定标准则（R6-3）**：在 m4v3 X 扫描（0.7/1.0/1.5s，oracle 与真实 ASR 两版）
  里**取重叠秒/分钟最低的一档**，同时报「Jev 在 X 内来得及回复的比例」——该
  比例过低说明该档的仲裁只是名义存在，宁可用声学兜底。下界 = Bek 声学确认 lag
  （0.7s，再短等于没有兜底）。
  **定稿扫描结果（2026-12-06，duplex-cue n=976/条件，表见 BEK-REPORT v2 §1/§4）**：
  X=0.7 在 clean/phone 两条件、A/oracle/ASR 三 arm 的重叠秒/分钟**全部最低**
  （clean 0.376–0.392 / phone 0.371–0.385）→ **X = 0.7s 定稿**。如实注：该档
  oracle 来得及 18.4/21.9%、真实 ASR 37.8/34.9%——文本层仲裁在 X=0.7 内接近
  名义存在，Jev 的现实价值是提前 STOP（部分真打断早停）而非撤回救 bc；要救
  bc（55→35~43%）需 X≥1.0，代价 = int 误撤 8–19% + 重叠 +0.03~0.06 s/min，
  按主指标优先原则不取。
- **Jev 决策依据**（协议不规定，仅供参考）：ASR 文本命中附和词表 + `seg_dur`
  短 → RESUME；明显新话题/问句 → STOP；`is_enrolled_speaker=false` 且内容非
  指向 agent → IGNORE_SOURCE。
- **撤回后的止损**：RESUME 后 1s 内用户继续开口且过门 → 正常走新一轮
  duck→仲裁（无新参数）。v1 §3 的纯时长撤回规则（段 <1.0s）保留为 Jev 不可用
  时的降级规则。
- **时序保证**：Bek 不阻塞等待 Jev（duck→X 内音频照常 push）；Jev 迟到的
  STOP 丢弃（已过兜底点）、迟到的 RESUME 丢弃（已停播走 v1 撤回语义）。

## 4. 说话人软字段（原 floor_uncertain 钩子的替代）

v1 用 `floor_uncertain` 暴露「证据不足」；v2 直接把证据给全，判权在下游：

- `speaker_sim`（duck 时刻 wespeaker cross 注册余弦）与 `is_enrolled_speaker`
  （≥0.20）在「注册主叫 vs 旁人」上的区分度：MUSAN（SIR 0–20）/ FD
  background_speech 的 AUC / EER / 定点 FPR-TPR——clean 与 phone 匹配注册
  两种条件，数字见 BEK-REPORT v2「下游字段质量」节（`eval/m4v2_spkfields.py`）。
- **已知地板**：talking_to_other（说话人就是注册者，只是在对屋里第三个人说话）
  声学同构，字段无法区分「对谁说」——归 Jev/LLM 用内容判定，Bek 只能保证
  duck（不丢抢话权）+ 软字段如实输出。
- Joi 路由用 `is_enrolled_speaker` 决定上行送 Jev 还是弃播；用 RESUME/
  IGNORE_SOURCE 回执对齐自己的状态。

## 5. 时延预算（端到端，供下游排优先级）

| 段 | 量级 |
|---|---|
| 用户开口 → Bek duck 判出（离线口径） | duck 主口径见 KPI 表；实环 3 样本 e2e 0.604/0.616s（clean） |
| duck → stop | 声学兜底固定 **0.7s**（X）；Jev 提前 STOP 可缩短 |
| 实环 tick（push+decide 一轮） | p90 **88.0ms**（5 分钟长通话 n=1567，无滞后累积）；GPU 前向 ~5ms，其余为 push 编码 |
| 韵律/seg_dur 软字段 | 只在 duck 时刻一次 CPU 同步（`prosody_snapshot`），不在热路径 |
| 声纹 sim | duck 时刻一次 wespeaker 前向（decide 内，已含在 tick 预算） |

## 6. 输入/输出边界一览

```
host ──user 16k mono────┐
host ──agent TTS 参考────┤
host ──set_enroll(首轮)──┤
                       ▼
                  BekStream（stop_mode=acoustic）
                       │
        duck 事件（p_int + speaker_sim/is_enrolled + seg_dur + prosody）
        stop 兜底（X=0.7s 声学确认）／ unduck
                       │            ▲
                       ▼            │ STOP / RESUME / IGNORE_SOURCE（X ms 内）
        Jev/LLM（语义层：附和词、指向性、意图）
        Joi 路由（Samantha：is_enrolled_speaker → 上行取舍）
```
