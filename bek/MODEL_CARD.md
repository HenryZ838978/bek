# Bek v110 — 模型卡（HF-style）

**权重已发布（Henry 定，R11）**：**BekHead only，4.8 MB**
（`runs/bek_v110/head_last.pt`）——Bek 的全部贡献就是这个因果判头，
编码器是现成的、冻结的，「窄」是字面意义上的。**编码器不分发**：
上游 SenseVoiceSmall（901 MB，`license: other`，未核清可再分发性）
由使用者自备——从 FunASR / ModelScope 下载到 `models/SenseVoiceSmall`
（期望路径），由使用者自行确认其许可合规。

## 模型描述

电话 agent 的音频 System 1 决策层（命名双关：Békésy——神经之前的一次
机械「前向」即耳蜗行波分解；bREaK 的骨架 b·e·k——每帧回答这个 break
的性质，换气还是让位）：冻结 SenseVoiceSmall 编码器 +
小型判头（512→256 投影 + 2 层 Transformer + 注意力池化），一次前向只回答
**此刻声学上是什么情况**——有没有人说话、来源（主叫/旁人/回声/噪声）、
韵律结束感、附和 vs 真打断、播放中要不要立刻闭嘴。语义问题归文本层
（Jev/LLM）。问题定义与架构见 `README.md`，接口契约见 `INTERFACE.md`。

- 开发者：HenryZ838978（henryZ838978@aliyun.com）
- 版本：v110（2026-12-05 定稿配置冻结）
- 类型：因果流式分类头（4 类：complete / wait / interrupt / noise），
  P(interrupt) 每 60ms 一个判定点
- 许可（双许可，R19 拍定）：**本卡与 BekHead 权重（4.8 MB）= CC BY 4.0**
  （R17 拍定，全文见仓库根 `LICENSE`）；**代码（eval/、bek/*.py、agent/*.py
  等实现与复现脚本）= Apache-2.0**（全文见仓库根 `LICENSE-CODE`）
  - **编码器不在本许可范围**：SenseVoiceSmall 由使用者自备，上游许可
    `other`（FunASR 发布），合规由使用者自行确认；本卡不转发第三方权重；
  - 署名要求（CC BY 的 BY）：引用时署 **HenryZ838978
    （henryZ838978@aliyun.com）+ 项目名 Bek**；
  - 训练数据三源均为 CC BY 4.0（Easy-Turn trainset / smart-turn v3.1 test /
    perit-duplex-support-en；smart-turn v3.2 README 未声明 license 字段，
    按 v3.1 同源处理，若其页面另有声明照页面写），按各自要求署名；
    MagicData 仅内部基线、不进权重训练集、不随交付物分发。

## 用途

**直接用途**：电话/语音 agent 的实时打断决策（duck 压音量 + stop 停播）、
回声自打断防护（第二路 TTS 参考 + Pearson 相关检查）、旁人/附和软字段
（speaker_sim / is_enrolled_speaker / seg_dur / prosody）供下游仲裁。

**非用途**：语义理解、答案对错、用户意图、轮次内容判定（归文本层）；
非电话场景未验证。

## 输入 / 输出契约

- 输入：上行 16k mono（192ms/3072 样本每 push）+ agent 正在播的 TTS 波形
  （第二路，回声防护必需）；注册 clip（≥3s，**必须与上行同通道**）。
- 输出：最近 3 帧 P(interrupt)（滞后 35–155ms）；事件 `duck` / `stop`
  （字段与仲裁协议见 `INTERFACE.md` §1/§3）。

## KPI（定稿配置，全部可复现 `eval/run_final.sh`，带 CI 的全表见 BEK-REPORT.md）

| 指标 | 数字 |
|---|---|
| echo 自打断（SI stop） | **0/298 = 0.00%** CI[0.0,1.3]；2% 丢包下同 0/298；5% 丢包 **2/298 = 0.67%** CI[0.2,2.4]（破 <0.5% 线，失效点） |
| 端到端 duck p90（LiveKit 实环，clean） | **0.588s**（≤0.7s 线，CI 上限入线） |
| 实环 tick p90 | **88.0ms**（5min 长通话零漂移） |
| 单帧推理 | CPU 115.4ms / GPU 73.0ms |
| 主指标重叠秒/分钟（英文） | 0.384/0.371 vs silero 2.020/2.105、TEN 1.829/2.030 |
| 中文 int 检出 | 91.6%/89.0%（英文 98.0/96.0%，见限制①） |

## 限制与偏差

1. **中文短打断缺口**：int 检出掉 6–7 个点、重叠秒 = 英文 2.8×；漏判
   二分 55% 训练分布 + 25% 响应斜率 + 20% 评测口径（BEK-REPORT §1b）。
   头部训练数据英文为主。
2. **P-1 GSM 编解码破时延线**：duck p90 0.851s（P-0 0.467s）；真实 AMR
   未测。
3. **旁人声学同构**：babble FP 44.98%；talking_to_other stop 触发 100%
   （设计使然，靠软字段 + 文本层）。
4. **附和误打断（duck 口径）**：62.4/63.0%——stop 与说话人门解耦的直接
   代价，文本层仲裁可救产品信任。
5. **丢包信道 duck 级自触发**：2%/5% 丢包 68.5%/85.9%（可恢复音量抖动）；
   stop 层被确认层衰减 128×，2% 档零反弹、5% 档 2/298 破 <0.5% 线（失效点，
   回声 Pearson 被丢包撕裂）。
6. 仿真边界：运营商 AEC 残余、真实 PSTN 时延抖动、真实 AMR 未覆盖。

## 训练数据

Easy-Turn trainset（双声道自动标签）+ smart-turn v3.1/v3.2 + perit-duplex
等（详见 `train.py` / data.py）；中文自然数据（MagicData）**仅内部基线、
不进权重训练集、不随交付物分发**（学术研究许可）。

## 复现

`eval/run_final.sh`（**需先自行下载编码器**到 `models/SenseVoiceSmall`，
见上）；每格数字可追 `eval/results/` json（BEK-REPORT §7 逐行命令表）。
