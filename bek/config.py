"""Bek 定稿配置（2026-12-05 冻结，收敛项 1）。

单一事实源，接线方式（2026-12-06 验收退回修复后）：
- `agent/lk_agent.py` 默认值直接 import 本文件（BC.*）——裸跑 lk_agent = 定稿；
- `bek/pipeline.py` `BekStream.__init__` 默认值与本文件一致，且提供
  `BekStream.from_config()` 从本文件构造；
- `eval/run_final.sh` BEK_ARGS 与本文件一致（评测脚本显式传参，历史口径不受
  BekStream 默认值变更影响）。
改参数先改这里并注明来源实验。

定稿 = E4 + 两级门 + duck-then-stop + stop 撤回，无 ECAPA 第二门
（H1-5 验收不过：dev/test 无泄漏口径下 test MUSAN 4.3% / clean det −3.0 点 /
stop p90 +38ms 三项超容差，eval/m3v37_devtest.py）。
"""

# —— 头部触发（duck 快路径） ——
THR = 0.35            # P(interrupt) 门限（FD-Bench clean 阈值扫描，m3v1 时代）
GC_DUCK = 0.10        # duck 声纹低门限（m3v25 两级门；0.10 vs 0.15 由 m3v36
                      # 重叠秒/分钟定档：clean 1.649 vs 1.883、phone 1.919 vs
                      # 2.215 s/min，0.10 双条件更低）

# —— stop 慢路径（_resolve 延迟确认） ——
# v2-2（H2-1，2026-12-06）stop 与说话人门解耦：STOP_MODE="acoustic" 为定稿——
# stop = 纯声学确认（确认窗 [t+0.1, t+SYM_WIN] 内头 P(interrupt) k-of-n 过 THR，
# 即 AEC 后仍在说话、持续够长），不查 sym/cross/ECAPA 门；旁人要不要回应是
# 下游 Jev/LLM 的事。声纹改软字段（duck 事件带 speaker_sim / is_enrolled_speaker）。
# "gate" = v1 定稿（sym ∧ cross ∧ ECAPA 卡 stop），评测历史口径仍可显式指定。
STOP_MODE = "acoustic"
ACOUSTIC_K = 1          # 声学确认 k-of-n（1 = 窗内有帧过 THR 即确认；echo/bc 覆测 m4v2）
IS_ENROLLED_THR = 0.20  # is_enrolled_speaker 软布尔阈值（= GC_STOP；AUC/EER 见 m4v2）
GC_STOP = 0.20        # 确认时刻补查 cross 门限（m3v25）
GS = 0.20             # sym 门限（m3v28-E4；0.25→0.20 的代价 = MUSAN 盲区 +3 点，
                      # 见已知边界）
SYM_SPAN = 2.0        # sym 特征 centering span（解算滞后 = span/2+0.2 = 1.2s）
SYM_WIN = 0.5         # 确认窗宽度（m3v28-E4）
RESOLVE_POST = True   # 确认窗取 duck 后 [t+0.1, t+0.5]（m3v28-E4）
TRAIL_S = 0.5         # 声纹拖尾窗（m3v28：消语音尾巴惯性，chorus babble 50%→0%）
SYM_K = 1             # 确认需窗内 ≥k 帧 sym 过门（m3v31：k>1 无增益）

# —— 回声相关性检查（v2-验收 P0-1 修法 a，2026-12-06 定稿）——
# stop 声学确认过后，查确认窗原始上行（AEC 前）与 agent 参考在延迟
# [0, ECHO_MAX_LAG] 上的最大 Pearson 相关 ≥ ECHO_CORR_THR，或确认窗上行
# RMS < 1e-4（−80dBFS，无真人可能）→ 判为回声/自噪声，不 stop（duck 照发
# 可恢复）。回声源检测归 Bek（非说话人门，不改 H2 边界）。
# 定标（m4v2 echo 全量 n=298 标定跑，thr=2.0 只落盘）：SI 组 6/6 相关=1.000、
# 事件窗 int/bc p50 0.113 / p90 0.263——0.7 在分离带中点偏保守侧（0.5–0.95
# 全档 SI 均 0 残留、int stop 检出零损失，阈值不敏感）；第 7 例 SI 为近静音
# 幻觉（上行 RMS 2.7e-6），由 quiet 规则杀。None = 完全关闭（旧行为）。
ECHO_CORR_THR = 0.7   # 定稿 2026-12-06；BEK-REPORT §0/§2 行 3
ECHO_MAX_LAG = 0.35   # 回声路径延迟上界（KPI 协议 50–300ms，留余量）

# —— 部署行为 ——
DUCK_GAIN = 0.3       # duck 压音量 ×0.3（−10.5dB，lk_agent 实测）
DUCK_HANG = 0.5       # 头停火后恢复音量的挂起秒
ONSET_GUARD = 0.5     # agent 起播保护窗（echo 线：AEC 锁定需要 ~0.5s）
STOP_LAG = 1.2        # duck → stop 解算滞后（SYM_SPAN/2 + 0.2）
ENROLL_S = 3.0        # 注册 = 通话前 N 秒用户音频（同通道！m3v34 教训）

# —— stop 撤回（H1-7 产品级；R3：默认关） ——
STOP_RETRACT = False   # R3（2026-12-05 16:45）：全量前中期 int 误撤 21–22% > 10% 线，
                      # 撤回不作冻结默认值——lk_agent --stop-retract 开关开启，
                      # A/B 两档数字并排报 BEK-REPORT，最终取舍 Henry 定
RB_MAX_DUR = 1.0      # 撤回条件：触发段 ev.end < s 且段长 < 1.0s
