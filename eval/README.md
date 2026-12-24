# eval — 评测脚本（节选）

完整评测链在开发机 `voiceagent/eval/`（依赖该机的数据路径与冻结结果，
无法独立运行）。这里只放**结论可追溯所必需**的脚本。

| 文件 | 用途 |
|---|---|
| `m11_realref.py` | 第二路 TTS vs 真人对端轨三臂对照（DEVLOG M11） |
| `m11_score.py` | 上者的打分，口径逐字同 `m5_magicdata_score` |

跑法（开发机上）：

```bash
cd eval
python -I m11_realref.py --gpu 0 --arm real0 --limit 120 --condition clean
python -I m11_score.py
```

`--arm` 三档：`tts`（冻结协议，第二路为合成 TTS）/ `real`（真人对端轨，
AEC 与回声检查照开）/ `real0`（真人对端轨，两者关闭 = 无自播音频场景的
目标配置）。

数据为 MagicData（学术研究许可，不随本仓分发），脚本公开以便口径可核。
