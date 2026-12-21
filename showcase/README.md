# showcase — 逐帧决策可视化

本地打开 `xiangsheng.html` 即可（推荐 `python3 -m http.server 8099`）。

## 音频不在仓库里

`showcase/data/` **不随仓库分发**，原因是许可：

- **相声《学电台》选段**（`xs30.wav`）：版权素材，仅内部演示。本仓只
  发布标注点（`hf-dataset/data/xiangsheng_points.json`）。
- **MagicData 切片**（`arena2_*.wav`、`case_*.wav`）：MagicData-zh-multistream
  限学术研究许可、不得随交付物分发。本仓只发布事件协议与标注判据
  （见 `hf-dataset/`）。

**所有时序数据（ducks / stops / 逐帧 P(interrupt) / 对比表）都在
`*_data.js` 里**，页面的图表、泳道、两关表不依赖音频即可渲染——
只有播放按钮不工作。要听声音，把音频按原文件名放回 `showcase/data/` 即可。
