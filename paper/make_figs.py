#!/usr/bin/env python3
"""Bek preprint 配图生成（图优先：先有图再写正文）。

所有数字取自 BEK-REPORT.md 的已验收表格（M5-1 §1b、§1d、M6 两关表），
不在此脚本内做任何计算或拟合——只做呈现。

  python3 -I make_figs.py          # → figures/*.pdf + *.png
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# 配色：Bek 绿 / 对照红蓝 / v5 紫（与 showcase 一致）
C_BEK, C_V5, C_TEN, C_SIL, C_GREY = "#2f9e6e", "#7c5cd6", "#d1544a", "#3f7cc0", "#8a93a6"

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# ─────────────────────────────────────────────────────────────
# Fig 1：主指标四方对比（BEK-REPORT §1b，n=328，arm_stats X=0.7）
# ─────────────────────────────────────────────────────────────
def fig_mainmetric():
    sysname = ["TEN VAD", "silero VAD", "Bek v5\n(adaptive)", "Bek v2-A\n(thr 0.35)"]
    clean = [1.829, 2.020, 1.293, 1.066]
    phone = [2.030, 2.105, 1.294, 1.059]
    cols = [C_TEN, C_SIL, C_V5, C_BEK]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(sysname))
    h = 0.36
    ax.barh(y + h / 2, clean, h, color=cols, label="clean")
    ax.barh(y - h / 2, phone, h, color=cols, alpha=0.45, label="phone 8k")
    for i, (c, p) in enumerate(zip(clean, phone)):
        ax.text(c + 0.04, i + h / 2, f"{c:.3f}", va="center", fontsize=7.5)
        ax.text(p + 0.04, i - h / 2, f"{p:.3f}", va="center", fontsize=7.5, color="#555")
    ax.set_yticks(y)
    ax.set_yticklabels(sysname)
    ax.set_xlabel("overlap seconds per minute  (lower is better)")
    ax.set_xlim(0, 2.45)
    ax.set_title("(a) Primary metric: overlap s/min", loc="left")
    # 中性灰图例，避免红色色块被读成「TEN 的图例」
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#6b7280", label="clean"),
                       Patch(facecolor="#6b7280", alpha=0.45, label="phone 8k")],
              loc="lower right", frameon=False)
    ax.invert_yaxis()

    # (b) 检出 vs 误打断散点：说明 VAD 的高检出与高误打断同源
    det = [99.4, 98.7, 85.8, 91.6]
    bc = [97.7, 69.9, 27.2, 34.7]
    labs = ["TEN", "silero", "Bek v5", "Bek v2-A"]
    for x_, y_, c_, l_ in zip(bc, det, cols, labs):
        ax2.scatter(x_, y_, s=70, color=c_, zorder=3, edgecolor="white", linewidth=1.1)
        dx = -4 if l_ == "TEN" else 3.5
        ha = "right" if l_ == "TEN" else "left"
        ax2.annotate(l_, (x_, y_), xytext=(dx, -3), textcoords="offset points",
                     fontsize=8, ha=ha)
    ax2.set_xlabel("backchannel false-interrupt %\n(lower is better)")
    ax2.set_ylabel("true-interrupt recall %")
    ax2.set_xlim(15, 112)
    ax2.set_ylim(80, 104)
    ax2.set_title("(b) Recall is not free", loc="left")
    # 趋势线画在散点下方，文字移出线外，避免压字
    ax2.annotate("", xy=(26, 84.0), xytext=(99, 96.8),
                 arrowprops=dict(arrowstyle="<-", color=C_GREY, lw=0.9, ls="--"))
    ax2.text(104, 89.6, "one trade-off axis:\nVAD recall is bought\nwith false stops",
             fontsize=6.6, color=C_GREY, ha="right", va="top", linespacing=1.4)
    save(fig, "fig1_main_metric")


# ─────────────────────────────────────────────────────────────
# Fig 2：两关表 —— 没有固定阈值能同时过关（M6 核心论证）
# ─────────────────────────────────────────────────────────────
def fig_twogate():
    thr = [0.35, 0.50, 0.60, 0.70, 0.80, 0.90]
    xs_fp = [11, 8, 6, 6, 2, 0]           # 相声 30s 误停次数
    md_int = [91.6, 80.6, 76.8, 70.3, 58.7, 47.1]   # MagicData int 检出 %
    v5_fp, v5_int = 1, 85.8

    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    ax.plot(xs_fp, md_int, "-o", color=C_BEK, ms=5, lw=1.4,
            label="fixed threshold (0.35 → 0.90)", zorder=3)
    for t, x_, y_ in zip(thr, xs_fp, md_int):
        ax.annotate(f"{t:.2f}", (x_, y_), xytext=(4, 4),
                    textcoords="offset points", fontsize=7, color="#3c6b57")
    ax.scatter([v5_fp], [v5_int], s=130, marker="*", color=C_V5, zorder=5,
               edgecolor="white", linewidth=1.0, label="v5 adaptive (no training)")
    ax.annotate("v5", (v5_fp, v5_int), xytext=(7, -2),
                textcoords="offset points", fontsize=8.5, color=C_V5, weight="bold")

    # 两关判据：相声误停 ≤2 且 MD int ≥80%
    ax.axvspan(-0.6, 2, color=C_V5, alpha=0.055, zorder=0)
    ax.axhspan(80, 100, color=C_V5, alpha=0.055, zorder=0)
    ax.axvline(2, color=C_GREY, ls=":", lw=0.9)
    ax.axhline(80, color=C_GREY, ls=":", lw=0.9)
    ax.text(0.55, 96.6, "both gates pass", fontsize=7.8, color=C_V5, weight="bold")
    ax.text(2.4, 81.0, "gate 2: MD recall ≥ 80%", fontsize=7, color=C_GREY)
    ax.text(2.15, 50, "gate 1:\nxiangsheng FP ≤ 2", fontsize=7, color=C_GREY)

    ax.set_xlabel("false stops on xiangsheng 30 s  (lower better)")
    ax.set_ylabel("MagicData true-interrupt recall %")
    ax.set_xlim(-0.6, 12)
    ax.set_ylim(40, 100)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_title("No single fixed threshold clears both scenes", loc="left")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "fig2_two_gate")


# ─────────────────────────────────────────────────────────────
# Fig 3：duck/stop 两级分离在丢包下的吸收率（§1d echo 反弹表）
# ─────────────────────────────────────────────────────────────
def fig_duckstop():
    tiers = ["P-0\n(clean ref)", "P-2\n2% loss", "P-2\n5% loss"]
    duck = [8.4, 68.5, 85.9]
    stop = [0.0, 0.0, 0.67]
    x = np.arange(3)

    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    ax.bar(x - 0.19, duck, 0.38, color=C_BEK, alpha=0.45,
           label="duck layer  (self-trigger %)")
    ax.bar(x + 0.19, stop, 0.38, color=C_BEK, label="stop layer  (actual barge-in %)")
    for i, (d, s) in enumerate(zip(duck, stop)):
        ax.text(i - 0.19, d + 2.0, f"{d:.1f}%", ha="center", fontsize=7.8)
        if s > 0:   # 失效点：标注拉到柱子右上，避开 KPI 虚线
            ax.annotate(f"{s:.2f}%  ← first failure", xy=(i + 0.19, s),
                        xytext=(i + 0.40, 13.5), fontsize=7.6, color=C_TEN,
                        weight="bold", ha="left",
                        arrowprops=dict(arrowstyle="->", color=C_TEN, lw=0.8))
        else:
            ax.text(i + 0.19, s + 2.2, f"{s:.2f}%", ha="center", fontsize=7.8,
                    color="#444")
    ax.axhline(0.5, color=C_TEN, ls="--", lw=0.9)
    ax.text(-0.46, 3.0, "KPI < 0.5%", fontsize=7, color=C_TEN, ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylabel("echo self-interruption rate (n=298)")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_title("Two-tier output absorbs channel degradation", loc="left")
    ax.legend(loc="upper left", frameon=False)
    ax.text(1.0, 52, "attenuation A = 85.9% / 0.67% = 128×\n(256 duck triggers → 2 penetrations, n=298)",
            fontsize=7.0, color="#444", ha="center", linespacing=1.4)
    save(fig, "fig3_duck_stop")


# ─────────────────────────────────────────────────────────────
# Fig 4：架构（因果流式，两路输入 → 两级输出）
# ─────────────────────────────────────────────────────────────
def fig_arch():
    fig, ax = plt.subplots(figsize=(8.0, 2.5))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)

    def box(x, y, w, h, title, sub, fc="#f4f6f9", ec="#c3cbd8", tc="#1a2230",
            lw=1.0, subsize=6.2):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                                   linewidth=lw, zorder=2,
                                   joinstyle="round"))
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                fontsize=8.0, weight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.25, sub, ha="center", va="center",
                fontsize=subsize, color="#5b6678", zorder=3, linespacing=1.3)

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="->", color="#8a93a6", lw=1.0))

    box(0.5, 20.0, 19, 10, "upstream 16 kHz", "caller / PSTN", fc="#eef3fa", ec="#9db6d4")
    box(0.5, 3.5, 19, 10, "agent TTS", "second input (reference)", fc="#f4f0fb", ec="#b6a6da")
    box(24, 11.8, 17, 10, "streaming AEC", "FFT, 0.25 s block")
    arrow(19.5, 24, 25.0)
    arrow(19.5, 24, 8.5)
    box(45, 11.8, 18, 10, "SenseVoice enc.", "FROZEN · not trained",
        fc="#eef5f1", ec="#9ec9b4")
    arrow(41, 45, 16.8)
    box(66, 11.8, 17, 10, "BekHead", "GRU + 2×Transformer\n4.8 MB · causal",
        fc="#e6f5ee", ec=C_BEK, lw=1.4)
    arrow(63, 66, 16.8)
    ax.text(75, 8.6, "P(interrupt) every 60 ms", ha="center", fontsize=6.6,
            color="#5b6678")

    box(87, 19.6, 12.5, 8.4, "DUCK", "vol ×0.3\ninstant", fc="#e6f5ee", ec=C_BEK, lw=1.3)
    box(87, 4.6, 12.5, 8.4, "STOP", "X=0.7 s\n+ echo check", fc="#f2ecfd", ec=C_V5, lw=1.3)
    arrow(83, 87, 23.8)
    ax.annotate("", xy=(93.5, 13.0), xytext=(93.5, 19.6),
                arrowprops=dict(arrowstyle="->", color="#8a93a6", lw=1.0))
    ax.text(94.6, 16.0, "confirm", fontsize=6.4, color="#5b6678")

    ax.text(75, 28.4, "thr ← v5 adaptive controller", fontsize=6.9,
            color=C_V5, ha="center", style="italic")
    ax.annotate("", xy=(75, 21.8), xytext=(75, 27.4),
                arrowprops=dict(arrowstyle="->", color=C_V5, lw=0.9, ls=":"))
    save(fig, "fig4_architecture")


if __name__ == "__main__":
    fig_mainmetric()
    fig_twogate()
    fig_duckstop()
    fig_arch()
    print("\nall figures →", OUT)
