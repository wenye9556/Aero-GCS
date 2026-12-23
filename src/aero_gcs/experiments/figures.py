# -*- coding: utf-8 -*-
"""
论文图件统一出图（F1–F5；F6 由 scripts/p6_make_figure.py 生成）
========================================================================================
数据来源: results/logs/ 的实验产出 JSON（无硬编码数据字面量）
输出:     paper/figures/ 下 F1–F5 的 SVG(矢量) + PNG
  F5_gap_bands            图 2  三城九算例认证间隙带状图 (ablation4_post.json)
  F4_certificate_quality  图 3  证书质量双联板 (ablation4_post.json)
  F1_2d_fatal_failure     图 4  二维模型致命失败 (p3_2d3d_*.json 按单元聚合)
  F2_physics_panels       图 5  物理特性六联板 (model_experiments_v2.json + 在线 oracle)
  F3_energy_structure     图 6  能量四通道结构: 悬停+三几何飞行 (p4_energy_decomposition.json 新 schema)
运行: python -m aero_gcs.experiments.figures
"""

import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt



# ===== 论文图集 (A1-A7 / P1 / P2, 2026-10-02 定稿并入) =====
import matplotlib

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "results" / "logs"
GIS = ROOT / "data" / "instances"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C_SG, C_SZ, C_SH = "#1E88E5", "#FB8C00", "#43A047"
CITY_C = {"sg": C_SG, "sz": C_SZ, "sh": C_SH}
CITY_N = {"sg": "Singapore", "sz": "Shenzhen", "sh": "Shanghai"}
CELLS = ["sg_60", "sz_60", "sh_60", "sg_90", "sz_90", "sh_90", "sg_120", "sz_120", "sh_120"]
plt.rcParams.update({"svg.fonttype": "none", "font.size": 12.5,
                     "axes.titlesize": 10, "axes.labelsize": 9})

# ===== F 系列 (2026-10-03 视觉重制定稿): Okabe-Ito 判决色设计系统 =====
# 设计语言 (以 fig4 锚点, 用户拍板): 判决色语义 (中性=灰/危险=朱红/受益=蓝绿)
# + 数值直标 + 结论徽章 + 零杂物
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermilion": "#D55E00",
      "grey": "#999999"}
C_DANGER = OI["vermilion"]      # 危险/天真/上界
C_SAFE = OI["green"]            # 受益/完整算法
C_NEUTRAL = "#8C8C8C"           # 中性/基准
C_UB, C_LB, C_BAND = C_DANGER, OI["blue"], OI["yellow"]
F_CITIES = {"sg": "Singapore", "sz": "Shenzhen", "sh": "Shanghai"}
F_CELLS = ["sg_60", "sz_60", "sh_60", "sg_90", "sz_90", "sh_90",
           "sg_120", "sz_120", "sh_120"]
F_RED, F_GREEN = "#C62828", "#2E7D32"   # 饱和判决色 (贴锚点图, 现代红绿对)
FS_LABEL, FS_TICK, FS_ANNO, FS_TITLE = 15, 12.5, 13, 14   # 温和档: 原画幅下缩印后 >=7pt 且不碰撞
ARROW = "\u2192"    # →
MINUS = "\u2212"    # −


def _fstyle():
    plt.rcParams.update({
        "svg.fonttype": "none", "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#4D4D4D", "axes.linewidth": 0.8,
        "grid.linestyle": ":", "grid.alpha": 0.45, "grid.linewidth": 0.7,
        "legend.frameon": False, "lines.linewidth": 1.8,
        "lines.markersize": 5, "figure.facecolor": "white"})


def _badge(ax, x, y, text, color, fs=FS_ANNO):
    ax.annotate(text, xy=(x, y), ha="center", va="center", fontsize=fs,
                fontweight="bold", color="white", zorder=6,
                bbox=dict(boxstyle="round,pad=0.32", facecolor=color,
                          edgecolor="none"))


def _despine(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def f5_gap_bands():
    """F5 主结果图: UB/LB 认证带状九宫格 (用户参考图语言)。"""
    _fstyle()
    j = json.loads((LOGS / "ablation4_post.json").read_text(encoding="utf-8"))
    d = {}
    for cell, row in j.items():
        for arm, a in row["arms"].items():
            d[(cell, arm)] = a
    fig, axes = plt.subplots(3, 3, figsize=(11.0, 7.2))
    for k, cell in enumerate(F_CELLS):
        ax = axes[k // 3][k % 3]
        ab, n = cell[:2], int(cell.split("_")[1])
        m1, m2, m4 = d[(cell, "M1")], d[(cell, "M2")], d[(cell, "M4")]
        x = [0, 1, 2]
        ub = [m1["ub_kJ"], m1["ub_kJ"], m4["ub_kJ"]]
        lb = [m1["lb_kJ"], m2["lb_kJ"], m2["lb_kJ"]]
        ax.fill_between(x, lb, ub, color=C_BAND, alpha=0.35, zorder=1,
                        label="Certified gap" if k == 0 else None)
        ax.plot(x, ub, "-o", color=C_UB, markersize=4.5, zorder=3,
                label="Upper bound (feasible)" if k == 0 else None)
        ax.plot(x, lb, "-s", color=C_LB, markersize=4.2, zorder=3,
                label="Certified lower bound" if k == 0 else None)
        for xi, v in zip(x, ub):
            ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 6),
                        textcoords="offset points", ha="center",
                        fontsize=FS_ANNO - 0.6, color=C_UB)
        for xi, v in zip(x, lb):
            ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, -12),
                        textcoords="offset points", ha="center",
                        fontsize=FS_ANNO - 0.6, color=C_LB)
        gy = ub[0] - (ub[0] - min(lb)) * 0.22
        _badge(ax, 1.0, gy, f"{m1['gap_pct']:.1f}% {ARROW} {m4['gap_pct']:.1f}%",
               "#7A6A00", fs=FS_ANNO - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(["base", "+RP", "full"], fontsize=FS_TICK)
        ax.set_xlim(-0.35, 2.35)
        span = max(ub) - min(lb)
        ax.set_ylim(min(lb) - span * 0.28, max(ub) + span * 0.28)
        ax.set_title(f"{ab.upper()}{n}", fontsize=FS_TITLE,
                     fontweight="bold")
        ax.grid(axis="y")
        _despine(ax)
        if k % 3 == 0:
            ax.set_ylabel("Energy (kJ)", fontsize=FS_LABEL - 1)
    plt.tight_layout()
    plt.savefig(OUT / "F5_gap_bands.svg", bbox_inches="tight")
    plt.savefig(OUT / "F5_gap_bands.png", dpi=200, bbox_inches="tight")
    plt.close()


def f4_certificate_quality():
    """F4 证书质量双联板: (a) 九格 M1 vs M4 认证间隙; (b) 上下界改进贡献。"""
    _fstyle()
    ab = json.loads((LOGS / "ablation4_post.json").read_text(encoding="utf-8"))
    cells = ["sg_60", "sz_60", "sh_60", "sg_90", "sz_90", "sh_90",
             "sg_120", "sz_120", "sh_120"]
    labels = ["SG60", "SZ60", "SH60", "SG90", "SZ90", "SH90", "SG120", "SZ120", "SH120"]
    g1 = [ab[c]["arms"]["M1"]["gap_pct"] for c in cells]
    g4 = [ab[c]["arms"]["M4"]["gap_pct"] for c in cells]
    dlb = [ab[c]["arms"]["M4"]["lb_kJ"] - ab[c]["arms"]["M1"]["lb_kJ"] for c in cells]
    dub = [ab[c]["arms"]["M1"]["ub_kJ"] - ab[c]["arms"]["M4"]["ub_kJ"] for c in cells]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    ax = axes[0]
    xx = list(range(len(cells)))
    ax.plot(xx, g1, "-o", color=C_UB, linewidth=1.6, markersize=5, label="Base (M1)")
    ax.plot(xx, g4, "-s", color=C_SAFE, linewidth=1.6, markersize=5, label="Full (M4)")
    for i in xx:
        ax.annotate(f"−{g1[i]-g4[i]:.1f}", (i, min(g1[i], g4[i])),
                    xytext=(0, -12), textcoords="offset points", ha="center",
                    fontsize=7.5, color="#424242")
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("certified gap (%)", fontsize=9)
    ax.set_title("(a) Certified gap before/after post-processing",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.4)
    _despine(ax)
    ax = axes[1]
    w = 0.38
    ax.bar([i - w / 2 for i in xx], dlb, width=w, color=C_LB,
           label=f"LB gain (sum {sum(dlb):.1f} kJ)")
    ax.bar([i + w / 2 for i in xx], dub, width=w, color=OI["orange"],
           label=f"UB gain (sum {sum(dub):.1f} kJ)")
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("energy improvement (kJ)", fontsize=9)
    ax.set_title("(b) Certified bound tightening by component",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.4)
    _despine(ax)
    plt.tight_layout()
    plt.savefig(OUT / "F4_certificate_quality.svg", bbox_inches="tight")
    plt.savefig(OUT / "F4_certificate_quality.png", dpi=200, bbox_inches="tight")
    plt.close()


def f1_2d_failure():
    """F1 二维致命失败: 饱和判决色 + 共享 y 轴 + 紧凑单行徽章。"""
    _fstyle()
    # 按单元聚合 p3_2d3d_{city}_{n}.json (并行安全写盘; 旧单文件 p3_2d3d.json 已废弃)
    p3 = {"legs": {}, "S3_univ_UB": {}}
    for _p in sorted(LOGS.glob("p3_2d3d_*.json")):
        _d = json.loads(_p.read_text(encoding="utf-8"))
        p3["legs"].update(_d.get("legs", {}))
        p3["S3_univ_UB"].update(_d.get("S3_univ_UB", {}))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.1), sharey=True)
    cell3 = [("sg", "sg_90"), ("sz", "sz_90"), ("sh", "sh_90")]
    ymax = max(p3["legs"][c]["S2"] for _, c in cell3) * 1.14
    for ax, (ab, cell) in zip(axes, cell3):
        s1 = p3["legs"][cell]["S1"]
        s2 = p3["legs"][cell]["S2"]
        s3 = p3["S3_univ_UB"][cell]
        bars = ax.bar([r"$\Lambda_1$", r"$\Lambda_2$", r"$\Lambda_3$"], [s1, s2, s3],
                      width=0.62, color=[C_NEUTRAL, F_RED, F_GREEN],
                      edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, [s1, s2, s3]):
            ax.annotate(f"{v:.0f} kJ", (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=FS_ANNO, color="#212121")
        _badge(ax, 1, s2 * 0.72, f"×{s2/s1:.1f}", F_RED,
               fs=FS_ANNO - 0.8)
        _badge(ax, 2, s3 * 0.30, f"{100*(s2-s3)/s2:.0f}% saved", F_GREEN,
               fs=FS_ANNO - 0.8)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Total Mission Energy (kJ)" if ab == "sg" else None,
                      fontsize=FS_LABEL)
        ax.set_title(f"({chr(97+['sg','sz','sh'].index(ab))}) {F_CITIES[ab]} ($N$=90)",
                     fontsize=FS_TITLE, fontweight="bold")
        ax.grid(axis="y")
        _despine(ax)
    plt.tight_layout()
    plt.savefig(OUT / "F1_2d_fatal_failure.svg", bbox_inches="tight")
    plt.savefig(OUT / "F1_2d_fatal_failure.png", dpi=200, bbox_inches="tight")
    plt.close()


def f2_physics_panels():
    """F2 物理六联板: (a-c) 载荷敏感性 (d-f) 高度敏感性 (方案 A: 绝对能耗 arc energy, 扇形清晰发散)。"""
    _fstyle()
    _p2src = LOGS / "model_experiments_v2.json"
    me = json.loads(_p2src.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(13.2, 3.8))
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.12, 1, 1, 1],
                          wspace=0.46)
    axes = [fig.add_subplot(gs[0, i]) for i in range(7)]
    axes[3].set_visible(False)  # 间隔列, 不渲染空轴框

    loads = np.linspace(0, 1.019, 21)
    arc_styles = [(":", "^", "low"), ("-", "o", "mid"), ("--", "s", "high")]

    for i, ab in enumerate(("sg", "sz", "sh")):
        ax = axes[i]
        city = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
                "sh": "shanghai_lujiazui"}[ab]
        from ..online import OnlineArcOracle, buildings_from_data
        data = json.loads((GIS / f"{city}_60nodes.json").read_text(encoding="utf-8"))
        cust = data["customers"]
        orc = OnlineArcOracle(cust, buildings_from_data(data), use_optimal_speed=True)
        zs = np.array([c["pos"][2] for c in cust[1:]])
        order = np.argsort(zs)
        picks = [int(order[int(q * (len(zs) - 1))]) + 1 for q in (0.2, 0.5, 0.8)]
        for (j, (ls, mk, lab)) in zip(picks, arc_styles):
            vals = [orc.arc_energy(0, j, int(round(float(q) * 1000))) / 1e3
                    for q in loads]
            ax.plot(loads, vals, ls, marker=mk, markevery=4,
                    color=CITY_C[ab], linewidth=1.6, markersize=4.5)
        ax.set_title(f"({chr(97+i)}) {F_CITIES[ab]}",
                     fontsize=FS_TITLE - 1, fontweight="bold", pad=8)
        ax.set_xlabel("payload (kg)", fontsize=FS_LABEL - 1.5)
        ax.set_xticks([0, 0.5, 1.0])
        ax.grid(alpha=0.3)
        _despine(ax)
        if i == 0:
            ax.set_ylabel("arc energy (kJ)", fontsize=FS_LABEL - 1)

    p2 = me["P2"]
    order = ["sg", "sz", "sh"]
    full = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
            "sh": "shanghai_lujiazui"}
    weight_styles = [
        ("W=20N", "#78909C", "--", "s", "W=20N (empty)"),
        ("W=25N", "#455A64", "-.", "^", "W=25N (half)"),
        ("W=30N", None, "-", "o", "W=30N (MTOW)")
    ]

    for i, ab in enumerate(order):
        ax = axes[4 + i]
        cur = p2[full[ab]]
        for w_key, col, ls, mk, lab in weight_styles:
            c = CITY_C[ab] if col is None else col
            # [修正] 纵轴 = 300 条弧上的绝对平均能耗 (h=0 为平飞基准); 旧版为 mean(base)*mean(ratio)
            ev = cur[w_key]["forced_energy_kJ_mean"]
            h_vals = [0] + [int(hh) for hh in ev]
            e_vals = [cur[w_key]["base_energy_kJ_mean"]] + [float(v) for v in ev.values()]
            ax.plot(h_vals, e_vals, ls, marker=mk, markevery=2,
                    color=c, markersize=4.8, linewidth=1.6)
        ax.set_ylim(0, None)
        ax.set_xlim(0, 128)
        ax.set_xticks([30, 60, 90, 120])
        ax.set_title(f"({chr(100+i)}) {F_CITIES[ab]}", fontsize=FS_TITLE - 1,
                     fontweight="bold", pad=8)
        ax.set_xlabel("forced altitude (m)", fontsize=FS_LABEL - 1.5)
        ax.grid(alpha=0.3)
        _despine(ax)
        if i == 0:
            ax.set_ylabel("arc energy (kJ)", fontsize=FS_LABEL - 1)

    from matplotlib.lines import Line2D
    # (a-c) 顶部水平图例
    custom_left = [
        Line2D([0], [0], color="#424242", linestyle=":", marker="^", markersize=4.5, label="low-altitude node (20th pct.)"),
        Line2D([0], [0], color="#424242", linestyle="-", marker="o", markersize=4.5, label="mid-altitude node (50th pct.)"),
        Line2D([0], [0], color="#424242", linestyle="--", marker="s", markersize=4.5, label="high-altitude node (80th pct.)")
    ]
    fig.legend(handles=custom_left, loc="upper center", bbox_to_anchor=(0.24, 1.04),
               ncol=3, fontsize=9.2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    # (d-f) 顶部水平图例
    custom_right = [
        Line2D([0], [0], color="#78909C", linestyle="--", marker="s", markersize=4.8, label="W=20N (empty)"),
        Line2D([0], [0], color="#455A64", linestyle="-.", marker="^", markersize=4.8, label="W=25N (half)"),
        Line2D([0], [0], color="#1E88E5", linestyle="-", marker="o", markersize=4.8, label="W=30N (MTOW)")
    ]
    fig.legend(handles=custom_right, loc="upper center", bbox_to_anchor=(0.78, 1.04),
               ncol=3, fontsize=9.2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(OUT / "F2_physics_panels.svg", bbox_inches="tight")
    plt.savefig(OUT / "F2_physics_panels.png", dpi=200, bbox_inches="tight")
    plt.close()


def f3_energy_structure():
    """F3 能量结构: 悬停 + 直飞/越顶/绕行三几何飞行通道, 100% 堆叠。

    2026-11-12: 每城 4 行 = Λ3 三规模 (60/90/120) + N=60 的 Λ2 行
    (独立重解二维调度经同一净空 oracle 重放, 数据 p5_lambda2_channels.json),
    直观呈现构成效应: Λ2 悬停绝对值几乎不变而份额被膨胀的飞行能耗压缩,
    越顶占纯飞行能耗 88.6%--97.4%。
    标签防撞沿用 (2026-11-05): 占比>=10% 条内直标; 1.5%--10% 引线标注行间隙;
    kJ 总量固定于 x=101.5 右缘列。
    """
    _fstyle()
    p4 = json.loads((LOGS / "p4_energy_decomposition.json").read_text(encoding="utf-8"))
    p5 = json.loads((LOGS / "p5_lambda2_channels.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.0), sharey=True)
    chan = [("hover_kJ", "Hover service", "#9E9E9E"),
            ("flight_direct_kJ", "Direct cruise", OI["sky"]),
            ("flight_overtop_kJ", "Overtop climb", OI["orange"]),
            ("flight_bypass_kJ", "Bypass detour", C_DANGER)]
    for ax, ab in zip(axes, ("sg", "sz", "sh")):
        d2 = p5[f"{ab}_60"]
        rows = [(r"$N$=60 ($\Lambda_2$)",
                 {"hover_kJ": d2["hover_kJ"], "flight_direct_kJ": d2["flight_direct_kJ"],
                  "flight_overtop_kJ": d2["flight_overtop_kJ"],
                  "flight_bypass_kJ": d2["flight_bypass_kJ"]},
                 d2["S2_replay_kJ"])]
        for n in ("60", "90", "120"):
            lab = rf"$N$={n} ($\Lambda_3$)" if n == "60" else rf"$N$={n}"
            rows.append((lab, p4[f"{ab}_{n}"], p4[f"{ab}_{n}"]["sum_kJ"]))
        left = np.zeros(len(rows))
        tot = [r[2] for r in rows]
        for key, lab, c in chan:
            vals = np.array([100.0 * r[1][key] / r[2] for r in rows])
            ax.barh(range(len(rows)), vals, left=left, color=c, edgecolor="white",
                    linewidth=0.8, label=lab, height=0.62)
            for yi, (v, l0) in enumerate(zip(vals, left)):
                if v >= 10:
                    ax.text(l0 + v / 2, yi, f"{v:.0f}%", ha="center",
                            va="center", fontsize=FS_ANNO,
                            color="white" if key == "flight_bypass_kJ"
                            else "#212121",
                            fontweight="bold")
                elif v >= 1.5:
                    # 小占比: 引线从段底中心引至行间隙, 文字居中于间隙
                    xc = l0 + v / 2
                    ax.plot([xc, xc], [yi + 0.315, yi + 0.465], color=c,
                            lw=0.9, zorder=4, solid_capstyle="butt")
                    ax.text(xc, yi + 0.50, f"{v:.0f}%", ha="center",
                            va="center", fontsize=FS_TICK - 1.2,
                            color="#212121", fontweight="bold", zorder=5)
            left += vals
        for yi, t in enumerate(tot):
            ax.text(101.5, yi, f"{t:.0f} kJ", ha="left", va="center",
                    fontsize=FS_ANNO - 1.0, color="#212121")
        ax.set_xlim(0, 136)
        ax.set_ylim(-0.55, 3.75)               # 4 行 + 底行小占比标注完整入界
        ax.invert_yaxis()
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"])
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], fontsize=FS_TICK)
        ax.set_title(F_CITIES[ab], fontsize=FS_TITLE, fontweight="bold",
                     pad=8)
        ax.grid(axis="x")
        _despine(ax)
    axes[0].set_ylabel("Fleet scale", fontsize=FS_LABEL)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.02), fontsize=FS_TICK)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(OUT / "F3_energy_structure.svg", bbox_inches="tight")
    plt.savefig(OUT / "F3_energy_structure.png", dpi=200, bbox_inches="tight")
    plt.close()




def main_paper():
    f5_gap_bands(); print("F5 ok")
    f4_certificate_quality(); print("F4 ok")
    f1_2d_failure(); print("F1 ok")
    f2_physics_panels(); print("F2 ok")
    f3_energy_structure(); print("F3 ok")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main_paper()
