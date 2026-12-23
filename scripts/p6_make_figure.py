# -*- coding: utf-8 -*-
"""p6_make_figure.py — 论文级静态图 F6: 同客户集 2D序 vs 3D序 轨迹对比 (sg_60)。

布局 (双栏全宽 ~190 mm x ~140 mm, 2x2, 四个面板绘制框严格等大):
  (a)(b) 俯视正射投影: 建筑顶面 + 通道色航线 + 方向箭标 + 高度渐变节点 + 访问顺序数字
         + 100 m 比例尺 + 东/北坐标轴标签
  (c)(d) 高度–累计里程剖面: 逐段 fill_between + 右轴载重绿虚线; 两面板共享 x 轴
配色与 F1–F5 (可视化.py) 同源: Okabe-Ito 通道色 + 墨色 #212121 + 网格 #CCCCCC。
几何: 优先读取 p6_matched_{cell}.json 中在线规划器返回的显式 3D 折线；
缺失时回退到 tangent-oracle 分支几何重建。
用法: 在仓库根目录运行  python scripts/p6_make_figure.py
输出: paper/figures/F6_trajectory_sg60.{svg,png}
"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from aero_gcs import physics as M  # noqa: E402

CELL = "sg_60"
CITY_FILE = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
             "sh": "shanghai_lujiazui"}

# ---- 硬性配色 (论文图2采样 + Okabe-Ito, 与 p6_make_html.py v3 一致) ----
CH_COLOR = {"direct": "#0072B2", "overtop": "#E69F00", "bypass": "#D55E00",
            "hover": "#999999", "load": "#009E73"}
BLD_FACE, BLD_EDGE = "#CBD5E1", "#64748B"
INK, INK2, GRID = "#212121", "#424242", "#CCCCCC"
NODE_LO, NODE_HI = "#B0BEC5", "#0D47A1"          # 节点边框高度渐变
CMAP_ALT = LinearSegmentedColormap.from_list("alt", [NODE_LO, NODE_HI])
MINUS = "\u2212"
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]

plt.rcParams.update({
    "svg.fonttype": "none", "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#4D4D4D", "axes.linewidth": 0.8,
    "grid.linestyle": ":", "grid.alpha": 0.45, "grid.linewidth": 0.7,
    "grid.color": GRID, "legend.frameon": False,
    "figure.facecolor": "white"})


# ---------------------------------------------------------------- 几何
def interp_z(pts, z0, z1):
    """沿 2D 折线按累计水平里程线性插值高度 (与 p6_make_html.py 同式)。"""
    out, dist = [], 0.0
    total = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
                for k in range(len(pts) - 1)) or 1.0
    for k, (x, y, _) in enumerate(pts):
        if k:
            dist += math.hypot(pts[k][0] - pts[k - 1][0],
                               pts[k][1] - pts[k - 1][1])
        out.append((x, y, z0 + (z1 - z0) * dist / total))
    return out


def leg_geometry(oracle, p1, p2, branch):
    """单段 3D 折线: 越顶=35%爬升/65%下降四点; 绕行=oracle 测地线; 直飞=直线。"""
    if branch == "bypass":
        d, path = oracle.compute_bypass_tangent(p1, p2, return_path=True)
        if path and math.isfinite(d):
            return interp_z([(x, y, None) for (x, y) in path], p1[2], p2[2])
    if branch == "overtop":
        _, H_bar = oracle.compute_overtop_tangent(p1, p2)
        z_peak = max(H_bar, p1[2], p2[2])
        xa = p1[0] + (p2[0] - p1[0]) * .35
        ya = p1[1] + (p2[1] - p1[1]) * .35
        xb = p1[0] + (p2[0] - p1[0]) * .65
        yb = p1[1] + (p2[1] - p1[1]) * .65
        return [(p1[0], p1[1], p1[2]), (xa, ya, z_peak),
                (xb, yb, z_peak), (p2[0], p2[1], p2[2])]
    return [(p1[0], p1[1], p1[2]), (p2[0], p2[1], p2[2])]


def build_route(oracle, route, pos):
    """逐段折线 + 累计里程剖面 (水平里程 s 与 p6_make_html.py 一致)。"""
    segs, s = [], 0.0
    for lg in route["legs"]:
        if lg.get("polyline_3d"):
            pts = [tuple(float(v) for v in p) for p in lg["polyline_3d"]]
        else:
            pts = leg_geometry(oracle, pos[lg["u"]], pos[lg["v"]], lg["branch"])
        sarr = [s]
        for k in range(1, len(pts)):
            s += math.hypot(pts[k][0] - pts[k - 1][0],
                            pts[k][1] - pts[k - 1][1])
            sarr.append(s)
        segs.append({"branch": lg["branch"], "pts": pts, "s": sarr,
                     "load_g": lg["load_g"]})
    return {"segs": segs, "total_s": s, "sequence": route["sequence"]}


def expand_window(x0, x1, y0, y1, box_aspect):
    """对称外扩数据窗口, 使 (x 跨度/y 跨度) == box_aspect → 面板绘制框占满格。"""
    xs, ys = x1 - x0, y1 - y0
    if xs / ys < box_aspect:                    # 窗口偏方 → 左右加宽
        half = box_aspect * ys / 2.0
        xc = 0.5 * (x0 + x1)
        return xc - half, xc + half, y0, y1
    half = xs / box_aspect / 2.0                # 窗口偏宽 → 上下加高
    yc = 0.5 * (y0 + y1)
    return x0, x1, yc - half, yc + half


def seg_mid_dir(pts):
    """折线按水平里程的中点坐标与行进方向单位向量。"""
    dists = [0.0]
    for k in range(1, len(pts)):
        dists.append(dists[-1] + math.hypot(pts[k][0] - pts[k - 1][0],
                                            pts[k][1] - pts[k - 1][1]))
    total = dists[-1] or 1.0
    sm = 0.5 * total
    for k in range(1, len(pts)):
        if dists[k] >= sm:
            t = (sm - dists[k - 1]) / max(dists[k] - dists[k - 1], 1e-9)
            mx = pts[k - 1][0] + t * (pts[k][0] - pts[k - 1][0])
            my = pts[k - 1][1] + t * (pts[k][1] - pts[k - 1][1])
            dx, dy = pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]
            n = math.hypot(dx, dy) or 1.0
            return (mx, my), (dx / n, dy / n)
    return (pts[0][0], pts[0][1]), (1.0, 0.0)


# ---------------------------------------------------------------- 面板
def draw_plan(ax, R, pos, dem, order, keep_blds, wz1, title, kJ_text, win,
              panel_w_pt):
    """俯视正射投影: 建筑顶面 + 通道色航线(lw2+方向箭标) + 高度渐变节点 +
    顺序数字 + 100 m 比例尺 + 东/北轴标签。近重合节点对做制图学移位+引线。"""
    x0, x1, y0, y1 = win
    sc = panel_w_pt / (x1 - x0)              # pt / 米

    def r_pt(i):
        return math.sqrt(dem[i] * 430.0 / math.pi)

    # ---- 制图学移位: 圆-圆 (及圆-仓库) 重叠时沿连线方向分开, 引线指真实位置
    nodes = [i for i in R["sequence"] if i != 0]
    draw_xy = {i: (pos[i][0], pos[i][1]) for i in nodes}
    movers = {}
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            ia, ib = nodes[a], nodes[b]
            dx = (pos[ia][0] - pos[ib][0]) * sc
            dy = (pos[ia][1] - pos[ib][1]) * sc
            d = math.hypot(dx, dy)
            need = r_pt(ia) + r_pt(ib) + 1.6
            if d < need - 0.5 and d > 1e-6:
                shift = min((need - d) / 2.0, 5.5) / sc   # 单侧位移 (米)
                ux, uy = dx / d, dy / d
                movers[ia] = (ux * shift, uy * shift)
                movers[ib] = (-ux * shift, -uy * shift)
    for i, (mx, my) in movers.items():       # 累加不相容时以先到为准 (本图至多两对, 独立)
        draw_xy[i] = (pos[i][0] + mx, pos[i][1] + my)
    for i, (mx, my) in movers.items():       # 引线: 真实位置 → 移位圆心
        ax.plot([pos[i][0], draw_xy[i][0]], [pos[i][1], draw_xy[i][1]],
                color="#9E9E9E", lw=0.7, zorder=3.9, alpha=0.9,
                solid_capstyle="round")
    for b in keep_blds:                      # 建筑顶面 (俯视不画墙面)
        ax.add_patch(mpatches.Polygon(b["poly"], closed=True,
                                      facecolor=BLD_FACE, edgecolor=BLD_EDGE,
                                      linewidth=0.4, zorder=1.5))
    for seg in R["segs"]:                    # 航线按通道色 + 行进方向箭标
        xs = [p[0] for p in seg["pts"]]
        ys = [p[1] for p in seg["pts"]]
        ax.plot(xs, ys, color=CH_COLOR[seg["branch"]], lw=2.0, zorder=3,
                solid_capstyle="round", solid_joinstyle="round")
        seg_len = sum(math.hypot(seg["pts"][k + 1][0] - seg["pts"][k][0],
                                 seg["pts"][k + 1][1] - seg["pts"][k][1])
                      for k in range(len(seg["pts"]) - 1))
        if seg_len >= 90.0:
            (mx, my), (ux, uy) = seg_mid_dir(seg["pts"])
            L = 9.0                                        # 箭标半长 (米)
            tail, tip = (mx - ux * L, my - uy * L), (mx + ux * L, my + uy * L)
            for ms, col, lw in ((11.5, "white", 2.4),
                                (8.0, CH_COLOR[seg["branch"]], 1.2)):
                ax.annotate("", xy=tip, xytext=tail, zorder=3.6,
                            arrowprops=dict(arrowstyle="-|>", color=col,
                                            lw=lw, mutation_scale=ms,
                                            shrinkA=0, shrinkB=0))
    # 近邻节点 (<45 m, 按移位后坐标) 的数字标签反向偏移, 避免互压
    flipped = set()
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            ia, ib = nodes[a], nodes[b]
            xa, ya = draw_xy[ia]
            xb, yb = draw_xy[ib]
            if math.hypot(xa - xb, ya - yb) < 45:
                flipped.add((ia, ib))
    left_of = {j for (_, j) in flipped}
    right_of = {i for (i, _) in flipped}
    for i in nodes:                          # 节点: 白底圆 + 高度渐变边框, 大小∝demand
        x, y, z = draw_xy[i][0], draw_xy[i][1], pos[i][2]
        ax.scatter([x], [y], s=dem[i] * 430.0, facecolor="white",
                   edgecolor=CMAP_ALT(min(1.0, max(0.0, z / wz1))),
                   linewidth=1.5, zorder=4)
        if i in left_of:
            dx, dy, ha, va = -5.5, 5.0, "right", "bottom"
        elif i in right_of:
            dx, dy, ha, va = 5.5, -5.0, "left", "top"
        else:
            dx, dy, ha, va = 4.6, 4.6, "left", "bottom"
        ax.annotate(str(order[i]), xy=(x, y), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=7,
                    fontweight="bold", color=INK, zorder=6,
                    path_effects=HALO, annotation_clip=False)
    ax.scatter([pos[0][0]], [pos[0][1]], marker="s", s=52, facecolor="white",
               edgecolor=INK, linewidth=1.2, zorder=5)
    below = (pos[0][1] - y0) / (y1 - y0) >= 0.22            # 仓库近下缘→标签放上方
    ax.annotate("Depot", xy=(pos[0][0], pos[0][1]),
                xytext=(0, -11) if below else (0, 9),
                textcoords="offset points", ha="center",
                va="top" if below else "bottom",
                fontsize=7, fontweight="bold", color=INK, zorder=6,
                path_effects=HALO, annotation_clip=False)
    # 100 m 比例尺 (左下角, 白色垫层避免压建筑; 数据坐标 → 与面板同缩放)
    sbx = x0 + 0.045 * (x1 - x0)
    sby = y0 + 0.055 * (y1 - y0)
    pad_x, pad_lo, pad_hi = 5.0 / sc, 5.0 / sc, 17.0 / sc    # pt → 米
    ax.add_patch(mpatches.Rectangle(
        (sbx - pad_x, sby - pad_lo), 100.0 + 2 * pad_x, pad_lo + pad_hi,
        facecolor="white", edgecolor="none", alpha=0.78, zorder=5.5))
    for xx in (sbx, sbx + 100.0):            # 两端竖刻线
        ax.plot([xx, xx], [sby - 3.5, sby + 3.5], color=INK, lw=1.8, zorder=6,
                path_effects=HALO)
    ax.plot([sbx, sbx + 100.0], [sby, sby], color=INK, lw=1.8, zorder=6,
            solid_capstyle="butt", path_effects=HALO)
    ax.annotate("100 m", xy=(sbx + 50.0, sby), xytext=(0, 4.5),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=7, color=INK, zorder=6, path_effects=HALO)
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold",
                 color=INK, pad=4)
    ax.text(0.985, 0.965, kJ_text, transform=ax.transAxes, ha="right",
            va="top", fontsize=7.5, color=INK2, fontweight="bold", zorder=6,
            path_effects=HALO,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor="none", alpha=0.85))
    ax.set_xlabel("Easting (m)", fontsize=8, color=INK2)
    ax.set_ylabel("Northing (m)", fontsize=8, color=INK2)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    ax.tick_params(labelsize=6.8, colors=INK2, length=2.6, width=0.6)
    ax.grid(True, color=GRID, linestyle=":", linewidth=0.6, alpha=0.6)


def draw_profile(ax, R, order, wz1, title, z_ceil, s_max, panel_w_pt):
    """高度–累计里程剖面: 逐段填充 + 线 + 右轴载重绿虚线 + 停靠数字(防撞错落)。"""
    axr = ax.twinx()
    for seg in R["segs"]:                    # 逐段填充 + 线
        ss, zz = seg["s"], [p[2] for p in seg["pts"]]
        c = CH_COLOR[seg["branch"]]
        ax.fill_between(ss, 0, zz, color=c, alpha=0.32, lw=0, zorder=2)
        ax.plot(ss, zz, color=c, lw=1.8, zorder=3,
                solid_capstyle="round", solid_joinstyle="round")
    stops = []                               # 停靠点: 起点方形(仓库), 客户圆点+数字
    for k, seg in enumerate(R["segs"]):
        i = R["sequence"][k]
        stops.append((seg["s"][0], seg["pts"][0][2], i))
    i_end = R["sequence"][-1]
    stops.append((R["total_s"], R["segs"][-1]["pts"][-1][2], i_end))
    # 停靠数字防撞 v2: 与最近两个已放标签比水平间距; 低高度停靠尽量不放下方
    placed = []                              # [(s_pt, place_below), ...]
    for t, (s0, z0, i) in enumerate(stops):
        if i == 0:
            ax.plot([s0], [z0], marker="s", ms=4.0, mfc="white", mec=INK,
                    mew=1.0, zorder=5, linestyle="none")
        else:
            ax.plot([s0], [z0], marker="o", ms=3.8,
                    mfc=CMAP_ALT(min(1.0, max(0.0, z0 / wz1))), mec="white",
                    mew=0.9, zorder=5, linestyle="none")
        s_pt = s0 / max(s_max, 1e-9) * panel_w_pt
        near = [(sp, pb) for sp, pb in placed[-2:] if abs(sp - s_pt) < 15.0]
        ups = any(not pb for _, pb in near)
        downs = any(pb for _, pb in near)
        place_below = False
        dx_off = 0
        if z0 > 0.88 * z_ceil:                # 近峰值: 数字放点下方, 免戳出轴顶压标题
            place_below = True
        elif ups and not downs:               # 上方被占 → 下方 (过低则右移避让)
            if z0 >= 0.18 * z_ceil:
                place_below = True
            else:
                dx_off = 9
        elif downs and not ups:               # 下方被占 → 上方
            place_below = False
        elif ups and downs:                   # 两侧都被占 → 上方 + 右移错位
            dx_off = 9
        placed.append((s_pt, place_below))
        if i != 0:
            ax.annotate(str(order[i]), xy=(s0, z0),
                        xytext=(dx_off, -8.5) if place_below else (dx_off, 6.5),
                        textcoords="offset points",
                        ha="left" if dx_off else "center",
                        va="top" if place_below else "bottom",
                        fontsize=6.5, fontweight="bold", color=INK, zorder=6,
                        path_effects=HALO, annotation_clip=False,
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                                  edgecolor="none", alpha=0.8))
    loads = [(0.0, R["segs"][0]["load_g"])]  # 载重阶梯线 (s=0 满载起画)
    for seg in R["segs"]:
        loads.append((seg["s"][0], seg["load_g"]))
        loads.append((seg["s"][-1], seg["load_g"]))
    ls, lg_ = zip(*loads)
    axr.plot(ls, lg_, color=CH_COLOR["load"], lw=1.4, ls=(0, (6, 4)), zorder=4)
    axr.set_ylim(0, 1000)
    axr.set_yticks([0, 300, 600, 900])
    axr.set_ylabel("Payload (g)", fontsize=8, color=CH_COLOR["load"])
    axr.tick_params(labelsize=6.8, colors=CH_COLOR["load"], length=2.6,
                    width=0.6)
    axr.spines["right"].set_color(CH_COLOR["load"])
    axr.spines["right"].set_linewidth(0.8)
    axr.spines["top"].set_visible(False)
    ax.set_ylim(0, z_ceil)
    ax.set_xlim(0, s_max * 1.005)            # (c)(d) 共享 x 轴, 里程可直接对读
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold",
                 color=INK, pad=9)           # pad 加大: 高峰数字不再压标题
    ax.text(0.985, 0.955, f"L = {R['total_s']:,.0f} m", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=INK2, zorder=6,
            path_effects=HALO,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor="none", alpha=0.85))
    ax.set_xlabel("Distance along route (m)", fontsize=8, color=INK2)
    ax.set_ylabel("Altitude (m)", fontsize=8, color=INK2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    ax.tick_params(labelsize=6.8, colors=INK2, length=2.6, width=0.6)
    ax.grid(axis="y", color=GRID, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.spines["top"].set_visible(False)


# ---------------------------------------------------------------- 主流程
def main():
    ab, n = CELL.split("_")
    P = json.loads((ROOT / "results" / "logs" / f"p6_matched_{CELL}.json")
                   .read_text(encoding="utf-8"))
    D = json.loads((ROOT / "data" / "instances" /
                    f"{CITY_FILE[ab]}_{n}nodes.json").read_text(encoding="utf-8"))
    pos = [c["pos"] for c in D["customers"]]
    dem = [c.get("demand_kg", 0.0) for c in D["customers"]]
    blds = list(D.get("buildings", []))
    for b in D.get("skybridges", []):
        blds.append({"id": b.get("id"), "polygon": b.get("polygon"),
                     "z_max": b.get("z_max")})
    oracle = M.TangentOracle3D(blds, h_safe=5.0, safety_margin_2d=1.0)

    R2 = build_route(oracle, P["L2"]["route"], pos)
    R3 = build_route(oracle, P["L3"]["route"], pos)

    # 走廊 = 两序全部节点 x-y 包围盒外扩 120 m, 建筑与之相交即保留 (与 html 一致)
    all_xy = [pos[i][:2] for R in (R2, R3) for i in R["sequence"]]
    xs = [q[0] for q in all_xy]
    ys = [q[1] for q in all_xy]
    cx0, cx1 = min(xs) - 120, max(xs) + 120
    cy0, cy1 = min(ys) - 120, max(ys) + 120
    keep_blds = []
    for b in blds:
        px = [q[0] for q in b["polygon"]]
        py = [q[1] for q in b["polygon"]]
        if max(px) >= cx0 and min(px) <= cx1 and max(py) >= cy0 and min(py) <= cy1:
            keep_blds.append({"poly": b["polygon"], "z": float(b.get("z_max", 0))})
    wz1 = max([b["z"] for b in keep_blds] +
              [pos[i][2] for i in R3["sequence"]] + [10])
    z_ceil = math.ceil(max(p[2] for R in (R2, R3)
                           for seg in R["segs"] for p in seg["pts"]) / 50.0) * 50

    ord2, ord3 = {}, {}
    for k, i in enumerate([i for i in R2["sequence"] if i != 0], start=1):
        ord2[i] = k
    for k, i in enumerate([i for i in R3["sequence"] if i != 0], start=1):
        ord3[i] = k

    e2, e3 = P["L2"]["total_kJ"], P["L3"]["total_kJ"]
    d_kJ, pct = P["d_kJ"], 100.0 * P["d_kJ"] / P["L2"]["total_kJ"]

    # ---- 画布: 190 mm x 140 mm, 2x2, 四面板绘制框等大 ----
    fig = plt.figure(figsize=(190 / 25.4, 140 / 25.4))
    gs = fig.add_gridspec(2, 2, left=0.068, right=0.935, top=0.885,
                          bottom=0.093, wspace=0.30, hspace=0.40)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    # 单元格物理宽高比 → 数据窗口对称外扩到同比例 (面板占满格, 四框等大)
    bb = ax_a.get_position()
    box_aspect = (bb.width * fig.get_size_inches()[0]) / \
                 (bb.height * fig.get_size_inches()[1])
    win = expand_window(cx0, cx1, cy0, cy1, box_aspect)
    panel_w_pt = bb.width * fig.get_size_inches()[0] * 72.0

    draw_plan(ax_a, R2, pos, dem, ord2, keep_blds, wz1,
              "(a) 2D sequence (planar-optimized)", f"{e2:.1f} kJ", win,
              panel_w_pt)
    draw_plan(ax_b, R3, pos, dem, ord3, keep_blds, wz1,
              "(b) 3D sequence (Aero-GCS)",
              f"{e3:.1f} kJ ({MINUS}{pct:.1f}%)", win, panel_w_pt)

    s_max = max(R2["total_s"], R3["total_s"])   # (c)(d) 共享里程轴
    draw_profile(ax_c, R2, ord2, wz1, "(c) Altitude profile " + MINUS +
                 " 2D sequence", z_ceil, s_max, panel_w_pt)
    draw_profile(ax_d, R3, ord3, wz1, "(d) Altitude profile " + MINUS +
                 " 3D sequence", z_ceil, s_max, panel_w_pt)

    # ---- 顶部共享图例: 通道色线段 + 节点/仓库 ----
    handles = [Line2D([0], [0], color=CH_COLOR["direct"], lw=2.0,
                      label="Direct"),
               Line2D([0], [0], color=CH_COLOR["overtop"], lw=2.0,
                      label="Overtop"),
               Line2D([0], [0], color=CH_COLOR["bypass"], lw=2.0,
                      label="Bypass"),
               Line2D([0], [0], color=CH_COLOR["load"], lw=1.4,
                      ls=(0, (6, 4)), label="Payload (right axis)"),
               Line2D([0], [0], marker="o", ms=5.2, mfc="white",
                      mec=NODE_HI, mew=1.4, ls="none",
                      label="Customer (visit order)"),
               Line2D([0], [0], marker="s", ms=5.0, mfc="white", mec=INK,
                      mew=1.2, ls="none", label="Depot")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.372, 1.00),
               ncol=6, fontsize=6.9, handlelength=1.7, columnspacing=1.0,
               frameon=False)
    # 节点高度渐变色条 (与图例同一行, 右侧)
    cax = fig.add_axes([0.800, 0.9635, 0.125, 0.016])
    cax.imshow(np.linspace(0, 1, 256).reshape(1, -1), aspect="auto",
               cmap=CMAP_ALT, zorder=1)
    cax.set_xticks([])
    cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_edgecolor(BLD_EDGE)
        sp.set_linewidth(0.4)
    cax.text(-0.012, 0.5, "Node altitude", transform=cax.transAxes,
             ha="right", va="center", fontsize=7.2, color=INK2)
    cax.text(1.012, 0.5, f"0{MINUS}{wz1:.0f} m", transform=cax.transAxes,
             ha="left", va="center", fontsize=6.8, color=INK2)

    out_dir = ROOT / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "F6_trajectory_sg60.svg", bbox_inches="tight")
    fig.savefig(out_dir / "F6_trajectory_sg60.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


    # ---- 自检 ----
    png = out_dir / "F6_trajectory_sg60.png"
    sz = png.stat().st_size
    assert sz > 100 * 1024, f"PNG too small: {sz} B"
    print("F6 saved ->", out_dir / "F6_trajectory_sg60.png", f"({sz/1024:.0f} KB)")
    print(f"plan window: x [{win[0]:.0f}, {win[1]:.0f}] y [{win[2]:.0f}, "
          f"{win[3]:.0f}] | box_aspect = {box_aspect:.3f} | panel_w = "
          f"{panel_w_pt:.0f} pt")
    print(f"(a) 2D seq : {e2:.1f} kJ | L = {R2['total_s']:.0f} m | "
          f"rho = {P['L2']['rho']} | wclimb = {P['L2']['wclimb_kg_m']} kg*m | "
          f"flight share {P['L2']['share_of_flight']}")
    print(f"(b) 3D seq : {e3:.1f} kJ ({MINUS}{pct:.1f}%) | "
          f"L = {R3['total_s']:.0f} m | rho = {P['L3']['rho']} | "
          f"wclimb = {P['L3']['wclimb_kg_m']} kg*m | "
          f"flight share {P['L3']['share_of_flight']}")
    print(f"    d_kJ = {d_kJ:.1f} kJ | corridor buildings = {len(keep_blds)} | "
          f"wz1 = {wz1:.0f} m | z_ceil = {z_ceil} m | stops = 12+depot")


if __name__ == "__main__":
    main()
