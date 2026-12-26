#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render the online open-interval certificate figure from canonical JSON."""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "results/logs/large_instance_certificates.json"
OUT = ROOT / "paper/figures"


def main():
    d = json.loads(CERT.read_text(encoding="utf-8"))
    order = ["sg_60", "sg_90", "sg_120", "sz_60", "sz_90", "sz_120",
             "sh_60", "sh_90", "sh_120"]
    labels = ["SG60", "SG90", "SG120", "SZ60", "SZ90", "SZ120",
              "SH60", "SH90", "SH120"]
    lb = np.array([d["instances"][k]["lb_kJ"] for k in order])
    ub = np.array([d["instances"][k]["ub_kJ"] for k in order])
    gap = np.array([d["instances"][k]["gap_pct"] for k in order])
    old = np.array([d["instances"][k]["historical_eager_baseline"]["gap_pct"]
                    for k in order])
    y = np.arange(len(order))[::-1]

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.3),
                           gridspec_kw={"width_ratios": [1.25, 1.0]})
    # (a) intervals
    for yi, lo, hi in zip(y, lb, ub):
        ax[0].hlines(yi, lo, hi, color="#9ecae1", lw=5, zorder=1)
        ax[0].plot([lo], [yi], marker="o", color="#08519c", ms=4.5, zorder=3)
        ax[0].plot([hi], [yi], marker="s", color="#cb181d", ms=4.5, zorder=3)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(labels)
    ax[0].set_xlabel("Energy (kJ)")
    ax[0].set_title("(a) Online open intervals  [LB, UB]", loc="left",
                    fontsize=9.5, fontweight="bold")
    ax[0].grid(axis="x", ls=":", lw=0.5, alpha=0.6)
    ax[0].set_xlim(700, 2250)
    for yi, hi, g in zip(y, ub, gap):
        ax[0].text(hi + 18, yi, f"{g:.1f}%", va="center", fontsize=7.5,
                   color="#cb181d")

    # (b) gap comparison, historical model gap vs online continuous gap
    h = 0.36
    ax[1].barh(y + h / 2, old, height=h, color="#bdbdbd",
               label="historical 21-anchor planner-cost gap")
    ax[1].barh(y - h / 2, gap, height=h, color="#3182bd",
               label="online continuous open-interval gap")
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(labels)
    ax[1].set_xlabel("Gap (%)")
    ax[1].set_title("(b) Different certified objects", loc="left",
                    fontsize=9.5, fontweight="bold")
    ax[1].grid(axis="x", ls=":", lw=0.5, alpha=0.6)
    ax[1].set_xlim(0, 34)
    ax[1].legend(fontsize=6.8, loc="lower right", frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "F7_online_certificates.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "F7_online_certificates.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "F7_online_certificates.png")


if __name__ == "__main__":
    main()
