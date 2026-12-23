#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rewrite the LaTeX rows of Table `tab:2d_counterfactual` from p5/ablation logs."""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"
MAN = ROOT / "paper" / "manuscript.tex"
CELLS = [("sg", 60), ("sg", 90), ("sg", 120),
         ("sz", 60), ("sz", 90), ("sz", 120),
         ("sh", 60), ("sh", 90), ("sh", 120)]
NAMES = {"sg": "Singapore", "sz": "Shenzhen", "sh": "Shanghai"}


def main():
    p5 = json.loads((LOGS / "p5_lambda2_channels.json").read_text(encoding="utf-8"))
    ab = json.loads((LOGS / "ablation4_post.json").read_text(encoding="utf-8"))
    rows = []
    for abk, n in CELLS:
        cell = f"{abk}_{n}"
        l1 = p5[cell]["S1_planar_kJ"]
        l2 = p5[cell]["S2_replay_kJ"]
        l3 = ab[cell]["arms"]["M4"]["ub_kJ"]
        rows.append((NAMES[abk], n, l1, l2, l3, l2 / l1,
                     100 * (l2 - l3) / l2))
    lines = []
    for name, n, l1, l2, l3, ratio, save in rows:
        lines.append(f"{name} {n} & {l1:.1f} & {l2:.1f} & {l3:.1f} "
                     f"& {ratio:.2f}$\\times$ & {save:.1f}\\% \\\\")
    m1 = st.mean(r[2] for r in rows)
    m2 = st.mean(r[3] for r in rows)
    m3 = st.mean(r[4] for r in rows)
    agg_ratio = sum(r[3] for r in rows) / sum(r[2] for r in rows)
    agg_save = 100 * (sum(r[3] for r in rows) - sum(r[4] for r in rows)) / sum(r[3] for r in rows)
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Mean}} & \\textbf{{{m1:.1f}}} & \\textbf{{{m2:.1f}}} "
                 f"& \\textbf{{{m3:.1f}}} & \\textbf{{{agg_ratio:.2f}$\\times$}} "
                 f"& \\textbf{{{agg_save:.1f}\\%}} \\\\")
    new = "\n".join(lines) + "\n"
    s = MAN.read_text(encoding="utf-8")
    anchor = s.index(r"\label{tab:2d_counterfactual}")
    a = s.index(r"\begin{tabular}{@{}cccccc@{}}", anchor)
    b = s.index(r"\end{tabular}", a)
    block = s[a:b]
    # keep \toprule line, replace between \toprule and \bottomrule
    head = block[:block.index(r"\midrule") + len(r"\midrule")]
    # preserve header before first \midrule? Original layout: toprule, header, midrule, rows, midrule, mean, bottomrule
    # rebuild fully with standard header
    new_block = (r"\begin{tabular}{@{}cccccc@{}}" + "\n" + r"\toprule" + "\n"
                 + r"Instance & $\Lambda_1$ (2D Self-Est.) & $\Lambda_2$ (2D Executed in 3D) & $\Lambda_3$ (Aero-GCS) & Underestimation ($\Lambda_2/\Lambda_1$) & Energy Savings \\" + "\n"
                 + r"\midrule" + "\n" + new + r"\bottomrule" + "\n")
    s = s[:a] + new_block + s[b:]
    MAN.write_text(s, encoding="utf-8")
    print("updated table; rows:")
    print(new)
    print("means", m1, m2, m3, agg_ratio, agg_save)


if __name__ == "__main__":
    main()
