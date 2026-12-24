#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rewrite the ablation table in manuscript.tex from ablation4_post.json.
Prints all summary metrics needed to refresh the accompanying prose.
"""
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"
MAN = ROOT / "paper" / "manuscript.tex"
SUP = ROOT / "paper" / "supplementary_material.tex"
CELLS = [("sg", 60), ("sz", 60), ("sh", 60),
         ("sg", 90), ("sz", 90), ("sh", 90),
         ("sg", 120), ("sz", 120), ("sh", 120)]
NAMES = {"sg": "Singapore", "sz": "Shenzhen", "sh": "Shanghai"}


def update_supplement(ab: dict) -> None:
    rows = []
    cert_times = []
    for abk, n in CELLS:
        cell = f"{abk}_{n}"
        a = ab[cell]["arms"]
        t = ab[cell]["times"]
        dlb = a["M4"]["lb_kJ"] - a["M1"]["lb_kJ"]
        dub = a["M1"]["ub_kJ"] - a["M4"]["ub_kJ"]
        cert_times.append(t["t_cert_post_s"])
        dlb_s = f"{dlb:+.1f}" if dlb > 0.05 else "0.0"
        dub_s = f"{dub:.1f}" if dub > 0.05 else "0.0"
        rows.append(
            f"{NAMES[abk]} {n} & {round(t['t_base_s'])} & "
            f"{round(t['t_cert_post_s'])} & {round(t['t_kernel_s'])} & "
            f"{dlb_s} & {dub_s} \\\\")
    new = "\n".join(rows) + "\n"
    s = SUP.read_text(encoding="utf-8")
    anchor = s.index(r"\label{tab:appendix_runtimes}")
    a = s.index(r"\midrule", anchor) + len(r"\midrule")
    b = s.index(r"\bottomrule", a)
    s = s[:a] + "\n" + new + s[b:]
    old = re.search(r"average of \$[0-9.]+\\,\\mathrm\{s\}[^.]*?as little as \$[0-9.]+\\,\\mathrm\{s\}[^)]*\)", s)
    if old is None:
        old = re.search(r"average of \$[0-9.]+\\,\\mathrm\{s\}.*?as little as \$[0-9.]+\\,\\mathrm\{s\}", s)
    if old:
        repl = (f"average of ${st.mean(cert_times):.1f}\\,\\mathrm{{s}}$ across all "
                f"instances (requiring at most ${max(cert_times):.0f}\\,\\mathrm{{s}}$ "
                f"and as little as ${min(cert_times):.0f}\\,\\mathrm{{s}}$)")
        s = s[:old.start()] + repl + s[old.end():]
    SUP.write_text(s, encoding="utf-8")


def main():
    ab = json.loads((LOGS / "ablation4_post.json").read_text(encoding="utf-8"))
    rows = []
    for abk, n in CELLS:
        cell = f"{abk}_{n}"
        a = ab[cell]["arms"]
        m1, m2, m3, m4 = (a[k] for k in ("M1", "M2", "M3", "M4"))
        dlb = m4["lb_kJ"] - m1["lb_kJ"]
        dub = m1["ub_kJ"] - m4["ub_kJ"]
        rows.append({
            "name": NAMES[abk], "n": n, "cell": cell,
            "g1": m1["gap_pct"], "g2": m2["gap_pct"],
            "g3": m3["gap_pct"], "g4": m4["gap_pct"],
            "dlb": dlb, "dlb_pct": 100.0 * dlb / m1["ub_kJ"],
            "dub": dub, "dub_pct": 100.0 * dub / m1["ub_kJ"],
            "lb4": m4["lb_kJ"], "ub4": m4["ub_kJ"],
            "times": ab[cell]["times"],
        })
    lines = []
    for r in rows:
        best = min((r["g1"], "Base"), (r["g2"], "+RP"),
                   (r["g3"], "+LNS"), (r["g4"], "Full"))[1]
        def fmt(v):
            return f"\\textbf{{{v:.2f}}}" if False else f"{v:.2f}"
        # bold best gap column values
        vals = []
        for key in ("g1", "g2", "g3", "g4"):
            vals.append(f"\\textbf{{{r[key]:.2f}}}" if r[key] == min(r["g1"], r["g2"], r["g3"], r["g4"]) else f"{r[key]:.2f}")
        lines.append(
            f"{r['name']} {r['n']} & {vals[0]} & {vals[1]} & {vals[2]} & {vals[3]} "
            f"& {r['dlb']:+.1f} ({r['dlb_pct']:.2f}) & {r['dub']:.1f} ({r['dub_pct']:.2f}) \\\\")
    means = {k: st.mean(r[k] for r in rows) for k in ("g1", "g2", "g3", "g4", "dlb_pct", "dub_pct")}
    sum_dlb = sum(r["dlb"] for r in rows)
    sum_dub = sum(r["dub"] for r in rows)
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Mean / Sum}} & \\textbf{{{means['g1']:.2f}}} & \\textbf{{{means['g2']:.2f}}} "
        f"& \\textbf{{{means['g3']:.2f}}} & \\textbf{{{means['g4']:.2f}}} "
        f"& \\textbf{{{sum_dlb:+.1f} ({means['dlb_pct']:.2f})}} "
        f"& \\textbf{{{sum_dub:.1f} ({means['dub_pct']:.2f})}} \\\\")
    new = "\n".join(lines) + "\n"
    s = MAN.read_text(encoding="utf-8")
    anchor = s.index(r"\label{tab:ablation_results}")
    a = s.index(r"\midrule", anchor) + len(r"\midrule")
    b = s.index(r"\bottomrule", a)
    s = s[:a] + "\n" + new + s[b:]
    # update sum/mean numbers in the table note if still present
    s = re.sub(r"sums \(\$[0-9.]+ and \$[0-9.]+\\,\\mathrm\{kJ\}\$\)",
               lambda _m: f"sums (${sum_dlb:.1f}$ and ${sum_dub:.1f}\\,\\mathrm{{kJ}}$)", s)
    s = re.sub(r"the [0-9.]+ percentage-point mean tightening",
               f"the {means['g1'] - means['g4']:.2f} percentage-point mean tightening", s)
    s = s.replace("computed from cell values rounded to two decimals",
                  "computed from unrounded cell values")
    MAN.write_text(s, encoding="utf-8")
    update_supplement(ab)
    print(new)
    print("means", json.dumps(means, indent=2))
    print("sum", round(sum_dlb, 2), round(sum_dub, 2))
    print("pp_tighten", round(means["g1"] - means["g4"], 3))
    print("g4 range", min(r["g4"] for r in rows), max(r["g4"] for r in rows))
    print("rows", json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
