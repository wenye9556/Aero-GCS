#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rewrite matched-pair table rows in manuscript from current p6 logs."""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"
GIS = ROOT / "data" / "instances"
MAN = ROOT / "paper" / "manuscript.tex"
NAMES = {"sg": "Singapore", "sz": "Shenzhen", "sh": "Shanghai"}
CITY = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
        "sh": "shanghai_lujiazui"}
CELLS = [(ab, n) for ab in ("sg", "sz", "sh") for n in (60, 90, 120)]


def rho(x):
    if x is None:
        return "None"
    return f"{x:.2f}"


def main():
    rows = {}
    for ab, n in CELLS:
        cell = f"{ab}_{n}"
        d = json.loads((LOGS / f"p6_matched_{cell}.json").read_text(encoding="utf-8"))
        data = json.loads((GIS / f"{CITY[ab]}_{n}nodes.json").read_text(encoding="utf-8"))
        cust = data["customers"]
        z = [c["pos"][2] for c in cust]
        q = [c.get("demand_kg", 0.0) for c in cust]
        seq = d["L3"]["route"]["sequence"]
        ideal = sum(q[i] * max(0.0, z[i] - z[0]) for i in seq if i != 0)
        l2, l3 = d["L2"], d["L3"]
        rows[cell] = dict(
            dkj=l3["total_kJ"] - l2["total_kJ"],
            dpct=100 * (l3["total_kJ"] - l2["total_kJ"]) / l2["total_kJ"],
            wc2=l2["wclimb_kg_m"], wc3=l3["wclimb_kg_m"],
            eta2=100 * l2["wclimb_kg_m"] / ideal if ideal else 0,
            eta3=100 * l3["wclimb_kg_m"] / ideal if ideal else 0,
            rho2=l2["rho"], rho3=l3["rho"],
            top2=l2["share_of_flight"]["overtop"],
            top3=l3["share_of_flight"]["overtop"])
    lines = []
    city_means = {}
    for ab in ("sg", "sz", "sh"):
        cs = [rows[f"{ab}_{n}"] for n in (60, 90, 120)]
        for n in (60, 90, 120):
            r = rows[f"{ab}_{n}"]
            lines.append(
                f"{NAMES[ab]} {n} & ${r['dkj']:+.1f}$ (${r['dpct']:+.1f}\\%$) & "
                f"${r['wc2']:.1f}\\to {r['wc3']:.1f}$ & "
                f"${r['eta2']:.0f}\\%\\to {r['eta3']:.0f}\\%$ & "
                f"${rho(r['rho2'])}\\to {rho(r['rho3'])}$ & "
                f"${r['top2']:.1f}\\%\\to {r['top3']:.1f}\\%$ \\\\")
        cm = dict(
            dkj=st.mean(x["dkj"] for x in cs),
            dpct=st.mean(x["dpct"] for x in cs),
            wc2=st.mean(x["wc2"] for x in cs), wc3=st.mean(x["wc3"] for x in cs),
            eta2=st.mean(x["eta2"] for x in cs), eta3=st.mean(x["eta3"] for x in cs),
            rho2=st.mean(x["rho2"] for x in cs), rho3=st.mean(x["rho3"] for x in cs),
            top2=st.mean(x["top2"] for x in cs), top3=st.mean(x["top3"] for x in cs))
        city_means[ab] = cm
        lines.append(f"\\textbf{{Mean}} & ${cm['dkj']:+.1f}$ (${cm['dpct']:+.1f}\\%$) & "
                     f"${cm['wc2']:.1f}\\to {cm['wc3']:.1f}$ & "
                     f"${cm['eta2']:.0f}\\%\\to {cm['eta3']:.0f}\\%$ & "
                     f"${cm['rho2']:.2f}\\to {cm['rho3']:.2f}$ & "
                     f"${cm['top2']:.1f}\\%\\to {cm['top3']:.1f}\\%$ \\\\")
        lines.append(r"\addlinespace[2.5pt]")
    lines.pop()  # last addlinespace
    allr = list(rows.values())
    am = dict(
        dkj=st.mean(x["dkj"] for x in allr), dpct=st.mean(x["dpct"] for x in allr),
        wc2=st.mean(x["wc2"] for x in allr), wc3=st.mean(x["wc3"] for x in allr),
        eta2=st.mean(x["eta2"] for x in allr), eta3=st.mean(x["eta3"] for x in allr),
        rho2=st.mean(x["rho2"] for x in allr), rho3=st.mean(x["rho3"] for x in allr),
        top2=st.mean(x["top2"] for x in allr), top3=st.mean(x["top3"] for x in allr))
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Mean (9 cells)}} & ${am['dkj']:+.1f}$ (${am['dpct']:+.1f}\\%$) & "
                 f"${am['wc2']:.1f}\\to {am['wc3']:.1f}$ & "
                 f"${am['eta2']:.0f}\\%\\to {am['eta3']:.0f}\\%$ & "
                 f"${am['rho2']:.2f}\\to {am['rho3']:.2f}$ & "
                 f"${am['top2']:.1f}\\%\\to {am['top3']:.1f}\\%$ \\\\")
    new_rows = "\n".join(lines) + "\n"
    s = MAN.read_text(encoding="utf-8")
    anchor = s.index(r"\label{tab:matched_pairs}")
    a = s.index(r"\midrule", anchor) + len(r"\midrule")
    b = s.index(r"\bottomrule", a)
    s = s[:a] + "\n" + new_rows + s[b:]
    MAN.write_text(s, encoding="utf-8")
    print(new_rows)
    print("citymeans", city_means)
    print("allmeans", am)


if __name__ == "__main__":
    main()
