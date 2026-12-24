#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute paper summary tokens from results/logs and substitute @@TOKEN@@ placeholders."""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"
CELLS = [("sg", 60), ("sz", 60), ("sh", 60),
         ("sg", 90), ("sz", 90), ("sh", 90),
         ("sg", 120), ("sz", 120), ("sh", 120)]
NAMES = {"sg": "Singapore", "sz": "Shenzhen", "sh": "Shanghai"}


def load(name):
    p = LOGS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct_range(lo, hi, fmt="{:.1f}"):
    return (fmt.format(lo) + "--" + fmt.format(hi))


def main():
    tokens = {}
    ab = load("ablation4_post.json")
    if ab:
        rows = []
        for abk, n in CELLS:
            cell = f"{abk}_{n}"
            if cell in ab:
                rows.append(ab[cell]["arms"])
        if len(rows) == 9:
            mg = [st.mean(r[k]["gap_pct"] for r in rows) for k in ("M1", "M2", "M3", "M4")]
            tokens["MEAN_GAP"] = f"{mg[3]:.2f}"
            tokens["PP_TIGHT"] = f"{mg[0] - mg[3]:.2f}"
            tokens["M4_MIN"] = f"{min(r['M4']['gap_pct'] for r in rows):.2f}"
            tokens["M4_MAX"] = f"{max(r['M4']['gap_pct'] for r in rows):.2f}"
            tokens["DLB_SUM"] = f"{sum(r['M4']['lb_kJ'] - r['M1']['lb_kJ'] for r in rows):.1f}"
            tokens["DUB_SUM"] = f"{sum(r['M1']['ub_kJ'] - r['M4']['ub_kJ'] for r in rows):.1f}"
            tokens["DLB_REL_MEAN"] = f"{st.mean(100*(r['M4']['lb_kJ']-r['M1']['lb_kJ'])/r['M1']['ub_kJ'] for r in rows):.2f}"
            tokens["DUB_REL_MEAN"] = f"{st.mean(100*(r['M1']['ub_kJ']-r['M4']['ub_kJ'])/r['M1']['ub_kJ'] for r in rows):.2f}"
            tokens["MEAN_GAPS"] = "/".join(f"{x:.2f}" for x in mg)
    p5 = load("p5_lambda2_channels.json")
    if p5:
        rows = []
        for abk, n in CELLS:
            cell = f"{abk}_{n}"
            if cell not in p5 or not ab or cell not in ab:
                continue
            l1 = p5[cell]["S1_planar_kJ"]
            l2 = p5[cell]["S2_replay_kJ"]
            l3 = ab[cell]["arms"]["M4"]["ub_kJ"]
            rows.append((l1, l2, l3, l2 / l1, 100 * (l2 - l3) / l2))
        if len(rows) == 9:
            ratios = [r[3] for r in rows]
            saves = [r[4] for r in rows]
            agg_ratio = sum(r[1] for r in rows) / sum(r[0] for r in rows)
            agg_save = 100 * (sum(r[1] for r in rows) - sum(r[2] for r in rows)) / sum(r[1] for r in rows)
            tokens["UNDER_RANGE"] = f"{min(ratios):.2f}--{max(ratios):.2f} times"
            tokens["SAVE_RANGE"] = pct_range(min(saves), max(saves)) + r"\%"
            tokens["RATIO_AGG"] = f"{agg_ratio:.2f}"
            tokens["SAVE_AGG"] = f"{agg_save:.1f}"
            tokens["L1_MIN"] = f"{min(r[0] for r in rows):.1f}"
            tokens["L1_MAX"] = f"{max(r[0] for r in rows):.1f}"
            tokens["L2_MIN"] = f"{min(r[1] for r in rows):.1f}"
            tokens["L2_MAX"] = f"{max(r[1] for r in rows):.1f}"
            tokens["L3_MIN"] = f"{min(r[2] for r in rows):.1f}"
            tokens["L3_MAX"] = f"{max(r[2] for r in rows):.1f}"
            rs = [p5[f"{abk}_{n}"].get("route_stats", {}) for abk, n in CELLS
                  if f"{abk}_{n}" in p5]
            total_routes = sum(x.get("routes_n", 0) for x in rs)
            breach = sum(x.get("S2_over_Emax", 0) for x in rs)
            over500 = sum(x.get("S2_over_500kJ", 0) for x in rs)
            maxr = max((x.get("S2_route_max_kJ", 0) for x in rs), default=0)
            tokens["BREACH_N"] = str(breach)
            tokens["ROUTE_N"] = str(total_routes)
            tokens["BREACH_PCT"] = f"{100*breach/max(1,total_routes):.0f}\\%"
            tokens["OVER500"] = str(over500)
            tokens["MAX_ROUTE"] = f"{maxr:.0f}"
            # per-parcel operating metrics
            parcels3 = [360.0 * n / (ab[f"{abk}_{n}"]["arms"]["M4"]["ub_kJ"])
                        for abk, n in CELLS if f"{abk}_{n}" in ab]
            parcels2 = [360.0 * n / p5[f"{abk}_{n}"]["S2_replay_kJ"]
                        for abk, n in CELLS if f"{abk}_{n}" in p5]
            kj3 = [ab[f"{abk}_{n}"]["arms"]["M4"]["ub_kJ"] / n
                   for abk, n in CELLS if f"{abk}_{n}" in ab]
            kj2 = [p5[f"{abk}_{n}"]["S2_replay_kJ"] / n
                   for abk, n in CELLS if f"{abk}_{n}" in p5]
            tokens["PARCEL3D_RANGE"] = pct_range(min(parcels3), max(parcels3))
            tokens["PARCEL2D_RANGE"] = pct_range(min(parcels2), max(parcels2))
            tokens["KJ3D_RANGE"] = pct_range(min(kj3), max(kj3), "{:.0f}")
            tokens["KJ2D_RANGE"] = pct_range(min(kj2), max(kj2), "{:.0f}")
    p4 = load("p4_energy_decomposition.json")
    if p4:
        hs, av, direct, top, byp = [], [], [], [], []
        for abk, n in CELLS:
            cell = f"{abk}_{n}"
            if cell not in p4:
                continue
            d = p4[cell]
            tot = d["sum_kJ"]
            fl = d["flight_kJ"]
            hs.append(100 * d["hover_kJ"] / tot)
            av.append(100 * (d["flight_overtop_kJ"] + d["flight_bypass_kJ"]) / fl)
            direct.append(100 * d["flight_direct_kJ"] / fl)
            top.append(100 * d["flight_overtop_kJ"] / fl)
            byp.append(100 * d["flight_bypass_kJ"] / fl)
        if hs:
            tokens["HOVER_RANGE"] = pct_range(min(hs), max(hs))
            tokens["HOVER_AVG"] = f"{st.mean(hs):.1f}"
            tokens["AVOID_RANGE"] = pct_range(min(av), max(av))
            tokens["DIRECT_SHARE_RANGE"] = pct_range(min(direct), max(direct))
            tokens["OVERTOP_SHARE_RANGE"] = pct_range(min(top), max(top))
            tokens["BYPASS_SHARE_RANGE"] = pct_range(min(byp), max(byp))
    p6s = load("p6_matched_summary.json")
    if p6s:
        rows = p6s["rows"]
        rel = [100 * (r["delta_kJ"] / (100 - 0)) for r in []]  # placeholder
        # relative to certified 3D energy = L2-L3 over L3
        rels = []
        for abk, n in CELLS:
            cell = f"{abk}_{n}"
            f = LOGS / f"p6_matched_{cell}.json"
            if f.exists():
                d = json.loads(f.read_text(encoding="utf-8"))
                rels.append(100 * (d["L2"]["total_kJ"] - d["L3"]["total_kJ"]) / d["L3"]["total_kJ"])
        if rels:
            tokens["MATCH_REL_RANGE"] = pct_range(min(rels), max(rels))
            tokens["MATCH_REL_MEAN"] = f"{st.mean(rels):.1f}"
    # replacement
    files = [ROOT / "paper" / x for x in
             ("manuscript.tex", "supplementary_material.tex", "highlights.tex", "cover_letter.tex")]
    for f in files:
        if not f.exists():
            continue
        s = f.read_text(encoding="utf-8")
        for k, v in tokens.items():
            s = s.replace(f"@@{k}@@", v)
        f.write_text(s, encoding="utf-8")
        left = [k for k in tokens if f"@@{k}@@" in s]
        print(f.name, "remaining tokens:", left[:5], "count", s.count("@@"))
    print("tokens:", json.dumps(tokens, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
