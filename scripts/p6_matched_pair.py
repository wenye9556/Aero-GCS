#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P6 matched-pair comparison: same customer set, 2D-optimal order vs 3D order,
both replayed through the online 3D oracle (hover included on both sides).

Usage: python scripts/p6_matched_pair.py --cell sh_60
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs.online import (OnlineArcOracle, build_planar_tensor,  # noqa: E402
                             buildings_from_data)
from aero_gcs.experiments import runner as E  # noqa: E402

CITIES = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
          "sh": "shanghai_lujiazui"}


def spearman(x, y):
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = (rx - rx.mean()) / (rx.std() + 1e-12)
    ry = (ry - ry.mean()) / (ry.std() + 1e-12)
    return float((rx * ry).mean())


def metrics(route, pos, dem_kg):
    seq = route["sequence"]
    z = [pos[i][2] for i in seq[1:-1]]
    rho = spearman(list(range(len(z))), z)
    load = sum(dem_kg[u] for u in seq[1:-1])
    wc = climb = 0.0
    for k in range(len(seq) - 1):
        dz = pos[seq[k + 1]][2] - pos[seq[k]][2]
        if dz > 0:
            climb += dz
            wc += load * dz
        if seq[k + 1] != 0:
            load -= dem_kg[seq[k + 1]]
    fl = {"direct": 0.0, "overtop": 0.0, "bypass": 0.0}
    hov = 0.0
    for lg in route["legs"]:
        br = lg["branch"].replace("legacy_fallback_", "")
        fl[br] = fl.get(br, 0.0) + lg["flight_J"]
        hov += lg["hover_J"]
    tot = sum(fl.values()) + hov
    return {"rho": None if rho is None else round(rho, 3),
            "wclimb_kg_m": round(wc, 1), "climb_m": round(climb, 1),
            "zspan_m": round(max(z) - min(z), 1) if z else 0.0,
            "hover_kJ": round(hov / 1e3, 3),
            "flight_kJ": {k: round(v / 1e3, 3) for k, v in fl.items()},
            "total_kJ": round(tot / 1e3, 3),
            "share_of_total": {k: round(v / tot * 100, 1) for k, v in
                               [("hover", hov)] + list(fl.items())},
            "share_of_flight": {k: round(v / sum(fl.values()) * 100, 1)
                                for k, v in fl.items()}}


def planar_2opt(custs, costs, depot=0):
    """Nearest-neighbour + 2-opt under planar costs (incl. hover)."""
    def rc(seq):
        return costs.route_cost([depot] + seq + [depot])

    un = list(custs)
    seq, cur = [], depot
    while un:
        nxt = min(un, key=lambda j: costs.cost(cur, j, 10 ** 9))
        seq.append(nxt)
        un.remove(nxt)
        cur = nxt
    best = rc(seq)
    improved = True
    while improved:
        improved = False
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                cand = seq[:i] + seq[i:j + 1][::-1] + seq[j + 1:]
                c = rc(cand)
                if c < best - 1e-6:
                    seq, best, improved = cand, c, True
    return [depot] + seq + [depot]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="sh_60")
    a = ap.parse_args()
    ab, n = a.cell.split("_")
    n = int(n)
    city = CITIES[ab]
    data = json.loads((E.GIS / f"{city}_{n}nodes.json").read_text(encoding="utf-8"))
    cust = data["customers"]
    pos = [c["pos"] for c in cust]
    dem_kg = [c.get("demand_kg", 0.0) for c in cust]
    dem_g = [int(round(c.get("demand_kg", 0.0) * 1000)) for c in cust]
    orc = OnlineArcOracle(cust, buildings_from_data(data), use_optimal_speed=True)

    # representative route from the 3D M4 solution (widest altitude span)
    p4f = E.LOGS / "p4_routes" / f"{a.cell}_routes.json"
    l3 = json.loads(p4f.read_text(encoding="utf-8"))["routes"]
    feat = max(l3, key=lambda r: max(pos[i][2] for i in r["sequence"][1:-1]) -
               min(pos[i][2] for i in r["sequence"][1:-1]))
    seq3 = feat["sequence"]
    custs = seq3[1:-1]

    Tpl = build_planar_tensor(cust, q_steps=21)
    costs = G.ArcCosts(Tpl, np.array(dem_g, dtype=np.int64), dynamic_payload=True)
    seq2 = planar_2opt(custs, costs)

    rt3 = orc.replay_route(seq3, include_trajectory=True)
    rt2 = orc.replay_route(seq2, include_trajectory=True)
    rt3["sequence"] = [int(x) for x in seq3]
    rt2["sequence"] = [int(x) for x in seq2]
    m3, m2 = metrics(rt3, pos, dem_kg), metrics(rt2, pos, dem_kg)
    d = m2["total_kJ"] - m3["total_kJ"]
    out = {"cell": a.cell, "L3": {"route": rt3, **m3}, "L2": {"route": rt2, **m2},
           "d_kJ": round(d, 2),
           "planar_cost_2D_J": round(costs.route_cost(seq2), 1),
           "planar_cost_3D_J": round(costs.route_cost(seq3), 1)}
    p = E.LOGS / f"p6_matched_{a.cell}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{a.cell}: 2D={m2['total_kJ']:.1f} 3D={m3['total_kJ']:.1f} "
          f"delta={d:+.1f} kJ -> {p}")


if __name__ == "__main__":
    main()
