#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel P1/P2/P5 physics experiment driver (online oracle, no offline tensor)."""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import physics as M  # noqa: E402
from aero_gcs.online import OnlineArcOracle, buildings_from_data  # noqa: E402

GIS = ROOT / "data" / "instances"
LOGS = ROOT / "results" / "logs"
CITIES = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
          "sh": "shanghai_lujiazui"}
QGRID = np.linspace(0.0, float(M.ENV_CONSTANTS["Q_max"]), 21)


def _p1_p5_one(args):
    ab, city, n, seed = args
    rng = np.random.default_rng(seed)
    data = json.loads((GIS / f"{city}_{n}nodes.json").read_text(encoding="utf-8"))
    cust = data["customers"]
    m = len(cust)
    pairs = sorted({(0, j) for j in range(1, m)} |
                   {tuple(sorted(p)) for p in rng.integers(1, m, size=(400, 2))
                    if p[0] != p[1]})[:300]
    orc = OnlineArcOracle(cust, buildings_from_data(data), use_optimal_speed=True)
    ratios, deltas, viol = [], [], 0
    for i, j in pairs:
        vals = [orc.arc_energy_q(int(i), int(j), float(q)) for q in QGRID]
        ratios.append(vals[-1] / vals[0] if vals[0] > 0 else 1.0)
        deltas.append((vals[-1] - vals[0]) / 1e3)
        if np.any(np.diff(vals) < -1e-9):
            viol += 1
    p1 = {"full_over_empty_ratio_mean": float(np.mean(ratios)),
          "marginal_energy_kJ_mean": float(np.mean(deltas)),
          "mono_violations": int(viol), "arcs": len(pairs)}
    dem = np.array([c.get("demand_kg", 0.0) * 1000 for c in cust[1:]])
    pos = np.array([c["pos"] for c in cust])
    d = np.linalg.norm(pos[1:, None, :2] - pos[1:, :2][None], axis=-1)
    p5 = {"customers": len(cust) - 1,
          "K_min": int(np.ceil(dem.sum() / 1019.0 - 1e-9)),
          "capacity_tightness": float(dem.sum() / (np.ceil(dem.sum() / 1019.0) * 1019.0)),
          "pair_dist_m_mean": float(d.mean())}
    p2 = None
    if n == 60:
        pos2 = [c["pos"] for c in cust]
        d_xy = [math.hypot(pos2[j][0] - pos2[i][0], pos2[j][1] - pos2[i][1])
                for i, j in pairs]
        p2 = {}
        for W in (20.0, 25.0, 30.0):
            base = np.array([M.optimal_profile_energy(L, 0.0, 0.0, W) for L in d_xy])
            e_h, r_mean, r_pa = {}, {}, {}
            for h in range(10, 121, 10):
                forced = np.array([M.optimal_profile_energy(L, float(h), float(h), W)
                                   for L in d_xy])
                e_h[str(h)] = float(forced.mean() / 1e3)
                r_mean[str(h)] = float(forced.mean() / base.mean())
                r_pa[str(h)] = float(np.mean(forced / base))
            p2[f"W={int(W)}N"] = {
                "base_energy_kJ_mean": float(base.mean() / 1e3),
                "forced_energy_kJ_mean": e_h,
                "ratio_of_means": r_mean,
                "ratio_mean_per_arc": r_pa,
                "flat_energy_kJ_mean": float(base.mean() / 1e3)}
    return ab, city, n, p1, p2, p5


def main():
    tasks = []
    idx = 0
    for ab, city in CITIES.items():
        for n in (60, 90, 120):
            tasks.append((ab, city, n, 42 + idx))
            idx += 1
    out = {"P1": {"per_instance": {}}, "P2": {}, "P5": {}}
    with ProcessPoolExecutor(max_workers=min(9, len(tasks))) as ex:
        for ab, city, n, p1, p2, p5 in ex.map(_p1_p5_one, tasks):
            cell = f"{ab}_{n}"
            out["P1"]["per_instance"][cell] = p1
            out["P5"][cell] = p5
            if p2 is not None:
                out["P2"][city] = p2
            print("done", cell, flush=True)
    (LOGS / "model_experiments_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", LOGS / "model_experiments_v2.json")


if __name__ == "__main__":
    main()
