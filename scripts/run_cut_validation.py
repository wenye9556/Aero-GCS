#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic root cut-generation diagnostic (SG60 by default).

This is a validation script, not part of the main anytime campaign.  It builds
the online-planner 21-anchor grid in memory, runs a fixed number of root
column-generation iterations, separates entry-arc and SRI-3 cuts on the frozen
root pool, and records the cut-augmented RMP objective and exact SRI-aware DP
value.  All cuts are valid for integer route selections; the optional cut layer
is default-off in the production solver.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs.cuts import (compute_energy_weights,  # noqa: E402
                           separate_entry_cuts)
from aero_gcs.online import build_online_tensor  # noqa: E402
from aero_gcs.experiments import runner as R  # noqa: E402


def _sri_violations(costs, cols, lam, N):
    support = [(tuple(c["route"]), float(w))
               for c, w in zip(cols, lam) if w > 1e-4]
    cand = sorted({u for route, _ in support for u in route[1:-1]})
    W2 = np.zeros((N + 1, N + 1), dtype=float)
    W3 = {}
    for route, w in support:
        body = list(route[1:-1])
        for a in range(len(body)):
            for b in range(a + 1, len(body)):
                W2[body[a], body[b]] += w
                W2[body[b], body[a]] += w
        if len(body) >= 3:
            for tri in itertools.combinations(sorted(body), 3):
                W3[tri] = W3.get(tri, 0.0) + w
    scored = []
    for tri in itertools.combinations(cand, 3):
        a, b, c = tri
        lhs = W2[a, b] + W2[a, c] + W2[b, c] - 2.0 * W3.get(tri, 0.0)
        if lhs > 1.0 + 1e-4:
            bits = sum(1 << (u - 1) for u in tri)
            scored.append((float(lhs), int(bits)))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="sg", choices=("sg", "sz", "sh"))
    ap.add_argument("--nodes", type=int, default=60, choices=(60,))
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "results" / "logs" /
                                         "cut_generation_validation.json"))
    args = ap.parse_args()
    city_file = R.CITIES[args.city]
    data = json.loads((ROOT / "data" / "instances" /
                       f"{city_file}_{args.nodes}nodes.json").read_text(
                           encoding="utf-8"))
    cust = data["customers"]
    dem_sum = sum(c.get("demand_kg", 0.0) * 1000.0 for c in cust)
    K = R.fleet_k(dem_sum, args.nodes)
    t0 = time.time()
    T = build_online_tensor(cust, data, q_steps=21)
    grid_s = time.time() - t0
    eng = G.BPEngine(T, cust, K=K, dynamic_payload=True,
                     time_budget_s=60.0, seed=42, verbose=False,
                     dp_mode="legacy", dp_grid=126,
                     det_iters=args.iters, record_sites=False)
    cols, seen = [], set()
    for i in range(1, eng.N + 1):
        c = G.make_col(eng.costs, [0, i, 0])
        if c["cost"] <= G.E_MAX_J + 1e-6:
            cols.append(c)
            seen.add(tuple(c["route"]))
    for r in G.greedy_fleet(eng.costs, eng.K, eng.Q, None):
        if tuple(r) not in seen and G.energy_feasible(eng.costs, r):
            cols.append(G.make_col(eng.costs, r))
            seen.add(tuple(r))
    bctx = G.BranchCtx(eng.N)
    t0 = time.time()
    z, cert, cols, pi, sigma, lam = eng._node_cg(
        cols, bctx, time.time() + 600.0, True)
    solve_s = time.time() - t0
    z0, pi0, sig0, lam0, slack0, _, _, _ = G.solve_rmp(
        eng.costs, cols, K)
    w, delta = compute_energy_weights(eng.costs)
    ecuts = separate_entry_cuts(eng.costs, cols, lam0, 1019, G.E_MAX_J,
                                w, set(), max_cuts=8, delta_j=delta)
    sri = _sri_violations(eng.costs, cols, lam0, eng.N)
    out = {
        "protocol": {
            "city": args.city, "nodes": args.nodes, "K": int(K),
            "deterministic_root_cg_iters": int(args.iters),
            "grid_build_s": round(grid_s, 1),
            "root_cg_s": round(solve_s, 1),
            "columns": len(cols),
            "baseline_rmp_kJ": round(z0 / 1e3, 4),
            "baseline_node_farley_kJ": round(eng._node_farley / 1e3, 4),
            "baseline_slack_active": bool(slack0),
        },
        "entry_cut_layer": {
            "violated_cuts_found": len(ecuts),
            "max_beta": int(max((c.beta for c in ecuts), default=0)),
        },
        "sri_cut_layer": {
            "violated_triples": len(sri),
            "top_violation_lhs": round(sri[0][0], 4) if sri else None,
            "top_cut_mask": int(sri[0][1]) if sri else None,
            "cuts_added": 0,
            "cut_augmented_rmp_kJ": None,
            "delta_rmp_kJ": None,
            "sri_pen_kJ": [],
            "mu_exact_cut_kJ": None,
            "mu_relax_cut_kJ": None,
        },
    }
    if sri:
        bits = sri[0][1]
        sris = [bits]
        zc, pic, sigc, lamc, slc, _, spc, eac = G.solve_rmp(
            eng.costs, cols, K, sris=sris)
        eng._cur_sris = sris
        eng._cur_sri_pen = np.asarray(spc, dtype=float)
        eng.pricer.cut_adj = None
        mu_ex, _ = eng.pricer.exact_sri_dp(pic, sigc, bctx, sris, spc,
                                            n_bits=6)
        mu_rel, _ = eng.pricer.exact_ng4_dp(pic, sigc, bctx, n_bits=6)
        out["sri_cut_layer"].update({
            "cuts_added": 1,
            "cut_augmented_rmp_kJ": round(zc / 1e3, 4),
            "delta_rmp_kJ": round((zc - z0) / 1e3, 4),
            "sri_pen_kJ": [round(float(v) / 1e3, 4) for v in spc],
            "mu_exact_cut_kJ": round(mu_ex / 1e3, 4),
            "mu_relax_cut_kJ": round(mu_rel / 1e3, 4),
            "slack_active": bool(slc),
        })
        assert not slc
        assert zc >= z0 - 1e-6
        assert mu_ex >= mu_rel - 1e-4
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
