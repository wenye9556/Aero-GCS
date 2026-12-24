#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate universal continuous-path lower bounds on the 10-node instances.

Three universally admissible arc-cost grids are compared against the independently
enumerated exact optimum of the declared online-planner model:

* ``base``: path-independent W-adaptive interval-certified affine BEMT envelope;
* ``obstacle``: obstacle-disjunctive plus height-threshold branch-cut LP over
  the same W-adaptive envelope with inner footprints (valid for every
  continuous trajectory);
* ``cvb``: the strengthened continuous-path valid bound (all-local
  height-threshold disjunction + inward-bevel inner footprints + conservative
  fast geodesic + split branch LP with mandatory terminal vertical maneuvers).

The engine is a valid relaxation on each grid, so its Farley lower bound must
not exceed the independently enumerated exact optimum.  Floor-anchor
interpolation is enabled because the lower-bound table is only guaranteed at
the anchors; linear interpolation of lower bounds is not itself admissible.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs import physics as M  # noqa: E402
from aero_gcs.certified_bounds import certified_arc_lb  # noqa: E402
from aero_gcs.constants import ENV_CONSTANTS  # noqa: E402
from aero_gcs.online import (Q_MAX_KG, build_lower_bound_grid,
                             build_obstacle_lower_bound_grid,
                             _clean_buildings)  # noqa: E402
from aero_gcs.experiments import runner as R  # noqa: E402

CITIES = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
          "sh": "shanghai_lujiazui"}


def _solve_grid(T, cust, K=2):
    eng = G.BPEngine(T, cust, K=K, dynamic_payload=True, time_budget_s=10.0,
                     seed=42, verbose=False, **R.base_kw(10))
    eng.costs.floor_interp = True
    r = eng.solve()
    return float(r["lb_tree_kJ"])


def _certified_grid(cust, data, q_steps=21):
    """Pointwise CVB lower-bound grid with exact hover at each anchor."""
    n = len(cust)
    pos = [tuple(c["pos"]) for c in cust]
    svc = [float(c.get("service_time_s", 0.0)) for c in cust]
    orc = M.TangentOracle3D(_clean_buildings(data))
    q_grid = np.linspace(0.0, float(Q_MAX_KG), int(q_steps))
    T = np.zeros((n, n, len(q_grid)), dtype=float)
    w_min = float(ENV_CONSTANTS["W_min"])
    w_max = float(ENV_CONSTANTS["W_max"])
    g = float(ENV_CONSTANTS["g"])
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for qi, qkg in enumerate(q_grid):
                W = min(w_max, w_min + float(qkg) * g)
                e = float(certified_arc_lb(orc, pos[i], pos[j], W,
                                           max_buildings=24,
                                           corridor_pad=140.0))
                if j != 0:
                    e += float(M.hover_slice_lower_bound(W)) * svc[j]
                T[i, j, qi] = max(0.0, e)
            # Conservative nondecreasing minorant: a suffix minimum can only
            # decrease entries, so every anchor remains a valid lower bound.
            T[i, j, :] = np.minimum.accumulate(T[i, j, ::-1])[::-1]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-legacy", action="store_true",
                    help="reuse the physics/geometry-only base and obstacle-cut "
                         "bounds from the existing JSON (they do not depend on "
                         "the oracle model) and only compute the new CVB grid")
    args = ap.parse_args()
    path = ROOT / "results" / "logs" / "universal_lb_validation.json"
    prev = {}
    if args.reuse_legacy and path.exists():
        prev = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for ab, city in CITIES.items():
        exact = json.loads(
            (ROOT / "results" / "logs" / f"verify_online_{ab}10.json").read_text(
                encoding="utf-8"))
        data = json.loads(
            (ROOT / "data" / "instances" / f"{city}_10nodes.json").read_text(
                encoding="utf-8"))
        cust = data["customers"]
        opt = float(exact["exact_opt_J"]) / 1e3
        if args.reuse_legacy and ab in prev:
            lb_base = float(prev[ab]["base_affine_lb_kJ"])
            lb_obs = float(prev[ab]["universal_lb_kJ"])
        else:
            lb_base = _solve_grid(build_lower_bound_grid(cust, q_steps=21), cust)
            lb_obs = _solve_grid(build_obstacle_lower_bound_grid(cust, data,
                                                                  q_steps=21), cust)
        lb_cvb = _solve_grid(_certified_grid(cust, data, q_steps=21), cust)
        out[ab] = {
            "base_affine_lb_kJ": round(lb_base, 3),
            "universal_lb_kJ": round(lb_obs, 3),
            "cvb_lb_kJ": round(lb_cvb, 3),
            "opt_exact_kJ": round(opt, 3),
            "lb_le_exact": bool(lb_obs <= opt + 1e-6),
            "base_lb_le_exact": bool(lb_base <= opt + 1e-6),
            "cvb_lb_le_exact": bool(lb_cvb <= opt + 1e-6),
            "obstacle_cut_gain_kJ": round(lb_obs - lb_base, 3),
            "cvb_gain_over_obstacle_kJ": round(lb_cvb - lb_obs, 3),
            "gap_to_exact_pct": round(100.0 * (opt - lb_obs) / opt, 3),
            "base_gap_to_exact_pct": round(100.0 * (opt - lb_base) / opt, 3),
            "cvb_gap_to_exact_pct": round(100.0 * (opt - lb_cvb) / opt, 3),
        }
        print(ab, out[ab], flush=True)
    path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert all(v["lb_le_exact"] and v["base_lb_le_exact"]
               and v["cvb_lb_le_exact"] for v in out.values())


if __name__ == "__main__":
    main()
