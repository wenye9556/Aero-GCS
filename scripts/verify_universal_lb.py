#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate universal continuous-path lower bounds on the 10-node instances.

Two universally admissible arc-cost grids are compared against the independently
enumerated exact optimum of the declared online-planner model:

* ``base``: path-independent certified affine BEMT envelope (no obstacle detour);
* ``obstacle``: obstacle-disjunctive branch-cut LP over the certified 20-plane
  envelope (valid for every continuous trajectory).

The engine is a valid relaxation on each grid, so its Farley lower bound must
not exceed the independently enumerated exact optimum.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs.online import (build_lower_bound_grid,
                             build_obstacle_lower_bound_grid)  # noqa: E402
from aero_gcs.experiments import runner as R  # noqa: E402

CITIES = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
          "sh": "shanghai_lujiazui"}


def _solve_grid(T, cust, K=2):
    eng = G.BPEngine(T, cust, K=K, dynamic_payload=True, time_budget_s=10.0,
                     seed=42, verbose=False, **R.base_kw(10))
    r = eng.solve()
    return float(r["lb_tree_kJ"])


def main():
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
        lb_base = _solve_grid(build_lower_bound_grid(cust, q_steps=21), cust)
        lb_obs = _solve_grid(build_obstacle_lower_bound_grid(cust, data,
                                                              q_steps=21), cust)
        out[ab] = {
            "base_affine_lb_kJ": round(lb_base, 3),
            "universal_lb_kJ": round(lb_obs, 3),
            "opt_exact_kJ": round(opt, 3),
            "lb_le_exact": bool(lb_obs <= opt + 1e-6),
            "base_lb_le_exact": bool(lb_base <= opt + 1e-6),
            "obstacle_cut_gain_kJ": round(lb_obs - lb_base, 3),
            "gap_to_exact_pct": round(100.0 * (opt - lb_obs) / opt, 3),
            "base_gap_to_exact_pct": round(100.0 * (opt - lb_base) / opt, 3),
        }
        print(ab, out[ab], flush=True)
    (ROOT / "results" / "logs" / "universal_lb_validation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert all(v["lb_le_exact"] and v["base_lb_le_exact"]
               for v in out.values())


if __name__ == "__main__":
    main()
