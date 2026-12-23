#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Component ablation for the online visibility/height-layer trajectory planner.

Samples deterministic arcs from the three 60-node cities and compares:
  legacy      : three-branch scalar evaluator (direct/bypass/overtop)
  fast_L0/1/2 : visibility planner, fast analytic profile, max_layers = 0/1/2
  lp_L1       : visibility planner, convexified continuous-height LP + T-2
Records energy, wall time, clearance margin, branch frequencies, fallback
counts and 3D solid-prism clearance validation.  Output:
results/logs/planner_ablation.json
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs.online import OnlineArcOracle, buildings_from_data  # noqa: E402
from aero_gcs.trajectory import validate_polyline_3d_solid  # noqa: E402

CITIES = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
          "sh": "shanghai_lujiazui"}
LOGS = ROOT / "results" / "logs"


def main():
    rng = random.Random(42)
    out = {"configs": {}, "arcs": []}
    configs = [
        ("legacy", "legacy", None),
        ("fast_L0", "visibility_height", dict(profile_mode="fast", max_layers=0, n_segments=40)),
        ("fast_L1", "visibility_height", dict(profile_mode="fast", max_layers=1, n_segments=40)),
        ("fast_L2", "visibility_height", dict(profile_mode="fast", max_layers=2, n_segments=40)),
        ("lp_L1", "visibility_height", dict(profile_mode="lp", max_layers=1, n_segments=40)),
    ]
    for ab, city in CITIES.items():
        data = json.loads((ROOT / "data" / "instances" / f"{city}_60nodes.json").read_text(encoding="utf-8"))
        cust = data["customers"]
        blds = buildings_from_data(data)
        pairs = []
        while len(pairs) < 12:
            i, j = rng.sample(range(1, len(cust)), 2)
            if (i, j) not in pairs:
                pairs.append((i, j))
        for name, mode, kw in configs:
            orc = OnlineArcOracle(cust, blds, use_optimal_speed=True,
                                  planner_mode=mode, planner_kwargs=kw)
            for (i, j) in pairs:
                for q in (0.2, 0.6, 1.0):
                    t0 = time.perf_counter()
                    tr = orc.evaluate_trajectory(i, j, q)
                    dt = time.perf_counter() - t0
                    solid_ok, margin3d = True, None
                    if tr.polyline_3d and orc.oracle is not None:
                        solid_ok, margin3d = validate_polyline_3d_solid(
                            tr.polyline_3d, orc.oracle)
                    out["arcs"].append({
                        "city": ab, "i": i, "j": j, "q_kg": q,
                        "config": name, "branch": tr.branch,
                        "raw_branch": tr.stats.get("raw_branch", tr.branch),
                        "energy_J": float(tr.cost_ub),
                        "lb_J": float(tr.cost_lb),
                        "feasible": bool(tr.feasible),
                        "clearance_margin_m": (float(tr.clearance_margin)
                                               if math.isfinite(float(tr.clearance_margin))
                                               else None),
                        "solid_ok": bool(solid_ok),
                        "solid_margin_m": (float(margin3d)
                                            if margin3d is not None and math.isfinite(float(margin3d))
                                            else None),
                        "time_ms": 1000.0 * dt,
                    })
            st = dict(orc._planner._stats) if getattr(orc, "_planner", None) else {}
            out["configs"].setdefault(name, {})[ab] = {
                "planner_stats": st,
                "mode": mode,
                "kwargs": kw,
            }
            print(f"{ab} {name} done", flush=True)
    # Summary relative to legacy energy/time on the same arc/load triples.
    legacy = {(a["city"], a["i"], a["j"], a["q_kg"]): a
              for a in out["arcs"] if a["config"] == "legacy"}
    summary = {}
    for name, _m, _k in configs:
        rows = [a for a in out["arcs"] if a["config"] == name]
        ratios = [a["energy_J"] / legacy[(a["city"], a["i"], a["j"], a["q_kg"])]["energy_J"]
                  for a in rows if legacy[(a["city"], a["i"], a["j"], a["q_kg"])]["energy_J"] > 0]
        times = [a["time_ms"] for a in rows]
        summary[name] = {
            "n": len(rows),
            "mean_energy_ratio_vs_legacy": round(float(np.mean(ratios)), 4) if ratios else None,
            "min_energy_ratio": round(float(np.min(ratios)), 4) if ratios else None,
            "max_energy_ratio": round(float(np.max(ratios)), 4) if ratios else None,
            "mean_time_ms": round(float(np.mean(times)), 2),
            "median_time_ms": round(float(np.median(times)), 2),
            "fallbacks": int(sum(1 for a in rows if a["branch"].startswith("legacy_fallback"))),
            "infeasible": int(sum(1 for a in rows if not a["feasible"])),
            "solid_violations": int(sum(1 for a in rows if not a["solid_ok"])),
            "branch_counts": {b: sum(1 for a in rows if a["raw_branch"] == b)
                              for b in sorted({a["raw_branch"] for a in rows})},
        }
    out["summary"] = summary
    (LOGS / "planner_ablation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("saved ->", LOGS / "planner_ablation.json")


if __name__ == "__main__":
    main()
