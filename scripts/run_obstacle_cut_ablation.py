#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Obstacle-cut lower-bound ablation at arc level and 10-node route level.

Arc-level: uses the deterministic 108 arc/load sample from
``results/logs/planner_ablation.json`` and compares the W-adaptive
interval-certified obstacle-blind affine lower bound against the
obstacle-disjunctive plus height-threshold branch-cut lower bound.  Every
returned cut bound is checked to be no greater than the lowest planner flight
energy observed on the same query (a feasible trajectory upper bound).

Route-level: preserves the 10-node exact-optimum validation block from the
canonical ``results/logs/obstacle_cut_ablation.json`` (or from the historical
``universal_lb_validation.json`` when that legacy file is present).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import physics as M  # noqa: E402
from aero_gcs.constants import ENV_CONSTANTS  # noqa: E402
from aero_gcs.online import _clean_buildings  # noqa: E402

LOGS = ROOT / "results" / "logs"
CITY_FILE = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
             "sh": "shanghai_lujiazui"}


def main():
    plan = json.loads((LOGS / "planner_ablation.json").read_text(
        encoding="utf-8"))
    # preserve the exact sampled (city, i, j, q) queries and the lowest
    # observed feasible planner flight energy over all planner configs.
    queries = {}
    for a in plan["arcs"]:
        key = (a["city"], int(a["i"]), int(a["j"]), float(a["q_kg"]))
        q = queries.setdefault(key, {"min_energy_J": math.inf,
                                     "energy_by_config": {}})
        e = float(a["energy_J"])
        q["min_energy_J"] = min(q["min_energy_J"], e)
        q["energy_by_config"][a["config"]] = e
    oracles = {}
    cells = {}
    all_gains = []
    all_pcts = []
    valid = 0
    for ab, city in CITY_FILE.items():
        data = json.loads((ROOT / "data" / "instances" /
                           f"{city}_60nodes.json").read_text(
                               encoding="utf-8"))
        orc = M.TangentOracle3D(_clean_buildings(data))
        oracles[ab] = orc
        pos = {int(c["id"]): tuple(c["pos"]) for c in data["customers"]}
        rows = []
        for (cab, i, j, qkg), meta in sorted(queries.items()):
            if cab != ab:
                continue
            p1, p2 = pos[i], pos[j]
            W = min(float(ENV_CONSTANTS["W_max"]),
                    float(ENV_CONSTANTS["W_min"]) + qkg *
                    float(ENV_CONSTANTS["g"]))
            d_xy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            dz = p2[2] - p1[2]
            base = float(M.universal_arc_lb_base(d_xy, dz, W))
            cut = float(orc.obstacle_branch_lb(p1, p2, W))
            ublk = orc._universal_blockers(p1, p2)
            blocked = len(ublk) > 0
            hmax = max((float(orc.b[k]["h"]) for k in ublk), default=0.0)
            ok = bool(cut <= meta["min_energy_J"] + 1e-3 and
                      cut >= base - 1e-6 and math.isfinite(cut))
            if ok:
                valid += 1
            gain = cut - base
            pct = 100.0 * gain / base if base > 1e-9 else 0.0
            all_gains.append(gain)
            all_pcts.append(pct)
            rows.append({
                "i": i, "j": j, "q_kg": qkg,
                "blocked": bool(blocked), "n_blockers": len(ublk),
                "max_blocker_roof_m": round(hmax, 2),
                "affine_lb_J": round(base, 3),
                "obstacle_cut_lb_J": round(cut, 3),
                "gain_J": round(gain, 3),
                "gain_pct": round(pct, 4),
                "min_planner_energy_J": round(meta["min_energy_J"], 3),
                "valid": ok,
            })
        cells[ab] = {
            "n_queries": len(rows),
            "n_blocked": int(sum(r["blocked"] for r in rows)),
            "mean_gain_J": round(float(np.mean([r["gain_J"] for r in rows])), 3),
            "max_gain_J": round(float(np.max([r["gain_J"] for r in rows])), 3),
            "mean_gain_pct": round(float(np.mean([r["gain_pct"] for r in rows])), 4),
            "max_gain_pct": round(float(np.max([r["gain_pct"] for r in rows])), 4),
            "n_improved": int(sum(r["gain_J"] > 1e-3 for r in rows)),
            "n_valid": int(sum(r["valid"] for r in rows)),
            "rows": rows,
        }
    univ_path = LOGS / "universal_lb_validation.json"
    if univ_path.exists():
        route_level = json.loads(univ_path.read_text(encoding="utf-8"))
    else:
        prev_path = LOGS / "obstacle_cut_ablation.json"
        if not prev_path.exists():
            raise RuntimeError("missing route-level validation block: provide "
                               "universal_lb_validation.json or an existing obstacle_cut_ablation.json")
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        route_level = prev.get("route_level_10node")
        if route_level is None:
            raise RuntimeError("existing obstacle_cut_ablation.json has no route_level_10node block")
    out = {
        "protocol": {
            "kind": "obstacle-disjunctive branch-cut lower-bound ablation",
            "arc_queries": len(all_gains),
            "planner_reference": "same 108 deterministic 60-node arc/load "
                                 "queries as planner_ablation.json",
            "validity_rule": "affine_lb <= obstacle_cut_lb <= min observed "
                             "planner flight energy",
        },
        "route_level_10node": route_level,
        "arc_level_60node": {
            "summary": {
                "n_queries": len(all_gains),
                "mean_gain_J": round(float(np.mean(all_gains)), 3),
                "max_gain_J": round(float(np.max(all_gains)), 3),
                "mean_gain_pct": round(float(np.mean(all_pcts)), 4),
                "max_gain_pct": round(float(np.max(all_pcts)), 4),
                "n_improved": int(sum(g > 1e-3 for g in all_gains)),
                "n_valid": int(valid),
            },
            "cells": cells,
        },
    }
    (LOGS / "obstacle_cut_ablation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items()
                      if k != "route_level_10node"}, ensure_ascii=False,
                     indent=2)[:2500])
    assert valid == len(all_gains)


if __name__ == "__main__":
    main()
