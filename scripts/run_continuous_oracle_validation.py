#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the height-layered continuous 3D trajectory oracle and certificate.

Outputs ``results/logs/continuous_oracle_validation.json`` with:

* the deterministic 108-query 60-node arc sample: old planner energy (from
  ``planner_ablation.json``), height-layer planner energy, old
  obstacle-cut lower bound, CVB+ lower bound (all-local threshold +
  inward bevel + split terminal-vertical LP), validity, and runtime;
* the three 10-customer instances: energies of the old exact-optimal route
  sequences re-evaluated under the height-layer oracle, the old universal bound, and
  the route sum of the CVB+ arc lower bounds along the realized loads.

All returned trajectories are validated by the planner at clearance-profile
breakpoints and against solid prisms; the certified lower bounds are checked
to satisfy ``LB <= feasible trajectory energy`` on every row.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import physics as M  # noqa: E402
from aero_gcs.certified_bounds import certified_arc_lb  # noqa: E402
from aero_gcs.constants import ENV_CONSTANTS  # noqa: E402
from aero_gcs.online import (OnlineArcOracle, _clean_buildings,  # noqa: E402
                             buildings_from_data)
from aero_gcs.trajectory import VisibilityHeightPlanner  # noqa: E402

LOGS = ROOT / "results" / "logs"
CITY_FILE = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
             "sh": "shanghai_lujiazui"}


def _arc_sample():
    plan = json.loads((LOGS / "planner_ablation.json").read_text(encoding="utf-8"))
    old = {}
    for row in plan["arcs"]:
        if row.get("config") != "legacy":
            continue
        key = (row["city"], int(row["i"]), int(row["j"]), float(row["q_kg"]))
        old[key] = min(old.get(key, math.inf), float(row["energy_J"]))
    cut = json.loads((LOGS / "obstacle_cut_ablation.json").read_text(
        encoding="utf-8"))
    cut_lb = {}
    for cab, cell in cut["arc_level_60node"]["cells"].items():
        for row in cell["rows"]:
            cut_lb[(cab, int(row["i"]), int(row["j"]), float(row["q_kg"]))] = \
                float(row["obstacle_cut_lb_J"])
    rows = []
    for cab, city in CITY_FILE.items():
        data = json.loads((ROOT / "data" / "instances" /
                           f"{city}_60nodes.json").read_text(encoding="utf-8"))
        orc = M.TangentOracle3D(_clean_buildings(data))
        pl = VisibilityHeightPlanner(
            orc, n_segments=60, profile_mode="lp",
            candidate_mode="height_layers", lp_top_k=0)
        pl_tg = VisibilityHeightPlanner(
            orc, n_segments=60, profile_mode="lp",
            candidate_mode="height_layers", lp_top_k=0,
            tangent_candidates=True, tangent_max_caps=None)
        pos = {int(c["id"]): tuple(c["pos"]) for c in data["customers"]}
        for key in sorted(k for k in old if k[0] == cab):
            _, i, j, q = key
            p1, p2 = pos[i], pos[j]
            t0 = time.time()
            tr = pl.plan(p1, p2, q, cache_key=(i, j))
            tr_tg = pl_tg.plan(p1, p2, q, cache_key=(i, j))
            W = min(float(ENV_CONSTANTS["W_max"]),
                    float(ENV_CONSTANTS["W_min"]) + q *
                    float(ENV_CONSTANTS["g"]))
            t_plan = time.time() - t0
            t1 = time.time()
            cert = certified_arc_lb(orc, p1, p2, W, detail=True,
                                    max_buildings=24, corridor_pad=140.0)
            t_cert = time.time() - t1
            lb = float(cert["lb"])
            ub = float(tr.cost_ub)
            ub_tg = float(tr_tg.cost_ub)
            rows.append({
                "city": cab, "i": i, "j": j, "q_kg": q,
                "old_min_planner_J": round(old[key], 3),
                "new_planner_J": round(ub, 3),
                "energy_reduction_pct": round(
                    100.0 * (old[key] - ub) / old[key], 4) if old[key] > 0 else 0.0,
                "old_cut_lb_J": round(cut_lb[key], 3),
                "new_certified_lb_J": round(lb, 3),
                "certified_gap_pct": round(
                    100.0 * (ub - lb) / ub, 4) if ub > 0 else 0.0,
                "hlco_tg_planner_J": round(ub_tg, 3),
                "cvb_plus_lb_J": round(lb, 3),
                "global_gap_pct": round(
                    100.0 * (ub_tg - lb) / ub_tg, 4) if ub_tg > 0 else 0.0,
                "valid": bool(lb <= ub + 1e-3 and math.isfinite(lb)),
                "global_valid": bool(lb <= ub_tg + 1e-3 and
                                     math.isfinite(lb)),
                "feasible": bool(tr.feasible and tr_tg.feasible),
                "branch": tr.branch,
                "layer_cap": tr.stats.get("layer_cap"),
                "clearance_margin_m": round(float(tr.clearance_margin), 9),
                "v_start_m": round(float(cert["v_start"]), 3),
                "v_end_m": round(float(cert["v_end"]), 3),
                "plan_time_s": round(t_plan, 4),
                "cert_time_s": round(t_cert, 4),
            })
        print("sample", cab, "done", flush=True)
    return rows


def _route_replay():
    out = {}
    for cab, city in CITY_FILE.items():
        data = json.loads((ROOT / "data" / "instances" /
                           f"{city}_10nodes.json").read_text(encoding="utf-8"))
        ver = json.loads((LOGS / f"verify_online_{cab}10.json").read_text(
            encoding="utf-8"))
        routes = ver["exact_routes"]
        cust = data["customers"]
        orc = OnlineArcOracle(
            cust, buildings_from_data(data), planner_mode="height_layers",
            planner_kwargs=dict(profile_mode="lp",
                                candidate_mode="height_layers",
                                lp_top_k=0, n_segments=60,
                                tangent_candidates=True,
                                tangent_max_caps=None))
        t0 = time.time()
        total = 0.0
        lb_total = 0.0
        legs = []
        dem = {int(c["id"]): float(c.get("demand_kg", 0.0)) for c in cust}
        svc = {int(c["id"]): float(c.get("service_time_s", 0.0)) for c in cust}
        pos = {int(c["id"]): tuple(c["pos"]) for c in cust}
        for route in routes:
            load = sum(dem[int(v)] for v in route[1:-1])
            for t in range(len(route) - 1):
                u, v = int(route[t]), int(route[t + 1])
                q = min(float(ENV_CONSTANTS["Q_max"]), max(0.0, load))
                W = ENV_CONSTANTS["W_min"] + q * ENV_CONSTANTS["g"]
                traj = orc.evaluate_trajectory(u, v, q)
                if not bool(getattr(traj, "feasible", False)):
                    raise RuntimeError(f"infeasible HLCO-TG replay on {u}->{v}")
                e = float(traj.cost_ub)
                if v != 0:
                    e += float(M.compute_bemt_power(0.0, 0.0, W)) * orc.svc[v]
                total += e
                lb = certified_arc_lb(orc.oracle, pos[u], pos[v], min(W, 30.0),
                                      max_buildings=24, corridor_pad=140.0)
                if v != 0:
                    lb += M.hover_slice_lower_bound(min(W, 30.0)) * svc[v]
                lb_total += lb
                legs.append({"u": u, "v": v, "q_kg": q, "energy_J": round(e, 3),
                             "certified_lb_J": round(lb, 3)})
                if v != 0:
                    load -= dem[v]
        exact_opt = float(ver["exact_opt_J"])
        univ_path = LOGS / "universal_lb_validation.json"
        old_univ = None
        cvb_grid = None
        if univ_path.exists():
            univ = json.loads(univ_path.read_text(encoding="utf-8"))
            old_univ = float(univ[cab]["universal_lb_kJ"]) * 1e3
            cvb_grid = univ[cab].get("cvb_lb_kJ")
        else:
            prev_path = LOGS / "continuous_oracle_validation.json"
            if prev_path.exists():
                prev = json.loads(prev_path.read_text(encoding="utf-8"))
                pr = prev.get("summary", {}).get("route_replay", {}).get(cab, {})
                old_univ = pr.get("old_universal_cut_lb_J")
                cvb_grid = pr.get("cvb_grid_lb_kJ")
            if old_univ is None:
                raise RuntimeError(
                    "missing historical universal_lb_validation.json and no "
                    "preserved old_universal_cut_lb_J in continuous_oracle_validation.json")
        out[cab] = {
            "planner_exact_opt_J": round(exact_opt, 3),
            "exact_routes_replay_J": round(total, 3),
            "replay_minus_opt_J": round(total - exact_opt, 3),
            "old_universal_cut_lb_J": (round(float(old_univ), 3)
                                       if old_univ is not None else None),
            "route_certified_lb_J": round(lb_total, 3),
            "route_bracket_gap_pct": round(
                100.0 * (total - lb_total) / total, 4) if total > 0 else 0.0,
            "certified_lb_le_exact_route": bool(lb_total <= total + 1e-2),
            "old_universal_le_exact": (bool(float(old_univ) <= total + 1e-2)
                                       if old_univ is not None else None),
            "cvb_grid_lb_kJ": (round(float(cvb_grid), 3)
                               if cvb_grid is not None else None),
            "cvb_grid_gap_to_route_pct": (
                round(100.0 * (total - float(cvb_grid) * 1e3) / total, 4)
                if cvb_grid is not None else None),
            "cvb_grid_le_exact": (bool(float(cvb_grid) * 1e3 <= total + 1.0)
                                  if cvb_grid is not None else None),
            "time_s": round(time.time() - t0, 2),
            "legs": legs,
        }
        print("route", cab, "done",
              out[cab]["exact_routes_replay_J"] / 1e3,
              "LB", out[cab]["route_certified_lb_J"] / 1e3,
              flush=True)
    return out


def main():
    t0 = time.time()
    rows = _arc_sample()
    routes = _route_replay()
    import numpy as np
    red = np.asarray([r["energy_reduction_pct"] for r in rows], dtype=float)
    gap = np.asarray([r["certified_gap_pct"] for r in rows], dtype=float)
    old_gap = np.asarray([
        100.0 * (r["new_planner_J"] - r["old_cut_lb_J"]) / r["new_planner_J"]
        for r in rows], dtype=float)
    gap_tg = np.asarray([r["global_gap_pct"] for r in rows], dtype=float)
    red_tg = np.asarray([
        100.0 * (r["new_planner_J"] - r["hlco_tg_planner_J"]) /
        r["new_planner_J"] for r in rows], dtype=float)
    summary = {
        "arc_queries": len(rows),
        "valid_bounds": int(sum(r["valid"] for r in rows)),
        "valid_global_bounds": int(sum(r["global_valid"] for r in rows)),
        "feasible_trajectories": int(sum(r["feasible"] for r in rows)),
        "mean_global_gap_pct": round(float(gap_tg.mean()), 4),
        "median_global_gap_pct": round(float(np.median(gap_tg)), 4),
        "max_global_gap_pct": round(float(gap_tg.max()), 4),
        "mean_hlco_tg_energy_reduction_pct": round(float(red_tg.mean()), 4),
        "mean_energy_reduction_pct": round(float(red.mean()), 3),
        "median_energy_reduction_pct": round(float(np.median(red)), 3),
        "max_energy_reduction_pct": round(float(red.max()), 3),
        "queries_improved_gt_1pct": int(np.sum(red > 1.0)),
        "mean_certified_gap_pct": round(float(gap.mean()), 3),
        "median_certified_gap_pct": round(float(np.median(gap)), 3),
        "max_certified_gap_pct": round(float(gap.max()), 3),
        "mean_old_cut_gap_pct": round(float(old_gap.mean()), 3),
        "max_old_cut_gap_pct": round(float(old_gap.max()), 3),
        "mean_plan_time_s": round(float(np.mean([r["plan_time_s"] for r in rows])), 4),
        "mean_cert_time_s": round(float(np.mean([r["cert_time_s"] for r in rows])), 4),
        "route_replay": routes,
        "total_wall_time_s": round(time.time() - t0, 1),
    }
    out = {"protocol": {
        "planner": "height_layers candidate mode + PAVA exact height profile, "
                   "lp_top_k=0 (all candidates), 60 segments",
        "certificate": "CVB+ (all-local height threshold + inward bevel inner "
                       "sets + pitch-aware split LP + pure-vertical decomposition "
                       "+ endpoint clearance-window cuts), max_buildings=24, "
                       "corridor_pad=140 m; HLCO-TG all-layer tangent augmentation with host-exit detour candidates",
        "arc_sample": "same 108 deterministic 60-node queries as planner_ablation.json",
    }, "summary": summary, "arcs": rows}
    (LOGS / "continuous_oracle_validation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:3500], flush=True)
    assert summary["valid_bounds"] == len(rows)
    assert summary["valid_global_bounds"] == len(rows)
    assert summary["feasible_trajectories"] == len(rows)
    assert all(v["certified_lb_le_exact_route"] and
               v["old_universal_le_exact"] is not False
               for v in routes.values())
    assert all(v["cvb_grid_le_exact"] is not False for v in routes.values())


if __name__ == "__main__":
    main()
