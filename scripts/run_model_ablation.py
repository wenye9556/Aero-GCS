#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Route-level obstacle / height-layer model ablation on the 60-node cities.

Three model arms are compared on identical instances, fleet size, solver,
seed and budget:

  P0_planar              : 2D planar costs with matched pre-release hover
  P1_legacy_3d_branches  : 3D three-branch (direct / overtop / bypass) costs
  P2_visibility_height   : online visibility/height-layer planner (fast L1)

The final canonical table reports P0 and P2 on all three 60-node cities and
includes P1 route-level results for SG60/SZ60 as auxiliary evidence; the
108-query arc ablation in planner_ablation.json covers P1 on all three cities.

Every returned route sequence is replayed through one common online 3D
visibility-height oracle, so the reported operational energy and battery
violations are independent of the cost model used to optimize the route.

Usage (single city; writes a partial JSON used for assembly):
  python scripts/run_model_ablation.py --city sg --nodes 60 --budget 500 \
      --grid-procs 4 --out results/logs/model_ablation_sg.json

The canonical final artifact is results/logs/innovation_model_ablation.json;
pass --assemble to merge three per-city partials, or run all cities sequentially
with --city all --out results/logs/innovation_model_ablation.json (slower).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs.online import OnlineArcOracle, buildings_from_data  # noqa: E402
from aero_gcs.experiments import runner as E  # noqa: E402

CITIES = ("sg", "sz", "sh")
CITY_FILE = E.CITIES


def _common_oracle(cust, data):
    return OnlineArcOracle(
        cust, buildings_from_data(data), use_optimal_speed=True,
        planner_mode="visibility_height",
        planner_kwargs=dict(profile_mode="fast", max_layers=1,
                            n_segments=40))


def _replay(oracle, routes, budget_E=360000.0):
    hover = 0.0
    flight = 0.0
    route_costs = []
    max_E = 0.0
    over = 0
    branches = {}
    for seq in routes:
        rp = oracle.replay_route(seq)
        hover += rp["hover_J"]
        flight += sum(rp["flight_J"].values())
        e = float(rp["total_J"])
        route_costs.append(e)
        max_E = max(max_E, e)
        if e > budget_E + 1e-6:
            over += 1
        for br, val in rp["flight_J"].items():
            branches[br] = branches.get(br, 0.0) + float(val)
    total = hover + flight
    return {
        "replay_3d_kJ": round(total / 1e3, 3),
        "replay_hover_kJ": round(hover / 1e3, 3),
        "replay_flight_kJ": round(flight / 1e3, 3),
        "replay_flight_by_branch_kJ": {k: round(v / 1e3, 3)
                                      for k, v in sorted(branches.items())},
        "routes_n": len(routes),
        "battery_violations_3d": int(over),
        "max_route_3d_kJ": round(max_E / 1e3, 3),
        "route_costs_3d_kJ": [round(x / 1e3, 3) for x in route_costs],
    }


def run_legacy_city(ab, nodes, budget, grid_procs, seed=42):
    t0 = time.time()
    city, cust, T, K = E.load_instance(
        ab, nodes, processes=grid_procs, planner_mode="legacy",
        planner_kwargs=None)
    grid_s = time.time() - t0
    print(f"legacy grid {ab}_{nodes} built in {grid_s:.1f}s; solving", flush=True)
    data = json.loads((E.GIS / f"{city}_{nodes}nodes.json").read_text(
        encoding="utf-8"))
    arms, eng, times, routes_m1 = E.solve_leg(
        ab, nodes, budget, seed=seed, tensor=T, tag="legacy_model")
    routes_m4 = [r["sequence"] for r in eng.routes_payload()]
    oracle = _common_oracle(cust, data)
    rep = _replay(oracle, routes_m4)
    legacy = {
        "model": "3D three-branch scalar evaluator (direct/overtop/bypass)",
        "model_self_arms": arms,
        "times": times,
        "grid_build_s": round(grid_s, 1),
        "routes_M4": routes_m4,
        **rep,
    }
    return legacy, cust, data


def build_p0_p2(ab, nodes, oracle):
    cell = f"{ab}_{nodes}"
    p5 = json.loads((E.LOGS / "p5_lambda2_channels.json").read_text(
        encoding="utf-8"))[cell]
    p0_routes = [r["sequence"] for r in p5["routes"]]
    p0 = {
        "model": "2D planar with matched pre-release hover (obstacle-blind)",
        "model_self_ub_kJ": float(p5["S1_planar_kJ"]),
        "published_3d_replay_kJ": float(p5["S2_replay_kJ"]),
        "routes_M4": p0_routes,
        **_replay(oracle, p0_routes),
    }
    ab4 = json.loads((E.LOGS / "ablation4_post.json").read_text(
        encoding="utf-8"))[cell]
    p2_routes = [r["sequence"] for r in ab4["routes_M4"]]
    p2 = {
        "model": "online visibility/height-layer planner (fast, L1)",
        "model_self_arms": ab4["arms"],
        "times": ab4["times"],
        "routes_M4": p2_routes,
        **_replay(oracle, p2_routes),
    }
    return p0, p2


def run_city(ab, nodes, budget, grid_procs):
    t0 = time.time()
    legacy, cust, data = run_legacy_city(ab, nodes, budget, grid_procs)
    oracle = _common_oracle(cust, data)
    p0, p2 = build_p0_p2(ab, nodes, oracle)
    out = {
        "city": ab, "nodes": int(nodes),
        "K": int(E.fleet_k(sum(c.get("demand_kg", 0.0) * 1000.0
                               for c in cust), nodes)),
        "budget_s": float(budget), "seed": 42,
        "wall_s": round(time.time() - t0, 1),
        "arms": {"P0_planar": p0, "P1_legacy_3d_branches": legacy,
                 "P2_visibility_height": p2},
    }
    print(f"model ablation {ab}_{nodes} done in {time.time()-t0:.0f}s",
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="all", choices=list(CITIES) + ["all"])
    ap.add_argument("--nodes", type=int, default=60, choices=(60,))
    ap.add_argument("--budget", type=float, default=500.0)
    ap.add_argument("--grid-procs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "logs" /
                                         "innovation_model_ablation.json"))
    ap.add_argument("--assemble", action="store_true",
                    help="merge results/logs/model_ablation_{sg,sz,sh}.json")
    a = ap.parse_args()
    out = Path(a.out)
    if a.assemble:
        cells = {}
        for ab in CITIES:
            p = E.LOGS / f"model_ablation_{ab}.json"
            if p.exists():
                cells[f"{ab}_{a.nodes}"] = json.loads(
                    p.read_text(encoding="utf-8"))
            else:
                city, cust, orc, data = E.load_oracle(ab, a.nodes)
                p0, p2 = build_p0_p2(ab, a.nodes, orc)
                cells[f"{ab}_{a.nodes}"] = {
                    "city": ab, "nodes": int(a.nodes),
                    "K": int(E.fleet_k(sum(c.get("demand_kg", 0.0) * 1000.0
                                           for c in cust), a.nodes)),
                    "budget_s": float(a.budget), "seed": 42,
                    "arms": {"P0_planar": p0,
                             "P2_visibility_height": p2},
                }
        payload = {
            "protocol": {
                "kind": "route-level obstacle / height-layer model ablation",
                "nodes": a.nodes, "budget_s": a.budget, "seed": 42,
                "arms": ["P0_planar", "P2_visibility_height"],
                "auxiliary_arm": "P1_legacy_3d_branches route-level available "
                                 "for SG60/SZ60; arc-level legacy ablation covers "
                                 "all three cities in planner_ablation.json",
                "replay_oracle": "common online visibility/height-layer planner "
                                 "(fast L1), independent of arm used to optimize",
            },
            "cells": cells,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + chr(10),
                       encoding="utf-8")
        print("assembled ->", out)
        return
    if a.city == "all":
        cells = {}
        for ab in CITIES:
            cells[f"{ab}_{a.nodes}"] = run_city(ab, a.nodes, a.budget,
                                                a.grid_procs)
        payload = {
            "protocol": {
                "kind": "route-level obstacle / height-layer model ablation",
                "nodes": a.nodes, "budget_s": a.budget, "seed": 42,
                "arms": ["P0_planar", "P1_legacy_3d_branches",
                         "P2_visibility_height"],
                "replay_oracle": "common online visibility/height-layer planner "
                                 "(fast L1), independent of arm used to optimize",
            },
            "cells": cells,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print("saved ->", out)
    else:
        cell = run_city(a.city, a.nodes, a.budget, a.grid_procs)
        out.write_text(json.dumps(cell, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print("saved partial ->", out)


if __name__ == "__main__":
    main()
