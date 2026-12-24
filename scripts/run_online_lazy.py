#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run Aero-GCS with the lazy dual-channel online trajectory oracle.

Unlike ``run_single.py`` (which constructs an in-memory ``(n,n,21)`` cost
grid before solving), this entry point gives the branch-and-price engine an
``OnlineArcOracle`` directly.  Arc energies are queried on demand at the
realized suffix load; the lower-bound channel starts from the certified affine
envelope and is tightened lazily by exact oracle samples, while column costs,
battery gates and incumbents use the exact oracle channel.

Example:
    python scripts/run_online_lazy.py --city singapore_marinabay --nodes 10 \
        --budget 60 --profile-mode fast --out results/logs/lazy_sg10.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs.online import build_online_lower_bound_tensor  # noqa: E402
from aero_gcs.experiments.runner import (CERT_POST, KERNEL_SHARE, base_kw,  # noqa: E402
                                         default_budget, load_online_lazy)

CITIES = ("singapore_marinabay", "shenzhen_futian", "shanghai_lujiazui")
AB = {"singapore_marinabay": "sg", "shenzhen_futian": "sz",
      "shanghai_lujiazui": "sh"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Aero-GCS lazy online oracle solver")
    ap.add_argument("--city", required=True, choices=CITIES)
    ap.add_argument("--nodes", type=int, required=True, choices=(10, 60, 90, 120))
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--planner-mode", choices=("height_layers", "visibility_height",
                                               "legacy"), default="height_layers")
    ap.add_argument("--profile-mode", choices=("fast", "lp"), default="fast",
                    help="used only for --planner-mode visibility_height")
    ap.add_argument("--max-layers", type=int, default=1,
                    help="used only for --planner-mode visibility_height")
    ap.add_argument("--n-segments", type=int, default=40,
                    help="used only for --planner-mode visibility_height")
    ap.add_argument("--post", action="store_true",
                    help="run certify_post and mono_kernel post-processors")
    ap.add_argument("--K", type=int, default=0, help="fleet size override (0=formula)")
    ap.add_argument("--warm-knots", type=int, default=5,
                    help="coarse online lower-bound warm cache knots (0=off)")
    ap.add_argument("--grid-procs", type=int, default=0,
                    help="worker processes for warm cache (0=auto)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    budget = args.budget if args.budget is not None else default_budget(args.nodes)
    ab = AB[args.city]
    t0 = time.time()
    if args.planner_mode == "height_layers":
        pkw = dict(profile_mode="lp", candidate_mode="height_layers",
                   lp_top_k=0, n_segments=60)
    elif args.planner_mode == "visibility_height":
        pkw = dict(profile_mode=args.profile_mode,
                   max_layers=args.max_layers,
                   n_segments=args.n_segments)
    else:
        pkw = None
    city, cust, orc, K, data = load_online_lazy(
        ab, args.nodes, planner_mode=args.planner_mode, planner_kwargs=pkw)
    t_load = time.time() - t0
    if args.K > 0:
        K = int(args.K)
    lb_tensor = None
    t_warm = 0.0
    if args.warm_knots > 0:
        t = time.time()
        procs = args.grid_procs if args.grid_procs > 0 else None
        lb_tensor, path_cache = build_online_lower_bound_tensor(
            cust, data, q_steps=21, q_knots=args.warm_knots,
            processes=procs, planner_mode=args.planner_mode,
            planner_kwargs=pkw,
            return_path_cache=True)
        pl = getattr(orc, "_planner", None)
        if pl is not None:
            if getattr(pl, "candidate_mode", "legacy") == "height_layers":
                pl._layer_path_cache.update(path_cache)
            else:
                pl._path_cache.update(path_cache)
        t_warm = time.time() - t
        t_load += t_warm
    print(f"lazy oracle loaded in {t_load:.2f}s "
          f"(warm={t_warm:.2f}s, knots={args.warm_knots}, "
          f"planner={args.planner_mode}, K={K})", flush=True)
    t1 = time.time()
    eng = G.BPEngine(None, cust, K=K, oracle=orc, dynamic_payload=True,
                     lb_tensor=lb_tensor,
                     time_budget_s=budget, seed=args.seed, verbose=False,
                     **base_kw(args.nodes))
    r = eng.solve()
    t_base = time.time() - t1
    if not eng.ub_routes:
        print("no feasible incumbent within budget; increase --budget")
        return
    ub1, lb1 = float(eng.ub), float(r["lb_tree_kJ"]) * 1e3
    lb2, ub2 = lb1, ub1
    t_cert = t_kern = 0.0
    if args.post:
        t = time.time()
        lb2 = eng.certify_post(lb1, ub1, **CERT_POST)
        t_cert = time.time() - t
        t = time.time()
        ub2 = eng.mono_kernel(share=KERNEL_SHARE)
        t_kern = time.time() - t
        assert lb2 >= lb1 - 1e-6 and ub2 <= ub1 + 1e-6
    gap = 100.0 * (ub2 - lb2) / ub2
    # Independent exact replay with the same oracle (no interpolation).
    replay = orc.replay_route(eng.ub_routes[0]) if eng.ub_routes else None
    pstats = dict(orc._planner._stats) if getattr(orc, "_planner", None) else {}
    out = {
        "city": args.city, "nodes": args.nodes, "seed": args.seed,
        "budget_s": budget, "K": K,
        "planner_mode": args.planner_mode, "planner_kwargs": pkw,
        "warm_knots": args.warm_knots,
        "warm_time_s": round(t_warm, 2),
        "ub_kJ": ub2 / 1e3, "lb_kJ": lb2 / 1e3, "gap_pct": gap,
        "base_ub_kJ": ub1 / 1e3, "base_lb_kJ": lb1 / 1e3,
        "times_s": {"load": round(t_load, 2), "base": round(t_base, 2),
                    "cert_post": round(t_cert, 2), "kernel": round(t_kern, 2)},
        "routes": eng.routes_payload(),
        "oracle_stats": {
            "exact_arc_queries": int(getattr(eng.costs, "_exact_arc_queries", 0)),
            "exact_cache_size": len(getattr(eng.costs, "_exact_cache", {})),
            "planner": pstats,
        },
        "replay_first_route": replay,
    }
    print(f"city={args.city} nodes={args.nodes} LB={lb2/1e3:.2f} "
          f"UB={ub2/1e3:.2f} gap={gap:.2f}% "
          f"exact_queries={out['oracle_stats']['exact_arc_queries']}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
