#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent exact verification for the online trajectory-oracle model.

Enumerates all energy-feasible elementary routes of a 10-customer instance
with a reverse Held--Karp subset DP whose arc costs are queried directly from
the online trajectory oracle at the exact realized suffix load (no stored
cost grid, no interpolation, no dominance).  Then solves the exact set
partitioning problem for ``<= K`` routes.

Example:
    PYTHONPATH=src python scripts/verify_online_small.py \
        --city singapore_marinabay --nodes 10 --K 2 --budget 20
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

import numpy as np  # noqa: E402

from aero_gcs import engine as G  # noqa: E402
from aero_gcs import physics as M  # noqa: E402
from aero_gcs.online import OnlineArcOracle, buildings_from_data  # noqa: E402

CITIES = ("singapore_marinabay", "shenzhen_futian", "shanghai_lujiazui")


def bit_positions(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def solve_exact_oracle(orc, cust, K, Q_g=1019, E_max=360000.0):
    N = len(cust) - 1
    NS = 1 << N
    dem = [0] * (N + 1)
    for c in cust:
        dem[int(c["id"])] = int(round(c.get("demand_kg", 0.0) * 1000.0))
    d = [dem[i + 1] for i in range(N)]
    D = [0] * NS
    for mask in range(1, NS):
        b = mask & -mask
        i = b.bit_length() - 1
        D[mask] = D[mask ^ b] + d[i]

    cache = {}

    def arc_cost(u, v, load_g):
        key = (int(u), int(v), int(load_g))
        hit = cache.get(key)
        if hit is None:
            hit = float(orc.arc_energy_q(int(u), int(v), load_g / 1000.0))
            cache[key] = hit
        return hit

    INF = math.inf
    g = [[INF] * N for _ in range(NS)]
    nxt = [[-1] * N for _ in range(NS)]
    for mask in range(1, NS):
        for v in bit_positions(mask):
            bv = 1 << v
            if mask == bv:
                g[mask][v] = arc_cost(v + 1, 0, 0)
            else:
                prev = mask ^ bv
                load = D[mask] - d[v]
                best = INF
                bi = -1
                for w in bit_positions(prev):
                    val = arc_cost(v + 1, w + 1, load) + g[prev][w]
                    if val < best:
                        best, bi = val, w
                g[mask][v] = best
                nxt[mask][v] = bi
    route_cost = [INF] * NS
    route_first = [-1] * NS
    for mask in range(1, NS):
        best = INF
        bi = -1
        for v in bit_positions(mask):
            val = arc_cost(0, v + 1, D[mask]) + g[mask][v]
            if val < best:
                best, bi = val, v
        route_cost[mask] = best
        route_first[mask] = bi
    feasible = [False] * NS
    for mask in range(1, NS):
        feasible[mask] = (D[mask] <= Q_g and route_cost[mask] <= E_max + 1e-6)

    def build_route(mask):
        seq = []
        cur = mask
        v = route_first[mask]
        guard = 0
        while v >= 0:
            seq.append(v + 1)
            p = nxt[cur][v]
            cur ^= 1 << v
            v = p
            guard += 1
            if guard > N + 1:
                raise RuntimeError("route reconstruction loop")
        return [0] + seq + [0]

    dp = [[INF] * NS for _ in range(K + 1)]
    choice = [[-1] * NS for _ in range(K + 1)]
    dp[0][0] = 0.0
    for k in range(1, K + 1):
        for mask in range(1, NS):
            lb_bit = mask & -mask
            best = INF
            bs = -1
            sub = mask
            while sub:
                if (sub & lb_bit) and feasible[sub]:
                    rest = mask ^ sub
                    if dp[k - 1][rest] < INF:
                        val = route_cost[sub] + dp[k - 1][rest]
                        if val < best:
                            best, bs = val, sub
                sub = (sub - 1) & mask
            dp[k][mask] = best
            choice[k][mask] = bs
    full = NS - 1
    best_opt, best_k = INF, -1
    for k in range(1, K + 1):
        if dp[k][full] < best_opt:
            best_opt, best_k = dp[k][full], k
    routes = []
    mask, k = full, best_k
    while k > 0 and mask:
        sub = choice[k][mask]
        if sub <= 0:
            break
        routes.append(build_route(sub))
        mask ^= sub
        k -= 1
    if mask != 0:
        best_opt, routes = INF, []
    rb = [route_cost[m] for m in range(1, NS) if feasible[m]]
    return {
        "N": N, "K": K, "opt_exact_J": float(best_opt),
        "opt_routes": routes, "feasible_subsets": int(sum(feasible)),
        "arc_queries": len(cache),
        "min_feasible_route_J": float(min(rb)) if rb else None,
        "max_feasible_route_J": float(max(rb)) if rb else None,
        "route_cost": route_cost, "feasible": feasible,
        "D": D, "dem": dem,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=CITIES)
    ap.add_argument("--nodes", type=int, default=10)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--budget", type=float, default=0.0,
                    help="if >0, also run the lazy exact-query engine for this "
                         "many seconds (slow with the PAVA oracle; default: skip)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = json.loads((ROOT / "data" / "instances" /
                       f"{args.city}_{args.nodes}nodes.json").read_text(
                           encoding="utf-8"))
    cust = data["customers"]
    blds = buildings_from_data(data)
    t0 = time.time()
    orc = OnlineArcOracle(cust, blds, use_optimal_speed=True)
    ex = solve_exact_oracle(orc, cust, args.K)
    t_exact = time.time() - t0
    print(f"[{args.city}] exact OPT={ex['opt_exact_J']/1e3:.3f} kJ "
          f"K={ex['opt_k'] if 'opt_k' in ex else args.K} "
          f"feasible_subsets={ex['feasible_subsets']} "
          f"arc_queries={ex['arc_queries']} time={t_exact:.1f}s", flush=True)
    # Optional lazy exact-query engine consistency check.  With the PAVA
    # oracle a fresh weight envelope costs ~1 s, so the default skips this
    # secondary check; certified interval checks use the eager 21-anchor grid
    # in scripts/small10_solve.py (same oracle).
    out = {
        "planner": {"mode": orc.planner_mode,
                    "kwargs": getattr(orc, "planner_kwargs", None)},
        "city": args.city, "nodes": args.nodes, "K": args.K,
        "exact_opt_J": ex["opt_exact_J"],
        "exact_routes": ex["opt_routes"],
        "exact_feasible_subsets": ex["feasible_subsets"],
        "exact_arc_queries": ex["arc_queries"],
        "exact_time_s": round(t_exact, 2),
    }
    if args.budget and args.budget > 0:
        t1 = time.time()
        eng = G.BPEngine(None, cust, K=args.K, oracle=orc,
                         time_budget_s=args.budget, seed=42, verbose=False,
                         ng_endgame=8, dp_mode="legacy", dp_grid=126,
                         dp_time_share=0.0, astar_bound=False, t2b_max_cols=40,
                         record_sites=False)
        r = eng.solve()
        lb = float(r["lb_tree_kJ"]) * 1e3
        ub = float(r["ub_kJ"]) * 1e3
        gap = 100.0 * (ub - lb) / ub if ub > 0 else float("inf")
        ok = (lb - 1e-3 <= ex["opt_exact_J"] <= ub + 1e-3)
        print(f"  lazy engine LB={lb/1e3:.3f} UB={ub/1e3:.3f} gap={gap:.2f}% "
              f"exact_bracket={ok} time={time.time()-t1:.1f}s", flush=True)
        out.update({"lazy_lb_J": lb, "lazy_ub_J": ub, "lazy_gap_pct": gap,
                    "exact_bracket_ok": bool(ok),
                    "lazy_routes": [x["sequence"] for x in eng.routes_payload()]})
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n",
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
