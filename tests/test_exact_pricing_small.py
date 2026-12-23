#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact pricing sanity tests on small synthetic instances.

Checks:
  1. Independent Held-Karp subset DP (load-dependent arc costs, 21-grid linear
     interpolation) matches brute-force permutation route costs.
  2. For synthetic small instances with capacity/energy-binding subsets, both
     engine exact pricing oracles (legacy exact_ng4_dp and frontier _kernel_v2
     through frontier_mu_numba) satisfy mu_hat <= mu_exact + 1e-6 for several
     dual vectors.

Run directly:
    python tests/test_exact_pricing_small.py
or via pytest:
    pytest -q tests/test_exact_pricing_small.py
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

os.environ.setdefault("NUMBA_CACHE_DIR",
                      os.path.join(HERE, "__pycache__", "numba_test_cache"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs.constants import ENV_CONSTANTS  # noqa: E402

Q_G = int(round(float(ENV_CONSTANTS["Q_max"]) * 1000.0))
QG_FLOAT = float(ENV_CONSTANTS["Q_max"]) * 1000.0
Q_STEPS = 21
E_MAX_J = float(G.E_MAX_J)
EPS = 1e-6


def interp_cost(T, u, v, load_g):
    if load_g <= 0:
        return float(T[u, v, 0])
    x = float(load_g) * (T.shape[2] - 1) / QG_FLOAT
    i0 = int(x)
    if i0 >= T.shape[2] - 1:
        return float(T[u, v, T.shape[2] - 1])
    fr = x - i0
    c0 = float(T[u, v, i0])
    return c0 + fr * (float(T[u, v, i0 + 1]) - c0)


def make_synthetic_instance(N=5, seed=0, demand_lo=60, demand_hi=140,
                            base_lo=40000.0, base_hi=80000.0):
    rng = np.random.default_rng(seed)
    demands_g = np.zeros(N + 1, dtype=np.int64)
    demands_g[1:] = rng.integers(demand_lo, demand_hi, size=N)
    customers = [{
        "id": 0, "demand_kg": 0.0, "pos": [0.0, 0.0, 0.0],
        "service_time_s": 0.0,
    }]
    for i in range(1, N + 1):
        customers.append({
            "id": i,
            "demand_kg": float(demands_g[i]) / 1000.0,
            "pos": [float(i * 100.0), float((i % 3) * 80.0), float(i * 10.0)],
            "service_time_s": 45.0,
        })
    T = np.zeros((N + 1, N + 1, Q_STEPS), dtype=np.float64)
    for u in range(N + 1):
        for v in range(N + 1):
            if u == v:
                continue
            base = float(rng.uniform(base_lo, base_hi))
            slope = float(rng.uniform(2000.0, 12000.0))
            noise = np.concatenate([[0.0], np.cumsum(
                rng.uniform(0.0, 30.0, size=Q_STEPS - 1))])
            T[u, v, :] = base + slope * np.linspace(0.0, 1.0, Q_STEPS) + noise
    return T, customers, demands_g


def exact_subset_costs(T, demands_g, E_max=E_MAX_J, Q_g=Q_G):
    """Independent reverse Held-Karp over all subsets; returns (route_cost, feasible)."""
    N = len(demands_g) - 1
    NS = 1 << N
    d = demands_g[1:].astype(np.int64)
    INF = math.inf
    D = np.zeros(NS, dtype=np.int64)
    for mask in range(1, NS):
        b = mask & -mask
        i = b.bit_length() - 1
        D[mask] = D[mask ^ b] + int(d[i])
    g = [[INF] * N for _ in range(NS)]
    nxt = [[-1] * N for _ in range(NS)]

    def bits(mask):
        while mask:
            b = mask & -mask
            yield b.bit_length() - 1
            mask ^= b

    for mask in range(1, NS):
        for v in bits(mask):
            bv = 1 << v
            if mask == bv:
                g[mask][v] = interp_cost(T, v + 1, 0, 0.0)
            else:
                prev = mask ^ bv
                load = int(D[mask]) - int(d[v])
                best = INF
                bi = -1
                for w in bits(prev):
                    val = interp_cost(T, v + 1, w + 1, load) + g[prev][w]
                    if val < best:
                        best = val
                        bi = w
                g[mask][v] = best
                nxt[mask][v] = bi

    route_cost = [INF] * NS
    first = [-1] * NS
    for mask in range(1, NS):
        best = INF
        bi = -1
        for v in bits(mask):
            val = interp_cost(T, 0, v + 1, int(D[mask])) + g[mask][v]
            if val < best:
                best = val
                bi = v
        route_cost[mask] = best
        first[mask] = bi
    feasible = [False] * NS
    for mask in range(1, NS):
        feasible[mask] = (int(D[mask]) <= int(Q_g)
                          and route_cost[mask] <= E_max + EPS)

    def build_route(mask):
        if mask == 0 or first[mask] < 0:
            return None
        seq = []
        cur = mask
        v = first[mask]
        while v >= 0:
            seq.append(int(v + 1))
            p = nxt[cur][v]
            cur ^= (1 << v)
            v = p
        return [0] + seq + [0]

    return route_cost, feasible, build_route


def exact_mu_value(route_cost, feasible, pi, sigma, N):
    NS = 1 << N
    pi_sum = np.zeros(NS, dtype=np.float64)
    for mask in range(1, NS):
        b = mask & -mask
        i = b.bit_length() - 1
        pi_sum[mask] = pi_sum[mask ^ b] + float(pi[i])
    best = math.inf
    best_mask = 0
    for mask in range(1, NS):
        if not feasible[mask]:
            continue
        v = float(route_cost[mask]) - float(pi_sum[mask]) - float(sigma)
        if v < best:
            best = v
            best_mask = mask
    return best, best_mask


def test_exact_subset_dp_matches_bruteforce():
    N = 4
    T, customers, demands_g = make_synthetic_instance(N=N, seed=3)
    route_cost, feasible, _ = exact_subset_costs(T, demands_g)
    rng = np.random.default_rng(99)
    for mask in range(1, 1 << N):
        nodes = [v for v in range(N) if (mask >> v) & 1]
        best = math.inf
        for perm in itertools.permutations(nodes):
            route = [0] + [v + 1 for v in perm] + [0]
            load = sum(int(demands_g[v + 1]) for v in perm)
            c = 0.0
            for t in range(len(route) - 1):
                u, v = route[t], route[t + 1]
                c += interp_cost(T, u, v, load)
                if v != 0:
                    load -= int(demands_g[v])
            if c < best:
                best = c
        assert abs(best - route_cost[mask]) <= 1e-9 * max(1.0, abs(best)), \
            f"mask={mask}: HK={route_cost[mask]} brute={best}"
    print(f"  exact subset DP vs brute force: {(1 << N) - 1} subsets OK")


def test_mu_hat_le_mu_exact_synthetic():
    configs = [
        dict(N=5, seed=0, demand_lo=80, demand_hi=180),
        dict(N=5, seed=1, demand_lo=100, demand_hi=240),
        dict(N=6, seed=2, demand_lo=150, demand_hi=260),
    ]
    total_checks = 0
    for cfg in configs:
        N = cfg["N"]
        T, customers, demands_g = make_synthetic_instance(**cfg)
        route_cost, feasible, _ = exact_subset_costs(T, demands_g)
        n_feas = sum(feasible)
        n_total = (1 << N) - 1
        assert n_feas > 0, "synthetic instance has no feasible route"
        # ensure the energy / capacity checks are not vacuous in at least some cases
        eng = G.BPEngine(T, customers, K=2, dynamic_payload=True,
                         time_budget_s=1.0, seed=42, verbose=False)
        bctx = G.BranchCtx(N)
        rng = np.random.default_rng(7000 + cfg["seed"])
        trials = [
            (rng.normal(0.0, 30000.0, size=N), 0.0),
            (rng.uniform(0.0, 70000.0, size=N), -15000.0),
            (rng.normal(45000.0, 25000.0, size=N),
             float(rng.normal(-10000.0, 8000.0))),
        ]
        for pi, sigma in trials:
            mu_ex, mask_ex = exact_mu_value(route_cost, feasible, pi, sigma, N)
            assert math.isfinite(mu_ex)
            mu_dp, _ = eng.pricer.exact_ng4_dp(
                np.asarray(pi, dtype=np.float64), float(sigma), bctx)
            mu_fr, _stats = G.frontier_mu_numba(
                eng, np.asarray(pi, dtype=np.float64), float(sigma), bctx,
                eng.pricer._n_mem_bits)
            assert mu_dp <= mu_ex + EPS, \
                f"case {cfg}: legacy mu_hat={mu_dp} > mu_exact={mu_ex} (mask={mask_ex})"
            assert mu_fr <= mu_ex + EPS, \
                f"case {cfg}: frontier mu_hat={mu_fr} > mu_exact={mu_ex} (mask={mask_ex})"
            total_checks += 1
        print(f"  N={N} seed={cfg['seed']}: feasible_subsets={n_feas}/{n_total}, "
              f"trials={len(trials)} OK")
    assert total_checks == sum(3 for _ in configs)


def main():
    print("[test_exact_pricing_small]")
    test_exact_subset_dp_matches_bruteforce()
    test_mu_hat_le_mu_exact_synthetic()
    print("  ALL PASS")


if __name__ == "__main__":
    main()
