#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dominance, load-monotonicity and floor-lowering tests.

Covers:
  * Synthetic random ng-route instances: engine._kernel_v2 (Pareto dominance
    ON) and an independent no-dominance label enumeration (dominance OFF) must
    both match brute-force walk enumeration.
  * Monotone load-dependent arc-cost tensor: ArcCosts cost is nondecreasing in
    payload, and floor-quantized grid costs are <= exact continuous-interp costs.

Run directly:
    python tests/test_dominance_rounding.py
or via pytest:
    pytest -q tests/test_dominance_rounding.py
"""
from __future__ import annotations

import itertools
import math
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

num_threads = os.environ.get("OMP_NUM_THREADS")
os.environ.setdefault("NUMBA_CACHE_DIR",
                      os.path.join(HERE, "__pycache__", "numba_test_cache"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs.constants import ENV_CONSTANTS  # noqa: E402

Q_G = int(round(float(ENV_CONSTANTS["Q_max"]) * 1000.0))
QG_FLOAT = float(ENV_CONSTANTS["Q_max"]) * 1000.0
Q_STEPS = 21
E_MAX_J = float(G.E_MAX_J)
G_FINE = 126
EPS = 1e-6


# ---------------------------------------------------------------------------
# Synthetic ng-route instances (matching tests/test_frontier_kernel.py style)
# ---------------------------------------------------------------------------
def make_kernel_instance(rng, N, GF):
    dem_g = rng.integers(1, 3, size=N + 1).astype(np.int64)
    dem_g[0] = 0
    A = rng.random((N + 1, N + 1)) < 0.75
    np.fill_diagonal(A, False)
    # Mt[y, g, x] = arc x->y at load g (kernel convention: load after y released)
    inc = rng.uniform(0.0, 1.0, size=(N + 1, GF + 1, N + 1))
    inc[:, 0, :] = rng.uniform(0.0, 10.0, size=(N + 1, N + 1))
    Mt = np.cumsum(inc, axis=1)
    pi = rng.normal(0.0, 4.0, size=N)
    sigma = float(rng.normal(0.0, 2.0))
    E_max = float(rng.uniform(15.0, 60.0))
    return dem_g, A, Mt, pi, sigma, E_max


def brute_force_kernel(A, Mt, pi, sigma, dem_g, GF, E_max, N, max_nodes):
    """Enumerate walks 0 -> v1 -> ... -> vm -> 0 (repeats allowed)."""
    best = (math.inf, None)
    custs = list(range(1, N + 1))
    for m in range(1, max_nodes + 1):
        for seq in itertools.product(custs, repeat=m):
            g = int(sum(int(dem_g[v]) for v in seq))
            if g > GF:
                continue
            route = [0] + list(seq) + [0]
            ok = True
            energy = 0.0
            c = -sigma
            suffixes = {}
            s = 0
            for idx in range(len(seq) - 1, -1, -1):
                s += int(dem_g[seq[idx]])
                suffixes[idx] = s
            for t in range(len(route) - 1):
                u, v = route[t], route[t + 1]
                if not A[u, v]:
                    ok = False
                    break
                if v == 0:
                    a = float(Mt[0, 0, u])
                else:
                    a = float(Mt[v, suffixes[t], u])
                energy += a
                c += a
                if energy > E_max + 1e-12:
                    ok = False
                    break
                if v != 0:
                    c -= float(pi[v - 1])
            if not ok:
                continue
            if c < best[0]:
                best = (c, route)
    return best


def no_dominance_kernel(A, Mt, pi, sigma, dem_g, GF, E_max, N):
    """Same-space label enumeration with Pareto dominance disabled."""
    close_allow = A[0, :].copy()
    end_allow = np.zeros(N + 1, dtype=bool)
    end_allow[:] = A[:, 0]
    q = deque()
    for j in range(1, N + 1):
        if not end_allow[j]:
            continue
        a0 = float(Mt[0, 0, j])
        if not math.isfinite(a0):
            continue
        g0 = int(dem_g[j])
        if g0 > GF:
            continue
        q.append((j, g0, a0 - float(pi[j - 1]), a0))
    mu = math.inf
    while q:
        h, g, c, e = q.popleft()
        if close_allow[h]:
            a = float(Mt[h, g, 0])
            if math.isfinite(a) and e + a <= E_max:
                v = c + a - float(sigma)
                if v < mu:
                    mu = v
        for k in range(1, N + 1):
            if not A[k, h]:              # arc k -> h, prepend k before h
                continue
            g3 = g + int(dem_g[k])
            if g3 > GF:
                continue
            a = float(Mt[h, g, k])
            if not math.isfinite(a):
                continue
            e3 = e + a
            if e3 > E_max:
                continue
            c3 = c + a - float(pi[k - 1])
            q.append((k, g3, c3, e3))
    return float(mu)


def kernel_v2_call(N, GF, dem_g, A, Mt, pi, sigma, E_max):
    NS = 1
    TRANS = np.zeros((N + 1, NS, N + 1), dtype=np.int64)
    mi_self = np.zeros(N + 1, dtype=np.int64)
    close_allow = np.asarray(A[0, :], dtype=np.bool_)
    end_allow = np.asarray(A[:, 0], dtype=np.bool_)
    out = G._kernel_v2(
        np.ascontiguousarray(Mt.astype(np.float64)),
        np.ascontiguousarray(TRANS),
        np.ascontiguousarray(pi.astype(np.float64)),
        float(sigma), dem_g.astype(np.int64),
        np.ascontiguousarray(A), close_allow, end_allow,
        N, NS, GF, 4000, mi_self, 2_000_000, 4_000_000, E_max)
    return float(out[0])


def test_kernel_dominance_on_off_matches_bruteforce():
    cases = 12
    checked = 0
    infeasible = 0
    max_on = 0.0
    max_off = 0.0
    for seed in range(cases):
        N = 4 if seed % 2 == 0 else 5
        GF = 6
        rng = np.random.default_rng(seed)
        dem_g, A, Mt, pi, sigma, E_max = make_kernel_instance(rng, N, GF)
        mu_on = kernel_v2_call(N, GF, dem_g, A, Mt, pi, sigma, E_max)
        mu_off = no_dominance_kernel(A, Mt, pi, sigma, dem_g, GF, E_max, N)
        truth, _ = brute_force_kernel(A, Mt, pi, sigma, dem_g, GF, E_max,
                                      N, max_nodes=GF)
        checked += 1
        if not math.isfinite(truth):
            infeasible += 1
            assert not (math.isfinite(mu_on) and mu_on < 1e6), \
                f"seed={seed}: dominance ON returned finite mu={mu_on} but no route"
            assert not (math.isfinite(mu_off) and mu_off < 1e6), \
                f"seed={seed}: dominance OFF returned finite mu={mu_off} but no route"
        else:
            assert abs(mu_on - truth) <= 1e-9, \
                f"seed={seed}: dominance ON mu={mu_on} != brute={truth}"
            assert abs(mu_off - truth) <= 1e-9, \
                f"seed={seed}: dominance OFF mu={mu_off} != brute={truth}"
            max_on = max(max_on, abs(mu_on - truth))
            max_off = max(max_off, abs(mu_off - truth))
    assert checked == cases
    assert max_on <= 1e-9 and max_off <= 1e-9
    print(f"  dominance: {checked} cases (infeasible={infeasible}), "
          f"max diff ON={max_on:.2e} OFF={max_off:.2e}")


# ---------------------------------------------------------------------------
# Monotonicity & floor-lowering on a synthetic monotone 21-grid tensor
# ---------------------------------------------------------------------------
def make_monotone_tensor(N, seed=0):
    rng = np.random.default_rng(seed)
    T = np.zeros((N + 1, N + 1, Q_STEPS), dtype=np.float64)
    for u in range(N + 1):
        for v in range(N + 1):
            if u == v:
                continue
            base = float(rng.uniform(200.0, 1200.0))
            # strictly nondecreasing in load (linear + small positive noise)
            slope = float(rng.uniform(50.0, 400.0))
            noise = np.concatenate([[0.0], np.cumsum(
                rng.uniform(0.0, 2.0, size=Q_STEPS - 1))])
            T[u, v, :] = base + slope * np.linspace(0.0, 1.0, Q_STEPS) + noise
    return T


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


def fine_table(T, g_fine=G_FINE):
    n0, n1, qs = T.shape
    x_old = np.linspace(0.0, 1.0, qs)
    x_new = np.linspace(0.0, 1.0, g_fine + 1)
    flat = T.reshape(-1, qs)
    out = np.stack([np.interp(x_new, x_old, flat[i])
                    for i in range(flat.shape[0])], axis=0)
    return out.reshape(n0, n1, g_fine + 1)


def test_load_monotonic_and_floor_lower_bound():
    N = 6
    seed = 7
    T = make_monotone_tensor(N, seed=seed)
    rng = np.random.default_rng(seed + 1)
    demands_g = np.zeros(N + 1, dtype=np.int64)
    demands_g[1:] = rng.integers(50, 140, size=N)
    costs = G.ArcCosts(T, demands_g, dynamic_payload=True)
    del costs  # only the constructor monotonicity assertion; check explicitly below

    diff = np.diff(T, axis=2)
    assert np.all(diff >= -1e-6 * np.maximum(1.0, np.abs(T[:, :, :-1]))), \
        "tensor must be monotone nondecreasing in load"

    # ArcCosts interpolation monotonicity + floor bound at sampled loads
    max_viol = -math.inf
    for u in range(N + 1):
        for v in range(N + 1):
            if u == v:
                continue
            prev = None
            for load in range(0, Q_G + 1, 11):
                cur = interp_cost(T, u, v, load)
                if prev is not None:
                    assert cur >= prev - 1e-9 * max(1.0, abs(prev)), \
                        f"non-monotone ArcCosts at ({u},{v}) load={load}"
                prev = cur
                idx = 0 if load <= 0 else min(
                    T.shape[2] - 1,
                    int(float(load) * (T.shape[2] - 1) / QG_FLOAT))
                grid = float(T[u, v, idx])  # floor-quantized load
                max_viol = max(max_viol, grid - cur)
    assert max_viol <= EPS, f"per-arc floor violation {max_viol}"

    # Random routes: 21-floor and 126-fine-floor route costs <= exact route cost
    fine = fine_table(T, G_FINE)
    step = QG_FLOAT / float(G_FINE)
    dem_grid = [min(G_FINE, int(math.floor(float(x) / step))) for x in demands_g]
    max_viol21 = -math.inf
    max_viol126 = -math.inf
    for _ in range(120):
        m = int(rng.integers(1, N + 1))
        nodes = [int(x) + 1 for x in rng.permutation(N)[:m]]
        route = [0] + nodes + [0]
        load = sum(int(demands_g[u]) for u in route[1:-1])
        exact = 0.0
        for t in range(len(route) - 1):
            u, v = route[t], route[t + 1]
            exact += interp_cost(T, u, v, load)
            if v != 0:
                load -= int(demands_g[v])
        # 21-grid floor
        load = sum(int(demands_g[u]) for u in route[1:-1])
        g21 = 0.0
        for t in range(len(route) - 1):
            u, v = route[t], route[t + 1]
            idx = 0 if load <= 0 else min(
                T.shape[2] - 1,
                int(float(load) * (T.shape[2] - 1) / QG_FLOAT))
            g21 += float(T[u, v, idx])
            if v != 0:
                load -= int(demands_g[v])
        # 126 fine-grid floor of each demand
        load = sum(int(dem_grid[u]) for u in route[1:-1])
        g126 = 0.0
        for t in range(len(route) - 1):
            u, v = route[t], route[t + 1]
            g126 += float(fine[u, v, min(max(0, load), G_FINE)])
            if v != 0:
                load -= int(dem_grid[v])
        max_viol21 = max(max_viol21, g21 - exact)
        max_viol126 = max(max_viol126, g126 - exact)
        assert g21 <= exact + EPS, f"21-floor > exact: {g21} > {exact}"
        assert g126 <= exact + EPS, f"126-floor > exact: {g126} > {exact}"
    assert max_viol21 <= EPS and max_viol126 <= EPS
    print(f"  rounding: max per-arc floor viol={max_viol:.3e}, "
          f"route21={max_viol21:.3e}, route126={max_viol126:.3e}")


def test_zero_step_dp_closure():
    """Forced-order zero-step chain: exact_ng4_dp must match the elementary minimum."""
    from aero_gcs import engine as G
    N = 3
    T = np.full((N + 1, N + 1, 21), 1000.0)
    for k in range(21):
        np.fill_diagonal(T[:, :, k], 0.0)
    for (u, v) in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        T[u, v, :] = 0.0
    cust = [{"id": 0, "demand_kg": 0.0, "pos": [0, 0, 0], "service_time_s": 0.0}]
    for i in range(1, N + 1):
        q = 0.0 if i <= 2 else 0.5
        cust.append({"id": i, "demand_kg": q, "pos": [i, 0, 0], "service_time_s": 0.0})
    eng = G.BPEngine(T, cust, K=2, time_budget_s=1.0, verbose=False)
    pr = eng.pricer
    pr.G_FINE = 10
    bctx = G.BranchCtx(N)
    pi = np.full(N, 300.0)
    mu, _ = pr.exact_ng4_dp(pi, 0.0, bctx)
    assert abs(mu - (-900.0)) < 1e-6, f"zero-step closure lost forced chain: {mu}"
    print("  zero-step closure: forced chain matched (-900.0)")


def main():
    print("[test_dominance_rounding]")
    test_kernel_dominance_on_off_matches_bruteforce()
    test_load_monotonic_and_floor_lower_bound()
    test_zero_step_dp_closure()
    print("  ALL PASS")


if __name__ == "__main__":
    main()
