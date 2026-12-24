#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for obstacle/energy-aware entry-arc rounded capacity cuts.

Checks:
  1. Validity and separation of entry-arc cuts on a known fractional example.
  2. RMP row/dual wiring: a violated cut raises the LP bound and gives the
     correct arc-additive reduced-cost sign.
  3. Cut-aware exact DP / frontier pricing parity against brute-force route
     enumeration, including route recovery and no mutation of the energy table.
  4. End-to-end cut-aware solve/certify_post bracket on a synthetic instance.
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

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(HERE, "__pycache__", "numba_test_cache"))

import aero_gcs.engine as G  # noqa: E402
from aero_gcs.cuts import (EntryCut, add_sri_surrogate_adj, entry_count,
                           build_entry_adj, separate_entry_cuts)  # noqa: E402

Q_STEPS = 21


def _uniform_costs(N, dem):
    T = np.full((N + 1, N + 1, Q_STEPS), 1000.0, dtype=np.float64)
    for i in range(N + 1):
        T[i, i, :] = 0.0
    return G.ArcCosts(T, np.asarray(dem, dtype=np.int64), True)


def _make_col(route, cost, N):
    a = np.zeros(N)
    bits = 0
    for u in route[1:-1]:
        a[u - 1] += 1.0
        bits |= 1 << (u - 1)
    return {"route": route, "cost": float(cost), "a": a, "bits": bits, "rc": 0.0}


def _make_synthetic(N=5, seed=0):
    rng = np.random.default_rng(seed)
    dem = np.zeros(N + 1, dtype=np.int64)
    dem[1:] = rng.integers(70, 130, size=N)
    cust = [{"id": 0, "demand_kg": 0.0, "pos": [0.0, 0.0, 0.0],
             "service_time_s": 0.0}]
    for i in range(1, N + 1):
        cust.append({"id": i, "demand_kg": float(dem[i]) / 1000.0,
                     "pos": [float(i * 100.0), float((i % 3) * 80.0),
                             float(i * 10.0)],
                     "service_time_s": 45.0})
    T = np.zeros((N + 1, N + 1, Q_STEPS), dtype=np.float64)
    for u in range(N + 1):
        for v in range(N + 1):
            if u == v:
                continue
            base = float(rng.uniform(40000.0, 80000.0))
            slope = float(rng.uniform(2000.0, 12000.0))
            T[u, v, :] = base + slope * np.linspace(0.0, 1.0, Q_STEPS)
    return T, cust, dem


def test_entry_cut_validity_and_separation():
    N = 3
    dem = [0, 400, 400, 400]  # 1.2 kg in S -> beta = 2
    costs = _uniform_costs(N, dem)
    cols = [_make_col([0, 1, 2, 0], 1000.0, N),
            _make_col([0, 2, 3, 0], 1000.0, N),
            _make_col([0, 1, 3, 0], 1000.0, N)]
    lam = np.array([0.5, 0.5, 0.5])
    # Each route enters S = {1,2,3} once, so LHS = 1.5 < beta = 2.
    assert all(entry_count(c["route"], 0b111) == 1 for c in cols)
    cuts = separate_entry_cuts(costs, cols, lam, 1019, G.E_MAX_J, None,
                               set(), max_cuts=5)
    assert any(c.mask == 0b111 and c.beta == 2 for c in cuts)
    cut = [c for c in cuts if c.mask == 0b111][0]
    assert cut.coeff([0, 1, 2, 0]) == 1
    assert cut.coeff([0, 1, 2, 3, 0]) == 1  # one contiguous block
    assert cut.coeff([0, 1, 2, 0, 3, 0]) == 2  # illegal route shape still counted


def test_rmp_cut_dual_sign_and_bound():
    N = 4
    dem = [0, 400, 400, 400, 50]
    costs = _uniform_costs(N, dem)
    # Pair routes on S={1,2,3} at cost 1000 each; the dummy route [0,4,0]
    # covers customer 4 (included in S? no) and makes K_min=2 feasible.
    # Fractional pairs lambda=0.5 each + dummy lambda=1 gives z=2500 and
    # violates the S entry cut; the cut forces a more expensive combination.
    cols = [
        _make_col([0, 1, 2, 0], 1000.0, N),
        _make_col([0, 2, 3, 0], 1000.0, N),
        _make_col([0, 1, 3, 0], 1000.0, N),
        _make_col([0, 1, 0], 5000.0, N),
        _make_col([0, 2, 0], 5000.0, N),
        _make_col([0, 3, 0], 5000.0, N),
        _make_col([0, 4, 0], 1000.0, N),
    ]
    z0, pi0, sig0, lam0, slack0, _, _, alpha0 = G.solve_rmp(costs, cols, 3)
    assert not slack0 and len(alpha0) == 0
    cut = EntryCut(mask=0b111, beta=2)
    z1, pi1, sig1, lam1, slack1, _, _, alpha1 = G.solve_rmp(
        costs, cols, 3, entry_cuts=[cut])
    assert not slack1
    assert z1 > z0 + 1e-3
    assert len(alpha1) == 1 and alpha1[0] > 0.0
    adj = build_entry_adj([cut], alpha1, N)
    assert adj is not None
    # All pool columns must have nonnegative cut-augmented reduced cost at
    # the dual optimum (within tolerance).  Use the column objective costs
    # (the uniform tensor is only a placeholder for solve_rmp's cost object).
    coeffs = [cut.coeff(c["route"]) for c in cols]
    for c, gam in zip(cols, coeffs):
        rc = c["cost"] - float(np.dot(pi1, c["a"])) - sig1 - alpha1[0] * gam
        assert rc >= -1e-4 * max(1.0, z1)


def test_cut_aware_pricing_parity_and_recovery():
    T, cust, dem = _make_synthetic(5, seed=11)
    eng = G.BPEngine(T, cust, K=2, time_budget_s=2.0, verbose=False)
    pr = eng.pricer
    N = 5
    rng = np.random.default_rng(123)
    P = rng.uniform(0.0, 30000.0, size=(N + 1, N + 1))
    np.fill_diagonal(P, 0.0)
    P[0, :] = 0.0
    pi = rng.uniform(0.0, 20000.0, size=N)
    sigma = -1000.0
    bctx = G.BranchCtx(N)
    M0 = pr.costs.M.copy()
    pr.cut_adj = P
    try:
        mu_dp, no_neg = pr.exact_ng4_dp(pi, sigma, bctx)
        pr.recover_routes = True
        mu_fr, _ = G.frontier_mu_numba(eng, pi, sigma, bctx,
                                       pr._n_mem_bits, cap=160,
                                       recover=True)
        # Brute force min cut-augmented route reduced cost.
        best = math.inf
        for k in range(1, N + 1):
            for perm in itertools.permutations(range(1, N + 1), k):
                route = [0] + list(perm) + [0]
                if sum(int(dem[u]) for u in perm) > pr.Q:
                    continue
                if G._exact_route_cost(pr.costs, route) > G.E_MAX_J + 1e-6:
                    continue
                rc = (G.reduced_cost(pr.costs, route, pi, sigma)
                      - G.route_penalty(route, P))
                best = min(best, rc)
        assert mu_dp <= best + 1e-3
        assert mu_fr <= best + 1e-3
        assert abs(mu_dp - mu_fr) <= 1e-4 * max(1.0, abs(mu_dp))
        info = pr._last_recovery
        if info is not None:
            rc = G._route_rc(pr._fine_cost_table(), info["route"],
                             np.minimum((pr.dem // (pr.Q / pr.G_FINE)).astype(int),
                                        pr.G_FINE),
                             pi, sigma, adj=P)
            assert abs(rc - info["dp_rc"]) <= 1e-3 * max(1.0, abs(rc))
        assert np.array_equal(pr.costs.M, M0)
    finally:
        pr.cut_adj = None
        pr.recover_routes = False


def test_end_to_end_preloaded_cut_bracket():
    T, cust, dem = _make_synthetic(5, seed=3)
    # Brute-force optimum over at most K=2 routes.
    N = 5
    costs = G.ArcCosts(T, dem, True)
    NS = 1 << N
    feas = {}
    for mask in range(1, NS):
        s = [i + 1 for i in range(N) if mask >> i & 1]
        if sum(int(dem[i]) for i in s) > 1019:
            continue
        bc = math.inf
        for perm in itertools.permutations(s):
            r = [0] + list(perm) + [0]
            c = G._exact_route_cost(costs, r)
            if c <= G.E_MAX_J + 1e-6:
                bc = min(bc, c)
        if bc < math.inf:
            feas[mask] = bc
    opt = math.inf
    full = NS - 1
    for m1 in range(1, NS):
        if m1 not in feas:
            continue
        m2 = full ^ m1
        if m2 == 0:
            opt = min(opt, feas[m1])
        elif m2 in feas:
            opt = min(opt, feas[m1] + feas[m2])
    eng = G.BPEngine(T, cust, K=2, time_budget_s=4.0, verbose=False,
                     seed=42, dp_mode="legacy", dp_grid=126,
                     record_sites=True, cert_grid=1020)
    eng.entry_cuts = [EntryCut(mask=0b111, beta=2)]
    r = eng.solve()
    assert r["lb_tree_kJ"] * 1e3 <= opt + 1e-2
    assert r["ub_kJ"] * 1e3 >= opt - 1e-2
    lb_post = eng.certify_post(r["lb_tree_kJ"] * 1e3, r["ub_kJ"] * 1e3,
                               cert_grid=1020, window_s=120.0, max_calls=8)
    assert lb_post / 1e3 <= opt / 1e3 + 1e-2
    assert lb_post / 1e3 <= r["ub_kJ"] + 1e-6

def test_sri_surrogate_is_admissible():
    T, cust, dem = _make_synthetic(5, seed=19)
    costs = G.ArcCosts(T, dem, True)
    N = 5
    rng = np.random.default_rng(7)
    sris = [0b00111, 0b11010, 0b10101]
    sri_pen = -rng.uniform(1000.0, 8000.0, size=len(sris))
    adj, shift = add_sri_surrogate_adj(None, sris, sri_pen, N)
    pi = rng.uniform(0.0, 10000.0, size=N)
    sigma = -500.0
    for k in range(1, N + 1):
        for perm in itertools.permutations(range(1, N + 1), k):
            route = [0] + list(perm) + [0]
            exact = G.reduced_cost_cut(costs, route, pi, sigma,
                                       sris, sri_pen)
            surr = (G.reduced_cost(costs, route, pi, sigma + shift)
                    - G.route_penalty(route, adj))
            assert surr <= exact + 1e-6, (route, surr, exact)

def test_obstacle_branch_lower_bound_admissible():
    oracle = G.M.TangentOracle3D([
        {"id": "b1",
         "polygon": [[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]],
         "z_max": 40.0}
    ], h_safe=5.0, safety_margin_2d=1.0)
    p1 = (-60.0, 0.0, 10.0)
    p2 = (60.0, 0.0, 10.0)
    q = 0.5
    W = float(G.P.ENV_CONSTANTS["W_min"]) + q * float(G.P.ENV_CONSTANTS["g"])
    lb = oracle.obstacle_branch_lb(p1, p2, W)
    _br, lb_legacy, ub = oracle.evaluate_3d_arc_branches(
        p1, p2, q, use_optimal_speed=True)
    base = G.M._planes_arc_lb(120.0, 0.0, W)
    assert lb <= ub + 1e-3, (lb, ub)
    assert lb >= base - 1e-6
    # obstacle branch bound should strictly improve on the base obstacle-blind
    # bound for this low crossing arc
    assert lb > base + 1.0


def test_rmp_sri_cut_dual_sign_and_soft_slack():
    N = 5
    dem = [0, 300, 300, 300, 10, 10]
    costs = _uniform_costs(N, dem)
    cols = [
        _make_col([0, 1, 2, 0], 1000.0, N),
        _make_col([0, 2, 3, 0], 1000.0, N),
        _make_col([0, 1, 3, 0], 1000.0, N),
        _make_col([0, 1, 0], 5000.0, N),
        _make_col([0, 2, 0], 5000.0, N),
        _make_col([0, 3, 0], 5000.0, N),
        _make_col([0, 4, 0], 1000.0, N),
        _make_col([0, 5, 0], 1000.0, N),
    ]
    sri = 0b111
    z0, _pi0, _sig0, lam0, slack0, _, _, _ = G.solve_rmp(costs, cols, 4)
    assert not slack0
    assert abs(z0 - 3500.0) < 1e-6
    assert sum(lam0[:3]) > 1.49
    z1, pi1, sig1, lam1, slack1, _, sp1, _ = G.solve_rmp(
        costs, cols, 4, sris=[sri])
    assert not slack1
    assert z1 > z0 + 1.0
    assert len(sp1) == 1 and sp1[0] < -1e-3
    for c in cols:
        gam = bin(c["bits"] & sri).count("1") // 2
        rc = c["cost"] - float(np.dot(pi1, c["a"])) - sig1 - sp1[0] * gam
        assert rc >= -1e-4 * max(1.0, z1), (c["route"], rc)

    # A pool that has no integral route covering customers 1-3 must make the
    # SRI row infeasible only through its elastic BIG-M slack (never crash).
    cols3 = cols[:3] + cols[6:8]
    dem3 = [0, 300, 300, 300, 10, 10]
    costs3 = _uniform_costs(5, dem3)
    z2, _pi2, _sig2, _lam2, slack2, _, sp2, _ = G.solve_rmp(
        costs3, cols3, 4, sris=[sri])
    assert slack2
    assert sp2[0] < -1e5


def test_sri_relaxed_and_surrogate_minimum_bounds_admissible():
    T, cust, dem = _make_synthetic(5, seed=29)
    costs = G.ArcCosts(T, dem, True)
    N = 5
    rng = np.random.default_rng(31)
    sris = [0b00111, 0b11010, 0b10101]
    sri_pen = -rng.uniform(500.0, 4000.0, size=len(sris))
    adj, shift = add_sri_surrogate_adj(None, sris, sri_pen, N)
    pi = rng.uniform(0.0, 9000.0, size=N)
    sigma = -400.0
    exact_min = math.inf
    base_min = math.inf
    surr_min = math.inf
    for k in range(1, N + 1):
        for perm in itertools.permutations(range(1, N + 1), k):
            route = [0] + list(perm) + [0]
            if sum(int(dem[u]) for u in perm) > 1019:
                continue
            if G._exact_route_cost(costs, route) > G.E_MAX_J + 1e-6:
                continue
            exact = G.reduced_cost_cut(costs, route, pi, sigma,
                                       sris, sri_pen)
            base = G.reduced_cost(costs, route, pi, sigma)
            surr = (G.reduced_cost(costs, route, pi, sigma + shift)
                    - G.route_penalty(route, adj))
            exact_min = min(exact_min, exact)
            base_min = min(base_min, base)
            surr_min = min(surr_min, surr)
    assert base_min <= exact_min + 1e-6
    assert surr_min <= exact_min + 1e-6
    assert max(base_min, surr_min) <= exact_min + 1e-6


def test_exact_sri_dp_triggers_cut_penalties_and_recovers():
    N = 5
    dem = np.array([0] + [100] * N, dtype=np.int64)
    cust = [{"id": 0, "demand_kg": 0.0, "pos": [0.0, 0.0, 0.0],
             "service_time_s": 0.0}]
    for i in range(1, N + 1):
        cust.append({"id": i, "demand_kg": 0.1,
                     "pos": [float(i * 100.0), 0.0, 0.0],
                     "service_time_s": 0.0})
    T = np.zeros((N + 1, N + 1, Q_STEPS), dtype=np.float64)
    eng = G.BPEngine(T, cust, K=2, time_budget_s=2.0, verbose=False,
                     dp_mode="legacy", dp_grid=126)
    pr = eng.pricer
    pr.recover_routes = True
    pr.cut_adj = None
    pi = np.full(N, 1000.0)
    sigma = 0.0
    sris = [0b00111, 0b11010]
    pen = np.array([-500.0, -300.0])
    bctx = G.BranchCtx(N)
    mu, _no_neg = pr.exact_sri_dp(pi, sigma, bctx, sris, pen, n_bits=6)
    # All five customers: -5000 reward + penalty 500 + penalty 300.
    assert abs(mu + 4200.0) < 1e-6, mu
    info = pr._last_recovery
    assert info is not None and info["elementary"]
    assert abs(info["dp_rc"] - mu) < 1e-6
    assert set(info["route"][1:-1]) == set(range(1, N + 1))


def test_end_to_end_sri_exact_bracket_and_postcert():
    T, cust, dem = _make_synthetic(5, seed=5)
    N = 5
    costs = G.ArcCosts(T, dem, True)
    NS = 1 << N
    feas = {}
    for mask in range(1, NS):
        s = [i + 1 for i in range(N) if mask >> i & 1]
        if sum(int(dem[i]) for i in s) > 1019:
            continue
        bc = math.inf
        for perm in itertools.permutations(s):
            r = [0] + list(perm) + [0]
            c = G._exact_route_cost(costs, r)
            if c <= G.E_MAX_J + 1e-6:
                bc = min(bc, c)
        if bc < math.inf:
            feas[mask] = bc
    opt = math.inf
    full = NS - 1
    for m1 in range(1, NS):
        if m1 not in feas:
            continue
        m2 = full ^ m1
        if m2 == 0:
            opt = min(opt, feas[m1])
        elif m2 in feas:
            opt = min(opt, feas[m1] + feas[m2])
    eng = G.BPEngine(T, cust, K=2, time_budget_s=4.0, verbose=False,
                     seed=42, dp_mode="legacy", dp_grid=126,
                     record_sites=True, cert_grid=126, cert_max_calls=2,
                     enable_sri=True, sri_surrogate=False, max_sri_cuts=1)
    eng.sris = [0b111]
    eng.sri_keys = {0b111}
    r = eng.solve()
    assert r["lb_tree_kJ"] * 1e3 <= opt + 1e-2
    assert r["ub_kJ"] * 1e3 >= opt - 1e-2
    lb_post = eng.certify_post(r["lb_tree_kJ"] * 1e3, r["ub_kJ"] * 1e3,
                               cert_grid=126, window_s=120.0, max_calls=2)
    assert lb_post / 1e3 <= opt / 1e3 + 1e-2
    assert lb_post / 1e3 <= r["ub_kJ"] + 1e-6


def test_universal_bound_mitre_corner_is_safe():
    """A Euclidean-clear straight segment in a mitre corner must not be over-cut."""
    oracle = G.M.TangentOracle3D([
        {"id": "b1",
         "polygon": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
         "z_max": 30.0}
    ], h_safe=5.0, safety_margin_2d=1.0)
    W = float(G.P.ENV_CONSTANTS["W_min"])
    for p1, p2 in [((11.71, 9.71, 10.0), (9.71, 11.71, 10.0)),
                   ((10.91, 10.51, 10.0), (10.51, 10.91, 10.0))]:
        lb = oracle.obstacle_branch_lb(p1, p2, W)
        d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        e_straight = float(G.M.evaluate_gong_power(15.0, 0.0, W)) * d / 15.0
        assert lb <= e_straight + 1e-3, (lb, e_straight)


def test_universal_bound_forces_overtop_for_endpoint_in_offset():
    oracle = G.M.TangentOracle3D([
        {"id": "b1",
         "polygon": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
         "z_max": 30.0}
    ], h_safe=5.0, safety_margin_2d=1.0)
    p1, p2, W = (10.5, 5.0, 10.0), (50.0, 5.0, 10.0), 20.0
    dxy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    base = G.M.universal_arc_lb_base(dxy, 0.0, W)
    cut = oracle.obstacle_branch_lb(p1, p2, W)
    over = G.M._branch_lp_certified(dxy, 0.0, W, 25.0, 25.0)
    assert cut > base + 1000.0
    assert abs(cut - over) <= 1e-3
    # feasible vertical climb / cruise / vertical descent at fixed endpoints
    e_feas = (float(G.M.evaluate_gong_power(0.0, 6.0, W)) / 6.0 * 25.0
              + float(G.M.evaluate_gong_power(15.0, 0.0, W)) / 15.0 * dxy
              + float(G.M.evaluate_gong_power(0.0, -3.0, W)) / 3.0 * 25.0)
    assert cut <= e_feas + 1e-3


def test_certified_branch_planes_pointwise_valid():
    W = 22.5
    planes = G.M._BRANCH_ENVELOPE.get_branch_planes(W)
    rng = np.random.default_rng(12345)
    for br, vzs in ((G.M.BRANCH_MINUS, rng.uniform(-3.0, -0.5, 300)),
                    (G.M.BRANCH_ZERO, np.zeros(300)),
                    (G.M.BRANCH_PLUS, rng.uniform(0.5, 6.0, 300))):
        vhs = rng.uniform(0.0, 15.0, 300)
        p = G.M.gong_power_vec(vhs, vzs, W)
        for a, c, b in planes[br]:
            margin = p - (a * vhs + c * vzs + b)
            assert float(np.min(margin)) >= -1e-9, (br, a, c, b, float(np.min(margin)))


def test_frozen_tight_support_plane_interval_certified():
    # (a,c,beta)=(4,50,152.43) is the tightest frozen 20-plane support;
    # interval B&B at W=20 must reproduce a lower bound at least beta.
    a, c, beta = 4.0, 50.0, 152.43
    vals = [G.M._certified_beta(20.0, a, c, br, tol=1e-4)
            for br in (G.M.BRANCH_MINUS, G.M.BRANCH_ZERO, G.M.BRANCH_PLUS)]
    assert min(vals) >= beta - 1e-9, (vals, beta)
