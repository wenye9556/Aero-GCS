# -*- coding: utf-8 -*-
"""Tests for the online load-depth-flow certificate and its lazy updates."""
import itertools
import json
import math
import sys

import numpy as np
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs.depth_flow_bounds import (  # noqa: E402
    Q_MAX_G, LazyArcLowerBounds, OnlineDepthFlowCertificate,
    best_affine_floor_lazy,
    _add_cut, _gurobi_model, _separate_rounded_cuts,
    best_affine_floor, floor_index, solve_depth_flow_bound,
    _solve_scipy_lp)
from aero_gcs.online import OnlineArcOracle, buildings_from_data  # noqa: E402

DATA = ROOT / "data" / "instances" / "singapore_marinabay_10nodes.json"


def _load():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    return data["customers"], buildings_from_data(data)


def test_online_depth_flow_is_valid_and_bounds_replay_ub():
    cust, blds = _load()
    orc = OnlineArcOracle(cust, blds, planner_mode="visibility_height",
                          planner_kwargs=dict(profile_mode="fast",
                                              max_layers=1, n_segments=40))
    exact = json.loads((ROOT / "results/logs/verify_online_sg10.json")
                       .read_text(encoding="utf-8"))
    routes = exact["exact_routes"]
    ub = sum(orc.replay_route(r)["total_J"] for r in routes)
    cert = OnlineDepthFlowCertificate(cust, K=2, q_steps=21,
                                      max_cuts=8, cut_rounds=1,
                                      refine_rounds=1, cvb_budget=0)
    cert.attach_buildings(blds)
    res = cert.solve()
    assert res.status == 0
    assert 0.0 <= res.lb_safe_J <= ub + 1e-6
    assert res.lb_J >= 0.0
    # A single LP solve is already a valid bound; added cuts/refinements may
    # only raise it (up to solver tolerance).
    assert res.lb_rounds[-1] >= res.lb_rounds[0] - 1e-3
    assert res.num_vars > 0 and res.num_x > 0


def test_lazy_lower_bound_updates_are_admissible_and_monotone():
    cust, _ = _load()
    B = LazyArcLowerBounds(cust, q_steps=21)
    static = B.get(0, 1, 10)
    assert B.queries == 1
    assert B.get(0, 1, 10) == static and B.cache_hits == 1
    B.refine_universal_key(0, 1, 10)
    up = B.get(0, 1, 10)
    assert up >= static - 1e-9
    # Repeating a refinement can never lower the stored admissible value.
    B.refine_universal_key(0, 1, 10)
    assert B.get(0, 1, 10) >= up - 1e-9


def test_lazy_refinement_does_not_decrease_certificate():
    cust, blds = _load()
    base = OnlineDepthFlowCertificate(cust, K=2, q_steps=21,
                                      max_cuts=0, cut_rounds=1,
                                      refine_rounds=0, cvb_budget=0)
    base.attach_buildings(blds)
    r0 = base.solve()
    tight = OnlineDepthFlowCertificate(cust, K=2, q_steps=21,
                                       max_cuts=8, cut_rounds=2,
                                       refine_rounds=1, cvb_budget=12)
    tight.attach_buildings(blds)
    r1 = tight.solve()
    assert r0.status == 0 and r1.status == 0
    assert r1.lb_safe_J >= r0.lb_safe_J - 1e-2
    assert r1.stats["refine_rounds_run"] == 1
    assert r1.stats["cvb_queries"] > 0


def _make_customers(demands_g):
    return [{"id": 0, "demand_kg": 0.0, "pos": [0.0, 0.0, 0.0],
             "service_time_s": 0.0}] + [
        {"id": i + 1, "demand_kg": d / 1000.0, "pos": [float(i + 1), 0.0, 0.0],
         "service_time_s": 0.0}
        for i, d in enumerate(demands_g)
    ]


def _make_tensor(n, anchors, seed=0):
    rng = np.random.default_rng(seed)
    T = np.zeros((n, n, len(anchors)), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            base = 5000.0 + 500.0 * rng.random()
            slope = 5.0 + 0.5 * rng.random()
            T[i, j, :] = base + slope * anchors
    return T


def test_floor_index_and_affine_floor_random():
    rng = np.random.default_rng(1)
    for m in (11, 21, 41):
        anchors = np.linspace(0.0, Q_MAX_G, m)
        assert floor_index(Q_MAX_G, anchors) == m - 1
        assert floor_index(-1.0, anchors) == 0
        for _ in range(50):
            vals = np.sort(rng.uniform(0.0, 50000.0, m))
            qlo = float(rng.uniform(0.0, 900.0))
            qhi = float(rng.uniform(qlo + 1.0, Q_MAX_G))
            a, b = best_affine_floor(vals, qlo, qhi, anchors)
            assert a >= -1e-12 and b >= -1e-12
            for q in np.linspace(qlo, qhi, 401):
                floor_q = vals[floor_index(q, anchors)]
                assert a + b * q <= floor_q + 1e-6 * max(1.0, floor_q)


def test_affine_floor_truncated_top_is_conservative():
    anchors = np.array([0.0, 100.0, 200.0])
    vals = np.array([100.0, 200.0, 300.0])
    a, b = best_affine_floor(vals, 0.0, 500.0, anchors)
    assert a + b * 500.0 <= 300.0 + 1e-9


def _route_cost_floor(seq, T, dem, anchors):
    load = sum(dem[v] for v in seq[1:-1])
    c = 0.0
    for s in range(len(seq) - 1):
        i, j = seq[s], seq[s + 1]
        if j == 0:
            c += float(T[i, 0, floor_index(0.0, anchors)])
        else:
            c += float(T[i, j, floor_index(load, anchors)])
            load -= dem[j]
    return c


def _brute_route_floor(customers, T, anchors, K):
    """Exact minimum over all capacity-feasible partitions into <=K routes."""
    n = len(customers)
    dem = [int(round(c["demand_kg"] * 1000.0)) for c in customers]
    cache = {}

    def best_partition(remaining, max_routes):
        if not remaining:
            return 0.0
        if max_routes <= 0:
            return math.inf
        key = (tuple(remaining), max_routes)
        if key in cache:
            return cache[key]
        first = remaining[0]
        rest = remaining[1:]
        out = math.inf
        for r in range(len(rest) + 1):
            for comb in itertools.combinations(rest, r):
                subset = [first] + list(comb)
                if sum(dem[v] for v in subset) > Q_MAX_G:
                    continue
                rem2 = tuple(v for v in rest if v not in comb)
                for perm in itertools.permutations(subset):
                    rc = _route_cost_floor([0] + list(perm) + [0], T, dem, anchors)
                    cand = rc + best_partition(list(rem2), max_routes - 1)
                    if cand < out:
                        out = cand
        cache[key] = out
        return out

    return best_partition(list(range(1, n)), K)


def test_depth_flow_bound_is_below_exact_route_floor_and_scipy_matches():
    customers = _make_customers([300, 400, 250])
    anchors = np.linspace(0.0, Q_MAX_G, 11)
    T = _make_tensor(len(customers), anchors, seed=7)
    brute = _brute_route_floor(customers, T, anchors, K=2)
    res = solve_depth_flow_bound(
        T, customers, K=2, anchors_g=anchors, max_rounds=0,
        use_cuts=False, threads=1, time_limit=30)
    assert res["bound_J"] <= brute + 1e-3
    from aero_gcs.depth_flow_bounds import _solve_scipy_lp
    sc = _solve_scipy_lp(T, customers, 2, anchors, time_limit=30)
    assert sc.status == 0 and sc.fun is not None
    assert abs(float(sc.fun) - res["objective_J"]) <= 1e-4 * max(1.0, abs(res["objective_J"]))


def test_rounded_capacity_cuts_preserve_valid_bound():
    pytest.importorskip("gurobipy")
    customers = _make_customers([500, 550, 300, 400])
    anchors = np.linspace(0.0, Q_MAX_G, 11)
    T = _make_tensor(len(customers), anchors, seed=11)
    brute = _brute_route_floor(customers, T, anchors, K=3)
    base = solve_depth_flow_bound(
        T, customers, K=3, anchors_g=anchors, max_rounds=0,
        use_cuts=False, threads=1, time_limit=30)
    cut = solve_depth_flow_bound(
        T, customers, K=3, anchors_g=anchors, max_rounds=4,
        max_per_level=2, max_cuts=30, threads=1, time_limit=30)
    assert cut["bound_J"] <= brute + 1e-3
    assert cut["bound_J"] >= base["bound_J"] - 1e-3


def test_rounded_capacity_separation_finds_violated_cuts():
    pytest.importorskip("gurobipy")
    dem = [0, 600, 600, 500, 500]
    n = 5
    z = {(0, 1): 0.5, (2, 1): 0.5, (0, 2): 0.5, (1, 2): 0.5,
         (0, 3): 0.5, (4, 3): 0.5, (0, 4): 0.5, (3, 4): 0.5}
    cuts = _separate_rounded_cuts(
        z, dem, n, max_per_level=3, time_limit=10.0, threads=1)
    assert cuts, "separator must find at least one violated rounded cut"
    assert cuts.get((1, 2)) == 2
    for S, rhs in cuts.items():
        dS = sum(dem[j] for j in S)
        assert rhs == math.ceil(dS / Q_MAX_G - 1e-12)
        zin = sum(v for (i, j), v in z.items()
                  if j in S and i not in S)
        assert zin < rhs - 1e-6, "returned cut must be violated at z"


def test_add_rounded_cut_inserts_row():
    pytest.importorskip("gurobipy")
    customers = _make_customers([600, 600, 500, 500])
    anchors = np.linspace(0.0, Q_MAX_G, 11)
    T = _make_tensor(len(customers), anchors, seed=3)
    mod = _gurobi_model(T, customers, K=3, anchors=anchors,
                        threads=1, verbose=False)
    n0 = mod["model"].NumConstrs
    _add_cut(mod, (1, 2), 2)
    assert mod["model"].NumConstrs == n0 + 1


def test_lazy_affine_floor_is_valid_on_real_arcs():
    cust, _ = _load()
    B = LazyArcLowerBounds(cust, q_steps=21)
    anchors = np.asarray(B.anchors, dtype=float)
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        for qlo, qhi in [(0.0, 300.0), (100.0, 700.0), (500.0, Q_MAX_G)]:
            a, b = best_affine_floor_lazy(B, i, j, qlo, qhi)
            assert a >= -1e-12 and b >= -1e-12
            tilt = B.payload_tilt(i, j)
            assert tilt > 0.0
            for q in np.linspace(qlo, qhi, 101):
                k = floor_index(q, anchors)
                target = max(0.0, B.get(i, j, k) +
                             tilt * max(0.0, q - float(anchors[k])))
                assert a + b * q <= target + 1e-6 * max(1.0, target)


def test_online_certificate_endpoint_windows_are_lazy():
    cust, blds = _load()
    cert = OnlineDepthFlowCertificate(cust, K=2, q_steps=11,
                                      max_cuts=0, cut_rounds=0,
                                      refine_rounds=0, cvb_budget=0,
                                      threads=1)
    cert.attach_buildings(blds)
    assert cert.bounds._endpoint_v is None
    assert cert.bounds._buildings
    res = cert.solve()
    assert res.status == 0
    assert cert.bounds._endpoint_v is not None
    assert len(cert.bounds._endpoint_v) == len(cust)


def test_payload_tilt_slope_constants_are_conservative():
    import numpy as np
    from aero_gcs import physics as M
    from aero_gcs.constants import AERO_GROUND_TRUTH
    from aero_gcs.depth_flow_bounds import LAM_FL, LAM_HOV
    assert 1.5 * AERO_GROUND_TRUTH["k_sum"] * (20.0 ** 0.5) >= LAM_HOV
    vhs = np.linspace(0.0, 15.0, 7)
    vzs = np.concatenate([np.linspace(-3.0, -0.5, 4),
                          np.linspace(0.5, 6.0, 5)])
    for W in (20.0, 25.0, 30.0):
        h = 1e-4
        hi = min(30.0, W + h)
        lo = max(20.0, W - h)
        for vh in vhs:
            for vz in vzs:
                d = (M.evaluate_gong_power(float(vh), float(vz), hi) -
                     M.evaluate_gong_power(float(vh), float(vz), lo)) / (hi - lo)
                assert d >= LAM_FL - 1e-6
