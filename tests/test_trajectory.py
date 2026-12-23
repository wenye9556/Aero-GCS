#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the online obstacle-coupled trajectory planner and lazy oracle.

Run directly:
    PYTHONPATH=src python tests/test_trajectory.py
or with pytest:
    PYTHONPATH=src pytest tests/test_trajectory.py -q
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from aero_gcs import engine as G
from aero_gcs import height_profile as HP
from aero_gcs import physics as M
from aero_gcs.online import OnlineArcOracle, buildings_from_data
from aero_gcs.trajectory import (VisibilityHeightPlanner, _polyline_length,
                                 _point_at_s)


def _load(rel):
    return json.loads(open(os.path.join(ROOT, "data", "instances", rel),
                           encoding="utf-8").read())


def test_realization_physically_flyable():
    res = HP.continuous_height_energy(
        200.0, 10.0, 10.0, [(70.0, 130.0, 50.0)], 25.0, n_segments=60)
    real = HP.realize_height_profile(res, clearance=res.clearance_profile)
    assert real.feasible
    assert real.margin >= -1e-5
    assert real.energy >= res.energy - 1e-3 * max(1.0, res.energy)
    assert abs(real.energy - res.energy) <= 1e-3 * max(1.0, res.energy)
    # Every realized slope must lie in the feasible slope set (not VRS dead zone).
    for seg in real.segments:
        if seg.kind != "horizontal":
            continue
        r = seg.slope
        assert abs(r) < 1e-9 or abs(r) >= HP.R_DEAD - 1e-9
        assert HP.R_MIN - 1e-9 <= r <= HP.R_MAX + 1e-9


def test_fast_and_lp_planner_explicit_feasible_trajectory():
    data = _load("singapore_marinabay_10nodes.json")
    cust = data["customers"]
    orc = OnlineArcOracle(cust, buildings_from_data(data),
                          use_optimal_speed=True, planner_mode="legacy").oracle
    p1, p2 = cust[1]["pos"], cust[5]["pos"]
    for mode in ("fast", "lp"):
        pl = VisibilityHeightPlanner(orc, n_segments=40, max_layers=1,
                                     use_layered=True, profile_mode=mode)
        r = pl.plan(p1, p2, 0.5, cache_key=(1, 5))
        assert r.feasible, r.stats
        assert r.cost_lb <= r.cost_ub + 1e-3 * max(1.0, r.cost_ub)
        assert len(r.polyline_3d) >= 2
        assert abs(r.polyline_3d[0][2] - p1[2]) < 1e-6
        assert abs(r.polyline_3d[-1][2] - p2[2]) < 1e-6
        # Dense clearance validation of the realized horizontal profile.
        prog = r.profile
        assert prog is not None
        L = _polyline_length(r.path_xy)
        clear = HP.clearance_from_oracle_path(orc, r.path_xy)
        ss = np.linspace(0.0, L, 200)
        hs = np.asarray(clear.value_at(ss), dtype=float)
        zs = np.asarray(prog.height_at(ss), dtype=float)
        assert np.min(zs - hs) >= -2e-4, (mode, float(np.min(zs - hs)))
        # Load monotonicity of the realized UB and LB channels.
        r2 = pl.plan(p1, p2, 0.9, cache_key=(1, 5))
        assert r2.cost_ub >= r.cost_ub - 1e-6
        assert r2.cost_lb >= r.cost_lb - 1e-6


def test_layered_active_obstacle_path():
    # Two inflated blocks; an active subset containing only the first must
    # route around the first while being allowed to cross the second.
    blds = [
        {"id": "a", "polygon": [(-15, -12), (-15, 12), (15, 12), (15, -12)],
         "z_max": 80.0},
        {"id": "b", "polygon": [(40, -8), (40, 8), (65, 8), (65, -8)],
         "z_max": 20.0},
    ]
    orc = M.TangentOracle3D(blds, h_safe=5.0, safety_margin_2d=1.0)
    pl = VisibilityHeightPlanner(orc, n_segments=40, max_layers=1,
                                 profile_mode="fast")
    p1, p2 = (-80.0, 0.0), (100.0, 0.0)
    path = pl._visibility_path((p1[0], p1[1]), (p2[0], p2[1]), [0, 1])
    assert path is not None and len(path) >= 3
    # The path must not enter the interior of either inflated footprint.
    from shapely.geometry import LineString
    for k in range(2):
        poly = orc._infl_poly(k)
        for a, b in zip(path[:-1], path[1:]):
            assert LineString([a, b]).relate(poly)[0] != "1"
    # With only block 0 active, the path may cross block 1 and should be no
    # longer than the path that avoids both blocks.
    path_a = pl._visibility_path((p1[0], p1[1]), (p2[0], p2[1]), [0])
    assert path_a is not None
    assert _polyline_length(path_a) <= _polyline_length(path) + 1e-6


def test_lazy_oracle_cost_channels_and_floor_bound():
    data = _load("shenzhen_futian_10nodes.json")
    cust = data["customers"]
    orc = OnlineArcOracle(cust, buildings_from_data(data),
                          use_optimal_speed=True, planner_mode="visibility_height",
                          planner_kwargs=dict(profile_mode="fast", max_layers=0))
    lb_t = G._build_lower_bound_tensor(cust, q_steps=G.Q_STEPS)
    dem = np.zeros(len(cust), dtype=np.int64)
    for c in cust:
        dem[c["id"]] = int(round(c.get("demand_kg", 0.0) * 1000.0))
    costs = G.OracleArcCosts(orc, lb_t, dem, dynamic_payload=True)
    assert costs.floor_interp
    # Floor-anchor lower bound must never exceed exact oracle arc cost.
    for k in range(0, G.Q_STEPS, 3):
        load_g = int(round(k / (G.Q_STEPS - 1) * 1000.0 * 1.019))
        lb = costs.cost(1, 2, load_g)
        ex = orc.arc_energy(1, 2, load_g)
        assert lb <= ex + 1e-4, (k, lb, ex)
    # Exact route cost matches the oracle replay total (flight + hover).
    route = [0, 1, 3, 2, 0]
    total = costs.route_cost(route)
    rep = orc.replay_route(route)
    assert abs(total - rep["total_J"]) <= 1e-5 * max(1.0, total)
    # Querying exact costs must keep the lower-bound table admissible.
    for k in range(0, G.Q_STEPS, 2):
        load_g = int(round(k / (G.Q_STEPS - 1) * 1000.0 * 1.019))
        assert costs.cost(1, 2, load_g) <= orc.arc_energy(1, 2, load_g) + 1e-3
    assert costs._exact_arc_queries > 0


def test_height_profile_polyline_clearance_smoke():
    data = _load("singapore_marinabay_10nodes.json")
    cust = data["customers"]
    orc = M.TangentOracle3D(buildings_from_data(data), h_safe=5.0,
                            safety_margin_2d=1.0)
    pts = [cust[1]["pos"][:2], (cust[1]["pos"][0] + 50.0, cust[1]["pos"][1] + 20.0),
           cust[2]["pos"][:2]]
    prof = HP.clearance_from_oracle_path(orc, pts)
    assert abs(prof.L - _polyline_length(pts)) < 1e-6
    assert prof.max_height() >= 0.0


def test_oracle_monotonicity_all_arcs_10nodes():
    qs = np.linspace(0.0, 1.019, 11)
    for city in ("singapore_marinabay", "shenzhen_futian", "shanghai_lujiazui"):
        data = _load(f"{city}_10nodes.json")
        cust = data["customers"]
        orc = OnlineArcOracle(cust, buildings_from_data(data),
                              use_optimal_speed=True,
                              planner_mode="visibility_height",
                              planner_kwargs=dict(profile_mode="fast",
                                                  max_layers=1, n_segments=40))
        for i in range(1, len(cust)):
            for j in range(1, len(cust)):
                if i == j:
                    continue
                vals = [orc.arc_energy_q(i, j, float(q)) for q in qs]
                d = np.diff(vals)
                assert float(np.min(d)) >= -1e-6 * max(1.0, max(vals)), (
                    city, i, j, float(np.min(d)))


def test_planner_3d_solid_clearance_sample():
    from aero_gcs.trajectory import validate_polyline_3d_solid
    for city, n in (("singapore_marinabay", 10),
                    ("shanghai_lujiazui", 60),
                    ("shenzhen_futian", 90)):
        data = _load(f"{city}_{n}nodes.json")
        cust = data["customers"]
        orc = OnlineArcOracle(cust, buildings_from_data(data),
                              use_optimal_speed=True)
        rng = np.random.default_rng(7)
        pairs = [(1, 2), (2, 3), (3, 1)]
        if len(cust) > 10:
            for _ in range(12):
                i, j = rng.choice(range(1, len(cust)), size=2, replace=False)
                pairs.append((int(i), int(j)))
        for i, j in pairs:
            tr = orc.evaluate_trajectory(int(i), int(j), 0.5)
            assert tr.feasible
            ok, margin = validate_polyline_3d_solid(tr.polyline_3d, orc.oracle)
            assert ok, (city, n, i, j, tr.branch, margin)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
