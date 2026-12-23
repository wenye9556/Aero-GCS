#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the online arc oracle and 2D-with-hover reference grid."""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import online, physics as M  # noqa: E402


def test_online_oracle_matches_direct_physics():
    data = json.loads((ROOT / "data/instances/singapore_marinabay_10nodes.json").read_text(encoding="utf-8"))
    cust = data["customers"]
    orc = online.OnlineArcOracle(cust, online.buildings_from_data(data), use_optimal_speed=True)
    for i, j in [(0, 1), (1, 2), (2, 0), (3, 4)]:
        for qkg in (0.0, 0.2, 0.5, 1.019):
            branch, lb, ub = orc.evaluate_flight(i, j, qkg)
            W = M.ENV_CONSTANTS["W_min"] + qkg * M.ENV_CONSTANTS["g"]
            hov = M.compute_bemt_power(0, 0, W) * cust[j].get("service_time_s", 0.0) if j != 0 else 0.0
            assert abs(orc.arc_energy(i, j, int(round(qkg * 1000))) - (ub + hov)) < 1e-6
            assert lb <= ub + 1e-5


def test_online_grid_monotone_and_route_cost_consistency():
    data = json.loads((ROOT / "data/instances/singapore_marinabay_10nodes.json").read_text(encoding="utf-8"))
    cust = data["customers"]
    T = online.build_online_tensor(cust, data, q_steps=21, processes=1)
    assert T.shape == (len(cust), len(cust), 21)
    # monotone along load for every arc (except diagonal)
    d = np.diff(T, axis=2)
    assert np.all(d >= -1e-5)
    orc = online.OnlineArcOracle(cust, online.buildings_from_data(data))
    route = [0, 1, 2, 3, 0]
    load = sum(orc.dem[u] for u in route[1:-1])
    tot = 0.0
    for t in range(len(route) - 1):
        u, v = route[t], route[t + 1]
        tot += orc.arc_energy(u, v, load)
        if v != 0:
            load -= int(orc.dem[v])
    assert abs(orc.route_cost(route) - tot) < 1e-6


def test_planar_tensor_includes_hover_like_3d():
    data = json.loads((ROOT / "data/instances/singapore_marinabay_10nodes.json").read_text(encoding="utf-8"))
    cust = data["customers"]
    Tpl = online.build_planar_tensor(cust, q_steps=21)
    # planar arc cost = level-flight energy + same pre-release hover at dest
    for i, j in [(0, 1), (1, 2)]:
        pos = [tuple(c["pos"]) for c in cust]
        dxy = math.hypot(pos[j][0] - pos[i][0], pos[j][1] - pos[i][1])
        for qi in (0, 10, 20):
            qkg = qi * float(M.ENV_CONSTANTS["Q_max"]) / 20.0
            W = M.ENV_CONSTANTS["W_min"] + qkg * M.ENV_CONSTANTS["g"]
            expect = M.optimal_profile_energy(dxy, 0.0, 0.0, W)
            if j != 0:
                expect += M.compute_bemt_power(0, 0, W) * cust[j].get("service_time_s", 0.0)
            assert abs(Tpl[i, j, qi] - expect) < 1e-6


if __name__ == "__main__":
    test_online_oracle_matches_direct_physics()
    test_online_grid_monotone_and_route_cost_consistency()
    test_planar_tensor_includes_hover_like_3d()
    print("test_online_oracle PASS")
