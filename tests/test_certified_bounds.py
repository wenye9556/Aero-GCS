#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Soundness and tightening tests for certified continuous-path bounds."""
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

from aero_gcs import physics as M  # noqa: E402
from aero_gcs.certified_bounds import (certified_arc_lb,  # noqa: E402
                                       fast_geodesic_lb,
                                       split_branch_lp)
from aero_gcs.constants import ENV_CONSTANTS  # noqa: E402
from aero_gcs.online import _clean_buildings  # noqa: E402
from aero_gcs.trajectory import VisibilityHeightPlanner  # noqa: E402


def _load(city, n=60):
    data = json.loads(open(os.path.join(ROOT, "data", "instances",
                                        f"{city}_{n}nodes.json"),
                           encoding="utf-8").read())
    orc = M.TangentOracle3D(_clean_buildings(data))
    pos = {int(c["id"]): tuple(c["pos"]) for c in data["customers"]}
    return data, orc, pos


def test_split_lp_tighter_with_mandatory_vertical():
    W = 29.81
    base = M._branch_lp_certified(120.0, -20.0, W, 25.0, 30.0)
    split = split_branch_lp(120.0, -20.0, W, 25.0, 30.0,
                            v_start=10.0, v_end=5.0)
    assert split >= base - 1e-2
    # With no mandatory vertical, the pitch-aware split solver remains a valid
    # (and usually tighter) lower bound than the unsplit branch LP.
    same = split_branch_lp(120.0, -20.0, W, 25.0, 30.0, 0.0, 0.0)
    assert same >= base - 1e-2


def test_fast_geodesic_is_conservative_and_close():
    from shapely.geometry import box
    polys = [box(-12, -15, 12, 15), box(40, -10, 65, 10)]
    p1, p2 = (-80.0, 0.0), (100.0, 0.0)
    fast, _ = fast_geodesic_lb(p1, p2, polys)
    # No obstacle: exact direct distance.
    direct, _ = fast_geodesic_lb(p1, p2, [])
    assert abs(direct - 180.0) < 1e-9
    # Must be a lower bound for the exact geodesic (here 180 + detour).
    orc = M.TangentOracle3D([], h_safe=5.0, safety_margin_2d=1.0)
    exact = orc._geodesic_outside_union(p1, p2, polys)
    assert fast <= exact + 1e-6
    assert fast >= exact - 1e-3 * max(1.0, exact)


def test_certified_lb_is_admissible_and_tightens_forced_endpoint():
    data, orc, pos = _load("shanghai_lujiazui")
    p1, p2 = pos[41], pos[40]
    W = ENV_CONSTANTS["W_min"] + ENV_CONSTANTS["g"]
    pl = VisibilityHeightPlanner(
        orc, n_segments=50, profile_mode="lp",
        candidate_mode="height_layers", lp_top_k=0)
    tr = pl.plan(p1, p2, 1.0, cache_key=(41, 40))
    assert tr.feasible
    res = certified_arc_lb(orc, p1, p2, W, detail=True,
                           max_buildings=40, corridor_pad=200.0)
    assert res["lb"] <= tr.cost_ub + 1e-3
    # Mandatory terminal climb at a roof-enclosed endpoint must raise the
    # bound above the old obstacle cut.
    assert res["v_start"] > 0.0
    assert res["lb"] > res["old"] + 1.0
    assert res["lb"] > res["base"]


def test_certified_lb_real_arc_valid():
    data, orc, pos = _load("shenzhen_futian")
    p1, p2 = pos[15], pos[29]
    W = ENV_CONSTANTS["W_min"] + ENV_CONSTANTS["g"]
    lb = certified_arc_lb(orc, p1, p2, W, max_buildings=24,
                          corridor_pad=140.0)
    assert math.isfinite(lb) and 0.0 < lb < 10000.0  # feasible UB ~10.1 kJ


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
