#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the height-layered continuous 3D trajectory planner."""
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

from aero_gcs import height_profile as HP  # noqa: E402
from aero_gcs import physics as M  # noqa: E402
from aero_gcs.trajectory import (VisibilityHeightPlanner,  # noqa: E402
                                 validate_polyline_3d_solid)


def _dense_synthetic_oracle():
    """Dense corridor with a rooftop endpoint inside the host footprint."""
    blds = [
        {"id": "host", "polygon": [(-15, -15), (15, -15), (15, 15), (-15, 15)],
         "z_max": 20.0},
        {"id": "tower", "polygon": [(60, -15), (90, -15), (90, 15), (60, 15)],
         "z_max": 100.0},
    ]
    for k in range(20):
        x = 20 + 5 * k
        for side, y in enumerate((35 + (10 if k % 2 else 0),
                                  -35 - (10 if k % 2 else 0))):
            blds.append({
                "id": f"low{k}_{side}",
                "polygon": [(x - 2, y - 2), (x + 2, y - 2),
                            (x + 2, y + 2), (x - 2, y + 2)],
                "z_max": 10.0})
    return M.TangentOracle3D(blds, h_safe=5.0, safety_margin_2d=1.0)


def test_height_layers_lifted_endpoint_beats_legacy():
    """When the host footprint contains an endpoint, the layer planner is
    able to leave it and bypass a tall tower instead of climbing over it."""
    orc = _dense_synthetic_oracle()
    p1 = (0.0, 0.0, 26.0)
    p2 = (200.0, 0.0, 5.0)
    legacy = VisibilityHeightPlanner(
        orc, n_segments=40, profile_mode="lp", candidate_mode="legacy",
        max_layers=1, use_layered=True)
    layered = VisibilityHeightPlanner(
        orc, n_segments=40, profile_mode="lp", candidate_mode="height_layers",
        lp_top_k=3)
    r_old = legacy.plan(p1, p2, 0.5, cache_key=(1, 2))
    r_new = layered.plan(p1, p2, 0.5, cache_key=(1, 2))
    assert r_old.feasible and r_new.feasible
    assert r_new.cost_ub < 0.5 * r_old.cost_ub
    assert r_new.branch == "bypass"
    ok, _ = validate_polyline_3d_solid(r_new.polyline_3d, orc)
    assert ok
    # Exact breakpoint clearance check of the returned profile.
    L = sum(math.hypot(r_new.path_xy[k + 1][0] - r_new.path_xy[k][0],
                       r_new.path_xy[k + 1][1] - r_new.path_xy[k][1])
            for k in range(len(r_new.path_xy) - 1))
    clear = HP.clearance_from_oracle_path(orc, r_new.path_xy)
    ss = np.unique(np.concatenate([
        np.linspace(0.0, L, 200), np.asarray(clear.breakpoints, dtype=float)]))
    zs = np.asarray(r_new.profile.height_at(ss), dtype=float)
    hs = np.asarray(clear.value_at(ss), dtype=float)
    assert float(np.min(zs - hs)) >= -2e-4


def test_height_layers_payload_monotone_and_cache():
    orc = _dense_synthetic_oracle()
    pl = VisibilityHeightPlanner(
        orc, n_segments=40, profile_mode="fast",
        candidate_mode="height_layers", lp_top_k=2)
    p1 = (0.0, 0.0, 26.0)
    p2 = (200.0, 0.0, 5.0)
    e = [pl.plan(p1, p2, q, cache_key=(1, 2)).cost_ub
         for q in (0.0, 0.2, 0.5, 0.8, 1.0)]
    assert all(e[k + 1] >= e[k] - 1e-6 * max(1.0, e[k]) for k in range(len(e) - 1))
    # Second call reuses the layer cache (path set stable).
    r = pl.plan(p1, p2, 0.5, cache_key=(1, 2))
    assert r.feasible and r.path_xy is not None


def test_height_layers_real_dense_arc():
    data = json.loads(open(os.path.join(ROOT, "data", "instances",
                                        "shenzhen_futian_60nodes.json"),
                           encoding="utf-8").read())
    orc = M.TangentOracle3D(
        [{"id": b.get("id"), "polygon": b.get("polygon", b.get("vertices")),
          "z_max": b.get("z_max", b.get("height"))}
         for b in data["buildings"]],
        h_safe=5.0, safety_margin_2d=1.0)
    pos = {int(c["id"]): tuple(c["pos"]) for c in data["customers"]}
    p1, p2 = pos[15], pos[29]
    pl = VisibilityHeightPlanner(
        orc, n_segments=60, profile_mode="lp",
        candidate_mode="height_layers", lp_top_k=3)
    r = pl.plan(p1, p2, 1.0, cache_key=(15, 29))
    assert r.feasible and r.cost_ub < 20000.0  # legacy direct overtop ~183 kJ
    ok, _ = validate_polyline_3d_solid(r.polyline_3d, orc)
    assert ok
    assert r.clearance_margin >= -1e-4


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
