# -*- coding: utf-8 -*-
"""Online-compliance tests: lazy geometry, query-only caches, no precompute path."""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs.online import OnlineArcOracle, buildings_from_data  # noqa: E402

FORBIDDEN_PRECOMPUTE = {
    "build_online_tensor", "build_online_lower_bound_tensor",
    "build_obstacle_lower_bound_grid", "build_physical_tensor",
    "_build_lower_bound_tensor", "build_planar_tensor",
}


def _called_names(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                out.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                out.add(node.func.attr)
    return out


def test_production_files_do_not_call_tensor_or_grid_builders():
    for rel in ("src/aero_gcs/depth_flow_bounds.py",
                "scripts/certify_large_continuous.py",
                "src/aero_gcs/online.py"):
        names = _called_names(ROOT / rel)
        bad = names & FORBIDDEN_PRECOMPUTE
        # online.py keeps isolated historical helpers; production modules must
        # not call them.  online.py itself may define but not call builders.
        if rel.endswith("online.py"):
            assert "evaluate_trajectory" in names
            continue
        assert not bad, f"{rel} calls forbidden precompute functions: {bad}"


def test_geometry_and_caches_are_lazy_until_first_query():
    data = json.loads((ROOT / "data/instances/singapore_marinabay_10nodes.json")
                      .read_text(encoding="utf-8"))
    cust, blds = data["customers"], buildings_from_data(data)
    orc = OnlineArcOracle(cust, blds, planner_mode="visibility_height",
                          planner_kwargs=dict(profile_mode="fast",
                                              max_layers=1, n_segments=40))
    # Instance loading must not build raw polygons / STRtree.
    assert orc.oracle._raw_polys is None
    assert orc.oracle._raw_tree is None
    assert not orc._energy_cache and not orc._traj_cache and not orc._branch_cache
    # First actual query builds geometry and caches only that query.
    res = orc.evaluate_trajectory(0, 1, 0.5)
    assert res.feasible and len(res.polyline_3d) >= 2
    assert orc.oracle._raw_polys is not None
    assert len(orc._traj_cache) == 1
    assert len(orc._energy_cache) == 0
    orc.evaluate_flight(0, 1, 0.5)
    assert len(orc._branch_cache) == 1
    assert orc._arc_calls == 1
    # Second request is served entirely from the in-memory query cache.
    orc.evaluate_flight(0, 1, 0.5)
    assert orc._arc_calls == 1
    assert len(orc._energy_cache) == 0


def test_no_precomputed_tensor_artifacts_in_release_tree():
    bad = [p for p in ROOT.rglob("*.npy") if ".git" not in p.parts]
    assert not bad
    # No arc/trajectory/energy table file names in the active tree.
    for pat in ("*cost*tensor*", "*arc*table*", "*energy*table*"):
        hits = [p for p in ROOT.rglob(pat)
                if ".git" not in p.parts and p.is_file()]
        assert not hits, hits
