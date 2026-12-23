#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the continuous-height energy-optimal profile prototype.

Run directly:
    python tests/test_height_profile.py
or with pytest:
    pytest tests/test_height_profile.py -q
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

from aero_gcs import height_profile as HP
from aero_gcs import physics as M
from aero_gcs.online import _clean_buildings


def _gong_level(vh: float, W: float) -> float:
    return float(M.gong_power_vec(vh, 0.0, W))


def test_psi_dead_zone_and_envelope_basics():
    W = 25.0
    # Level flight psi(0) is attained at vh=15 (all from physics BEMT).
    psi0 = HP.psi(0.0, W)
    assert abs(psi0 - _gong_level(15.0, W) / 15.0) < 1e-9

    # VRS dead zone and angle/velocity bounds: psi = +inf infeasible.
    for r in (0.02, -0.02, 0.0333, -0.0333, 0.5, -0.4):
        assert math.isinf(HP.psi(r, W)), f"expected infeasible psi at r={r}"
    # Dead-zone endpoints and angle limits are finite.
    for r in (HP.R_MIN, -HP.R_DEAD, HP.R_DEAD, HP.R_MAX):
        assert math.isfinite(HP.psi(r, W)), f"expected finite psi at r={r}"

    # Feasible vh interval respects the vz envelope.
    lo, hi = HP.feasible_vh_interval(0.1)
    assert abs(lo - 0.5 / 0.1) < 1e-12
    assert abs(hi - 15.0) < 1e-12
    lo, hi = HP.feasible_vh_interval(-0.3)
    assert abs(lo - 0.5 / 0.3) < 1e-12
    assert abs(hi - 3.0 / 0.3) < 1e-12
    assert HP.feasible_vh_interval(0.01) is None

    # Pure vertical energy rates.
    beta_up, beta_dn, vz_up, vz_dn = HP.vertical_energy_rates(W)
    assert beta_up > 0.0 and beta_dn > 0.0
    assert 0.5 <= vz_up <= 6.0
    assert -3.0 <= vz_dn <= -0.5
    P_up = float(M.evaluate_gong_power(0.0, vz_up, W))
    assert abs(P_up / vz_up - beta_up) <= 1e-7 * beta_up

    env = HP.get_psi_envelope(W)
    assert abs(float(env.psi_star(0.0)) - psi0) < 1e-12
    assert np.all(np.diff(env.line_slopes) >= -1e-9), "envelope must be convex"
    # The approximated convex envelope should never materially exceed psi
    # on feasible slopes (tiny chord interpolation error allowed).
    rs = np.concatenate([
        np.linspace(HP.R_MIN, -HP.R_DEAD, 160),
        np.linspace(HP.R_DEAD, HP.R_MAX, 200),
        [0.0, -0.2, 0.4],
    ])
    ps = np.asarray([HP.psi(float(r), W) for r in rs])
    es = np.asarray(env.psi_star(rs), dtype=float)
    assert np.all(np.isfinite(es))
    max_over = float(np.max(es - ps))
    assert max_over <= 1e-3, f"psi** approximation exceeds psi by {max_over:.3e}"
    # Convex envelope fills the dead zones and lies below psi there.
    assert float(env.psi_star(0.02)) < HP.psi(HP.R_DEAD, W)
    assert float(env.psi_star(1.0 / 30.0)) <= HP.psi(1.0 / 30.0, W) + 1e-6


def test_unobstructed_matches_optimal_profile_energy():
    W = 25.0
    z0 = 50.0
    cases = [
        (100.0, 0.0), (100.0, 5.0), (100.0, 10.0),
        (100.0, -5.0), (100.0, -10.0),
        (300.0, 0.0), (300.0, 5.0), (300.0, -5.0),
    ]
    for L, dz in cases:
        res = HP.continuous_height_energy(
            L, z0, z0 + dz, None, W, n_segments=80)
        assert res.is_feasible(), f"infeasible result for L={L}, dz={dz}"
        assert abs(res.energy - (res.energy_horizontal
                                 + res.energy_vertical_start
                                 + res.energy_vertical_end)) < 1e-8
        e_opt = M.optimal_profile_energy(L, max(dz, 0.0), max(-dz, 0.0), W)
        # Continuous-height convex problem is at least as good as the
        # feasible constant-speed / three-phase reference profile.
        # Allow only LP/envelope numerical tolerance on top.
        tol = 0.02 + 1e-5 * max(1.0, e_opt)
        assert res.energy <= e_opt + tol, (
            f"L={L}, dz={dz}: continuous={res.energy:.4f} > "
            f"optimal_profile_energy={e_opt:.4f} + {tol:.4f}")
        if abs(dz) < 1e-12:
            # Level flight should coincide to machine precision.
            assert abs(res.energy - e_opt) <= 1e-7 * max(1.0, e_opt)
        # Physical polygon endpoints.
        poly = res.full_polyline()
        assert abs(poly[0][0] - 0.0) < 1e-12 and abs(poly[0][1] - z0) < 1e-9
        assert abs(poly[-1][0] - L) < 1e-9
        assert abs(poly[-1][1] - (z0 + dz)) < 1e-9
        # Clearance h=0 respected.
        assert float(np.min(res.z)) >= -1e-7
        # Speed/angle envelope in convexified slope domain.
        assert res.min_slope() >= HP.R_MIN - 1e-6
        assert res.max_slope() <= HP.R_MAX + 1e-6


def test_unobstructed_energy_monotonicity():
    W = 25.0
    z0 = 50.0
    L = 100.0

    # Climb side: energy increases with positive z1-z0.
    e_pos = [HP.continuous_height_energy(L, z0, z0 + d, None, W,
                                         n_segments=80).energy
             for d in (0.0, 5.0, 10.0)]
    assert e_pos[0] < e_pos[1] < e_pos[2]
    # Descent side: energy increases as z1-z0 becomes more negative
    # (i.e. decreases as delta approaches zero).
    e_neg = [HP.continuous_height_energy(L, z0, z0 + d, None, W,
                                         n_segments=80).energy
             for d in (-10.0, -5.0, 0.0)]
    assert e_neg[0] > e_neg[1] > e_neg[2]

    # For fixed endpoints, a longer horizontal path costs more energy.
    for z1 in (z0, z0 + 5.0):
        energies = [HP.continuous_height_energy(Lv, z0, z1, None, W,
                                                n_segments=80).energy
                    for Lv in (50.0, 100.0, 200.0, 400.0)]
        assert all(energies[i + 1] > energies[i]
                   for i in range(len(energies) - 1)), energies


def test_simple_step_and_piecewise_linear_clearance():
    W = 25.0
    L, z0, z1 = 200.0, 10.0, 10.0
    H = 50.0
    a, b = 70.0, 130.0
    prof = HP.clearance_from_windows(L, [(a, b, H)])

    res = HP.continuous_height_energy(L, z0, z1, prof, W, n_segments=120)
    assert res.is_feasible()
    assert res.min_clearance_margin() >= -1e-5
    assert float(np.max(res.z)) >= H - 1e-5
    assert res.min_slope() >= HP.R_MIN - 1e-6
    assert res.max_slope() <= HP.R_MAX + 1e-6
    # Constraint holds at every node (and by linearity between nodes).
    assert np.all(res.z + 1e-6 >= res.h)
    # Physical endpoints fixed.
    poly = res.full_polyline()
    assert abs(poly[0][1] - z0) < 1e-9
    assert abs(poly[-1][1] - z1) < 1e-9
    assert abs(poly[0][0] - 0.0) < 1e-12
    assert abs(poly[-1][0] - L) < 1e-9

    # Overtop candidate from the existing physics profile builder.
    Z_peak = max(H, z0, z1)
    up_ov = max(0.0, Z_peak - z0)
    dn_ov = max(0.0, Z_peak - z1)
    e_ov = M.optimal_profile_energy(L, up_ov, dn_ov, W,
                                    entry=a / L, exit=b / L)
    assert res.energy <= e_ov + 1e-6 * max(1.0, e_ov), (
        f"step clearance: continuous={res.energy:.4f} > overtop={e_ov:.4f}")

    # Continuous piecewise-linear clearance (tent).
    pts = [(0.0, 0.0), (60.0, 0.0), (100.0, 30.0),
           (140.0, 0.0), (200.0, 0.0)]
    prof_lin = HP.clearance_from_points(L, pts)
    res_lin = HP.continuous_height_energy(L, z0, z1, prof_lin, W,
                                          n_segments=100)
    assert res_lin.is_feasible()
    assert res_lin.min_clearance_margin() >= -1e-5
    # Check h(s) at the profile breakpoints is respected.
    for s_bp in prof_lin.breakpoints:
        h_bp = float(prof_lin.value_at(s_bp))
        z_bp = float(res_lin.height_at(s_bp))
        assert z_bp + 1e-5 >= h_bp, (s_bp, z_bp, h_bp)


def test_endpoint_vertical_climb_descent_when_clearance_above_endpoint():
    W = 25.0
    L, z0, z1 = 200.0, 10.0, 12.0
    # Windows start/end at the path endpoints, requiring heights above z0/z1.
    prof = HP.clearance_from_windows(L, [(0.0, 20.0, 40.0),
                                         (180.0, 200.0, 35.0)])
    res = HP.continuous_height_energy(L, z0, z1, prof, W, n_segments=100)
    assert res.is_feasible()
    assert res.energy_vertical_start > 0.0
    assert res.energy_vertical_end > 0.0
    assert res.z[0] >= 40.0 - 1e-5
    assert res.z[-1] >= 35.0 - 1e-5
    # Prices are pure vertical energy rates times displacement.
    assert abs(res.energy_vertical_start
               - res.beta_up * (res.z[0] - z0)) < 1e-6
    assert abs(res.energy_vertical_end
               - res.beta_dn * (res.z[-1] - z1)) < 1e-6
    assert res.energy_vertical_start >= res.beta_up * (40.0 - z0) - 1e-4
    assert res.energy_vertical_end >= res.beta_dn * (35.0 - z1) - 1e-4
    # Physical profile includes the vertical end maneuvers at s=0 and s=L.
    poly = res.full_polyline()
    assert abs(poly[0][0]) < 1e-12 and abs(poly[0][1] - z0) < 1e-9
    assert any(abs(s) < 1e-12 and abs(z - res.z[0]) < 1e-9
               for s, z in poly)
    assert abs(poly[-1][0] - L) < 1e-9 and abs(poly[-1][1] - z1) < 1e-9
    # All clearance requirements are still satisfied on the horizontal grid.
    assert np.all(res.z + 1e-5 >= res.h)


def test_input_validation_and_zero_length():
    W = 25.0
    try:
        HP.continuous_height_energy(-1.0, 0.0, 0.0, None, W)
        raise AssertionError("negative L should raise ValueError")
    except ValueError:
        pass
    try:
        HP.continuous_height_energy(
            100.0, 0.0, 0.0,
            HP.clearance_from_windows(50.0, [(0.0, 50.0, 10.0)]), W)
        raise AssertionError("mismatched profile length should raise ValueError")
    except ValueError:
        pass
    try:
        HP.continuous_height_energy(10.0, 0.0, 0.0, None, float("nan"))
        raise AssertionError("non-finite W should raise ValueError")
    except ValueError:
        pass

    # Zero horizontal length: pure vertical cost at optimal vertical speed.
    beta_up, beta_dn, _vzu, _vzd = HP.vertical_energy_rates(W)
    res0 = HP.continuous_height_energy(0.0, 10.0, 20.0, None, W)
    assert abs(res0.energy - beta_up * 10.0) < 1e-6
    assert res0.is_feasible()
    assert issubclass(HP.HeightProfileInfeasibleError, RuntimeError)


def _oracle_overtop_candidate(oracle, p1, p2, payload_kg, W,
                              blocked, blockers):
    """Reproduce the existing optimal-speed overtop UB candidate."""
    d_xy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if not blocked:
        up = max(0.0, p2[2] - p1[2])
        dn = max(0.0, p1[2] - p2[2])
        return "direct", M.optimal_profile_energy(d_xy, up, dn, W)
    _, H_bar = oracle.compute_overtop_tangent(p1, p2, blockers)
    Z_peak = max(H_bar, p1[2], p2[2])
    up_ov = max(0.0, Z_peak - p1[2])
    dn_ov = max(0.0, Z_peak - p2[2])
    t_entry, t_exit = 1.0, 0.0
    windows = []
    for bd in blockers:
        infl_poly = oracle._infl_for_bd(bd)
        wins = M._seg_poly_t_windows(
            (p1[0], p1[1]), (p2[0], p2[1]),
            list(infl_poly.exterior.coords)[:-1])
        windows.extend(wins)
    if windows:
        t_entry = min(w[0] for w in windows)
        t_exit = max(w[1] for w in windows)
    e_ov = M.optimal_profile_energy(d_xy, up_ov, dn_ov, W,
                                    entry=t_entry, exit=t_exit)
    return "overtop", e_ov


def test_real_60node_sample_arcs():
    data_path = os.path.join(ROOT, "data", "instances",
                             "shenzhen_futian_60nodes.json")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    buildings = _clean_buildings(data)
    oracle = M.TangentOracle3D(buildings)
    pos = [tuple(c["pos"]) for c in data["customers"]]

    payload_kg = 0.5
    W = float(M.ENV_CONSTANTS["W_min"]) + payload_kg * float(M.ENV_CONSTANTS["g"])

    # Deterministic sample of real arcs (endpoints clearance-feasible):
    # 8 blocked arcs (overtop candidates) + 6 direct arcs.
    blocked_pairs = [
        (50, 51), (9, 52), (35, 12), (3, 4),
        (2, 48), (19, 54), (11, 43), (33, 27),
    ]
    direct_pairs = [
        (43, 54), (3, 26), (56, 51), (48, 39), (39, 48), (26, 13),
    ]
    all_pairs = [("overtop", i, j) for i, j in blocked_pairs] + \
                [("direct", i, j) for i, j in direct_pairs]

    rows = []
    for expected_kind, i, j in all_pairs:
        p1, p2 = pos[i], pos[j]
        d_xy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        assert d_xy > 1e-6
        prof = HP.clearance_from_oracle(oracle, p1, p2)
        assert abs(prof.L - d_xy) < 1e-9 * max(1.0, d_xy)

        # Endpoints selected so that no vertical endpoint maneuver is needed.
        h0 = float(prof.value_at(0.0))
        hL = float(prof.value_at(d_xy))
        assert h0 <= p1[2] + 1e-6 and hL <= p2[2] + 1e-6, (
            f"arc {i}->{j} endpoint clearance infeasible without maneuver: "
            f"h0={h0}, z0={p1[2]}, hL={hL}, z1={p2[2]}")

        res = HP.continuous_height_energy(
            d_xy, p1[2], p2[2], prof, W, n_segments=120)
        assert res.is_feasible(), f"arc {i}->{j} infeasible"
        assert res.min_clearance_margin() >= -1e-5
        assert res.min_slope() >= HP.R_MIN - 1e-6
        assert res.max_slope() <= HP.R_MAX + 1e-6
        poly = res.full_polyline()
        assert abs(poly[0][0]) < 1e-12 and abs(poly[0][1] - p1[2]) < 1e-8
        assert abs(poly[-1][0] - d_xy) < 1e-8
        assert abs(poly[-1][1] - p2[2]) < 1e-8

        blocked, blockers = oracle.check_los_obstruction(p1, p2)
        assert blocked == (expected_kind == "overtop"), (
            f"arc {i}->{j}: expected {expected_kind}, got blocked={blocked}")
        kind, cand = _oracle_overtop_candidate(
            oracle, p1, p2, payload_kg, W, blocked, blockers)
        assert kind == expected_kind

        # Core requirement: continuous height solver <= overtop/direct candidate.
        tol = 1e-6 * max(1.0, cand)
        assert res.energy <= cand + tol, (
            f"arc {i}->{j} {kind}: continuous={res.energy:.4f} > "
            f"candidate={cand:.4f}")
        improvement = 100.0 * (cand - res.energy) / cand if cand > 0 else 0.0
        assert improvement >= -1e-5

        # Note: we intentionally do not call evaluate_3d_arc_branches() here
        # for every arc; its bypass branch can run a city-scale visibility A*
        # (tens of seconds on some arcs).  The oracle overtop/direct candidate
        # above uses the same public geometry helpers as the oracle itself.
        rows.append({
            "arc": f"{i}->{j}", "kind": kind, "L": d_xy,
            "hmax": prof.max_height(),
            "E_cont": res.energy, "E_cand": cand,
            "improvement_pct": improvement,
        })

    # Print comparison table (also captured in docs/theory/height_profile_notes.md)
    print("\nReal 60-node sample arcs (W = {:.3f} N):".format(W))
    print(f"{'arc':>9} {'kind':>8} {'L[m]':>8} {'hmax':>7} "
          f"{'E_cont[J]':>11} {'E_cand[J]':>11} {'impr%':>8}")
    for r in rows:
        print(f"{r['arc']:>9} {r['kind']:>8} {r['L']:8.1f} "
              f"{r['hmax']:7.1f} {r['E_cont']:11.2f} "
              f"{r['E_cand']:11.2f} {r['improvement_pct']:+8.2f}")

    blocked_imps = [r["improvement_pct"] for r in rows if r["kind"] == "overtop"]
    direct_imps = [r["improvement_pct"] for r in rows if r["kind"] == "direct"]
    assert blocked_imps and direct_imps
    assert max(blocked_imps) > 0.0
    print("blocked/overtop improvement: mean={:.2f}% min={:.2f}% max={:.2f}%".format(
        float(np.mean(blocked_imps)), float(np.min(blocked_imps)),
        float(np.max(blocked_imps))))
    print("direct improvement:          mean={:.2f}% min={:.2f}% max={:.2f}%".format(
        float(np.mean(direct_imps)), float(np.min(direct_imps)),
        float(np.max(direct_imps))))
    return rows


TESTS = [
    test_psi_dead_zone_and_envelope_basics,
    test_unobstructed_matches_optimal_profile_energy,
    test_unobstructed_energy_monotonicity,
    test_simple_step_and_piecewise_linear_clearance,
    test_endpoint_vertical_climb_descent_when_clearance_above_endpoint,
    test_input_validation_and_zero_length,
    test_real_60node_sample_arcs,
]


def main() -> int:
    failed = 0
    for fn in TESTS:
        print(f"[TEST] {fn.__name__} ...", flush=True)
        try:
            fn()
            print("       OK")
        except Exception as exc:
            failed += 1
            import traceback
            print(f"       FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
