#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Equivalence tests for the PAVA/taut-string continuous-height solver."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from aero_gcs import fast_height as FH  # noqa: E402
from aero_gcs import height_profile as HP  # noqa: E402


def _cases():
    return [
        (200.0, 10.0, 10.0, [(70.0, 130.0, 50.0)], 25.0, 60),
        (100.0, 15.0, 5.0, [(0.0, 10.0, 40.0), (40.0, 90.0, 60.0)], 29.81, 50),
        (157.8, 20.0, 5.0, [(0.0, 0.0, 25.0)], 25.0, 60),
        (370.1, 19.0, 20.0, [(10.0, 40.0, 105.0), (200.0, 260.0, 600.0)],
         30.0, 60),
        (0.0, 5.0, 25.0, [], 27.0, 40),
    ]


def test_pava_matches_full_lp_energy_and_feasibility():
    for L, z0, z1, windows, W, nseg in _cases():
        env = HP.get_psi_envelope(W)
        ref = HP.continuous_height_energy(
            L, z0, z1, windows, W, n_segments=nseg, envelope=env)
        fast = FH.fast_height_profile(
            L, z0, z1, windows, W, envelope=env, n_segments=nseg)
        assert abs(fast.energy - ref.energy) <= 1e-9 * max(1.0, abs(ref.energy))
        assert fast.is_feasible(tol=1e-5)
        assert np.all(np.isfinite(fast.z))
        # T-2 realization of the PAVA profile must also be feasible.
        real_f = HP.realize_height_profile(fast, clearance=fast.clearance_profile)
        assert real_f.feasible
        assert real_f.margin >= -1e-5


def test_pava_clearance_and_slope_limits():
    L, z0, z1, windows, W, nseg = _cases()[1]
    prof = FH.fast_height_profile(L, z0, z1, windows, W, n_segments=nseg)
    s = prof.s
    z = prof.z
    h = np.asarray(HP.ClearanceProfile(L, windows).value_at(s), dtype=float)
    assert float(np.min(z - h)) >= -1e-7
    slopes = np.diff(z) / np.diff(s)
    assert float(np.min(slopes)) >= HP.R_MIN - 1e-6
    assert float(np.max(slopes)) <= HP.R_MAX + 1e-6


if __name__ == "__main__":
    test_pava_matches_full_lp_energy_and_feasibility()
    test_pava_clearance_and_slope_limits()
    print("PAVA tests passed")
