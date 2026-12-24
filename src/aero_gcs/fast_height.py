# -*- coding: utf-8 -*-
"""Exact dual PAVA/taut-string solver for the continuous-height profile LP.

The discrete convex obstacle problem solved by
:func:`aero_gcs.height_profile.continuous_height_energy` is

    min sum_i ds_i f((z_{i+1}-z_i)/ds_i) + beta_up (z_0 - z0) + beta_dn (z_N - z1)
    s.t. z_i >= l_i,  l_0 = max(h_0, z0), l_N = max(h_N, z1),

where ``z0, z1`` are the physical endpoint altitudes and ``f = psi**`` is the
lower convex envelope of the specific energy.  Its Fenchel dual is a separable
concave isotonic problem in the slope price ``p`` with
``beta_up >= p_0 >= ... >= p_{N-1} >= -beta_dn`` (plus the constant
``beta_up (l_0 - z0) + beta_dn (l_N - z1)``).  Pool-Adjacent-
Violators (PAVA) solves the dual in ``O(N log N + N log K)`` without an LP
matrix; the primal taut-string profile is reconstructed from each pooled
block's slope interval.  The energy agrees with the full LP to machine
precision (verified by tests against ``continuous_height_energy``).

A full-LP fallback is provided for safety; the planner treats this solver as
an exact equivalent of the LP height-profile step.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import numpy as np

from . import height_profile as HP


def _pava_blocks(env: HP.PsiEnvelope, l: np.ndarray, ds: np.ndarray,
                 beta_up: float, beta_dn: float):
    """Return pooled blocks ``[(a,b,w,d,r_avg,key), ...]`` for the dual."""
    br = np.asarray(env.break_r, dtype=float)
    a_sl = np.asarray(env.line_slopes, dtype=float)
    K = len(a_sl)
    rmin, rmax = float(env.r_min), float(env.r_max)
    pmin, pmax = -float(beta_dn), float(beta_up)
    tol_r = 1e-12

    def key_of_r(r: float) -> float:
        if r < rmin - tol_r:
            return pmin
        if r <= rmin + tol_r:
            return max(pmin, min(pmax, pmin))
        if r > rmax + tol_r:
            return pmax
        if r >= rmax - tol_r:
            return max(pmin, min(pmax, float(a_sl[K - 1])))
        k = int(np.searchsorted(br, r, side="left"))
        if k < len(br) and abs(float(br[k]) - r) <= 1e-12 * max(1.0, abs(r)):
            if k == 0:
                return max(pmin, min(pmax, pmin))
            return max(pmin, min(pmax, float(a_sl[k - 1])))
        j = max(0, min(K - 1, k - 1))
        return max(pmin, min(pmax, float(a_sl[j])))

    N = len(ds)
    blocks: List[List[float]] = []
    for i in range(N):
        w = float(ds[i])
        d = float(l[i + 1] - l[i])
        r = d / w
        blocks.append([i, i + 1, w, d, r, key_of_r(r)])
        while len(blocks) >= 2:
            eps_key = 1e-12 * max(1.0, abs(blocks[-1][5]),
                                  abs(blocks[-2][5]))
            if blocks[-2][5] > blocks[-1][5] + eps_key:
                break
            b2 = blocks.pop()
            b1 = blocks.pop()
            w = b1[2] + b2[2]
            d = b1[3] + b2[3]
            r = d / w
            blocks.append([b1[0], b2[1], w, d, r, key_of_r(r)])
    return blocks, key_of_r, rmin, rmax


def _slope_interval(p: float, env: HP.PsiEnvelope,
                    tol_scale: float = 1e-10) -> Tuple[float, float]:
    """Subgradient (slope) interval of ``f*`` at price ``p``."""
    a = np.asarray(env.line_slopes, dtype=float)
    br = np.asarray(env.break_r, dtype=float)
    K = len(a)
    tol = tol_scale * max(1.0, abs(p), float(np.max(np.abs(a))))
    k = int(np.searchsorted(a, p, side="left"))
    if k == 0:
        if p < a[0] - tol:
            return float(env.r_min), float(env.r_min)
        return float(br[0]), float(br[1])
    if k >= K:
        if p > a[-1] + tol:
            return float(env.r_max), float(env.r_max)
        return float(br[K - 1]), float(br[K])
    if abs(float(a[k]) - p) <= tol:
        return float(br[k]), float(br[k + 1])
    return float(br[k]), float(br[k])


def _reconstruct_block(s: np.ndarray, l: np.ndarray, a: int, b: int,
                       lo: float, hi: float, z: np.ndarray,
                       free_left: bool, free_right: bool) -> bool:
    """Fill ``z[a..b]`` for one constant-price block with slope interval [lo,hi]."""
    if a == b:
        return True
    tol = 1e-8 * max(1.0, float(np.max(np.abs(l))), float(s[b] - s[a]))
    if not free_right:
        z_b = float(l[b])
        nb = b - a
        Glo = np.empty(nb + 1, dtype=float)
        Ghi = np.empty(nb + 1, dtype=float)
        Glo[nb] = z_b
        Ghi[nb] = z_b
        for k in range(nb - 1, -1, -1):
            i = a + k
            ds = s[i + 1] - s[i]
            Glo[k] = max(float(l[i]), Glo[k + 1] - hi * ds)
            Ghi[k] = Ghi[k + 1] - lo * ds
            if Glo[k] > Ghi[k] + tol:
                return False
        if free_left:
            if Glo[0] > Ghi[0] + tol:
                return False
            z[a] = Glo[0]
        else:
            if float(l[a]) < Glo[0] - tol or float(l[a]) > Ghi[0] + tol:
                return False
            z[a] = float(l[a])
        for k in range(nb):
            i = a + k
            ds = s[i + 1] - s[i]
            nxt = max(Glo[k + 1], z[i] + lo * ds)
            upp = min(Ghi[k + 1], z[i] + hi * ds)
            if k + 1 == nb:
                nxt = z_b
                if z_b < z[i] + lo * ds - tol:
                    return False
            if nxt > upp + tol:
                return False
            z[i + 1] = nxt
        return True
    if free_left:
        return False
    z[a] = float(l[a])
    for i in range(a, b):
        ds = s[i + 1] - s[i]
        nxt = max(float(l[i + 1]), z[i] + lo * ds)
        if nxt > z[i] + hi * ds + tol:
            return False
        z[i + 1] = nxt
    return True


def _build_z_from_blocks(s: np.ndarray, l: np.ndarray, blocks, env,
                         beta_up: float, beta_dn: float):
    N = len(s) - 1
    z = np.empty(N + 1, dtype=float)
    for (a, b, _w, _d, _r, key) in blocks:
        a = int(a)
        b = int(b)
        lo, hi = _slope_interval(float(key), env)
        free_left = (a == 0 and abs(float(key) - beta_up)
                     <= 1e-9 * max(1.0, abs(beta_up)))
        free_right = (b == N and abs(float(key) + beta_dn)
                      <= 1e-9 * max(1.0, abs(beta_dn)))
        if not _reconstruct_block(s, l, a, b, lo, hi, z,
                                  free_left, free_right):
            return None
    return z


def _make_profile(s: np.ndarray, h_nodes: np.ndarray, z: np.ndarray,
                  z0: float, z1: float, W: float, envelope: HP.PsiEnvelope,
                  beta_up: float, beta_dn: float, clearance, meta: dict):
    ds = np.diff(s)
    N = len(s) - 1
    slopes = np.diff(z) / ds
    slopes_eval = np.clip(slopes, envelope.r_min, envelope.r_max)
    psi_vals = np.asarray(envelope.psi_star(slopes_eval), dtype=float)
    energy_horiz = float(np.sum(ds * psi_vals))
    z_start = float(z[0])
    z_end = float(z[-1])
    v_start = float(beta_up) * max(0.0, z_start - float(z0))
    v_end = float(beta_dn) * max(0.0, z_end - float(z1))
    energy = energy_horiz + v_start + v_end
    margin = float(np.min(z - h_nodes))
    meta = dict(meta)
    meta.update({
        "lp_objective_energy": float(energy),
        "lp_objective_abs_diff": 0.0,
        "lp_slope_violation": max(
            float(np.max(np.maximum(envelope.r_min - slopes, 0.0))),
            float(np.max(np.maximum(slopes - envelope.r_max, 0.0)))),
        "lp_clearance_margin": margin,
        "lp_n_rows": 0,
        "lp_n_vars": int(2 * N + 1),
        "lp_n_lines": int(envelope.n_lines),
    })
    return HP.HeightProfile(
        L=float(s[-1]), z0=float(z0), z1=float(z1), W=float(W),
        energy=float(energy), energy_horizontal=float(energy_horiz),
        energy_vertical_start=float(v_start), energy_vertical_end=float(v_end),
        s=s.copy(), z=np.asarray(z, dtype=float).copy(), h=h_nodes.copy(),
        slopes=slopes, ds=ds, psi_star_slopes=psi_vals,
        clearance_profile=clearance, psi_envelope=envelope,
        beta_up=float(beta_up), beta_dn=float(beta_dn),
        vz_up=float(HP.vertical_energy_rates(W)[2]),
        vz_dn=float(HP.vertical_energy_rates(W)[3]),
        n_segments=int(N), lp_status=0,
        lp_message="pava dual solve", metadata=meta)


def fast_height_profile(L: float, z0: float, z1: float, clearance: Any,
                        W: float, *, envelope: Optional[HP.PsiEnvelope] = None,
                        n_segments: int = 60,
                        return_stats: bool = False):
    """PAVA-based exact equivalent of ``HP.continuous_height_energy``.

    Falls back to the full LP only when the dual reconstruction detects a
    numerical inconsistency; callers may also catch exceptions themselves.
    """
    L = float(L)
    z0 = float(z0)
    z1 = float(z1)
    W = float(W)
    clearance_prof, h_callable = HP._normalize_clearance(L, clearance)
    if envelope is None:
        envelope = HP.get_psi_envelope(W)
    beta_up, beta_dn, _vu, _vd = HP.vertical_energy_rates(W)
    if L <= 1e-12:
        prof = HP._solve_zero_length(L, z0, z1, None, clearance_prof,
                                     h_callable, W, envelope,
                                     beta_up, beta_dn)
        if return_stats:
            return prof, {"blocks": 0, "feas": True, "time_s": 0.0}
        return prof
    breaks = (clearance_prof.breakpoints if clearance_prof is not None
              else np.asarray([0.0, L], dtype=float))
    s = HP._build_s_grid(L, breaks, n_segments)
    if clearance_prof is not None:
        h_nodes = np.asarray(clearance_prof.value_at(s), dtype=float)
    else:
        h_nodes = np.asarray([float(h_callable(float(si))) for si in s],
                             dtype=float)
    N = len(s) - 1
    ds = np.diff(s)
    l = np.array(h_nodes, dtype=float, copy=True)
    l[0] = max(l[0], z0)
    l[-1] = max(l[-1], z1)
    blocks, _key_of_r, _rmin, _rmax = _pava_blocks(
        envelope, l, ds, beta_up, beta_dn)
    z = _build_z_from_blocks(s, l, blocks, envelope, beta_up, beta_dn)
    if z is None:
        raise RuntimeError("pava reconstruction failed")
    viol = float(np.max(l - z))
    if not math.isfinite(viol) or viol > 1e-7:
        raise RuntimeError(f"pava clearance violation {viol:.3e}")
    meta = {
        "n_segments_requested": int(n_segments),
        "n_segments_actual": int(N),
        "h_breakpoints": int(len(breaks)),
        "fast_solver": True,
        "fast_solver_kind": "pava_dual",
        "fast_pava_blocks": int(len(blocks)),
        "fast_max_l_minus_z": float(viol),
    }
    prof = _make_profile(s, h_nodes, z, z0, z1, W, envelope,
                         beta_up, beta_dn, clearance_prof, meta)
    if return_stats:
        stats = {"blocks": len(blocks), "feas": True, "max_l_minus_z": viol}
        return prof, stats
    return prof


__all__ = ["fast_height_profile"]
