# -*- coding: utf-8 -*-
"""Continuous-height energy-optimal arc profile prototype.

This module implements the continuous-height derivation summarised in the
Supplementary Material (Group A, Theorems A1--A4):

1. Pointwise speed elimination:
   ``psi(r, W) = inf_{vh in U(r)} P(vh, r*vh, W) / vh``
   where ``U(r)`` accounts for the VRS dead zone, the angle limits
   (climb <= tan 25 deg, descent <= tan 20 deg), ``vh <= 15 m/s`` and
   ``vz in [-3, -0.5] U {0} U [0.5, 6]``.
2. Lower convex envelope ``psi**`` (adaptive sampling + lower convex hull
   + tolerance-controlled convex piecewise-linear simplification).
3. Convex obstacle problem on a piecewise-linear height profile:
   ``min integral psi**(z'(s)) ds`` subject to ``z(s) >= h(s)`` and fixed
   physical endpoints ``z(0)=z0``, ``z(L)=z1``.
   The convexified problem is solved as an LP with ``scipy.optimize.linprog``
   (HiGHS) using the epigraph (supporting-line) representation of ``psi**``.

Endpoint vertical maneuvers
---------------------------
The continuous-height variational problem (P) in the derivation assumes
``z`` is absolutely continuous on ``[0, L]``.  As shown in section 14 of
the derivation, pure vertical flight at fixed horizontal position can be
strictly cheaper than a shallow slope.  We therefore allow:

* a pure vertical climb at ``s = 0`` from ``z0`` to the horizontal start
  height ``z_h(0) >= z0``, priced at ``beta_up * (z_h(0) - z0)`` where
  ``beta_up = min_{vz in [0.5,6]} P(0, vz, W)/vz``;
* a pure vertical descent at ``s = L`` from the horizontal end height
  ``z_h(L) >= z1`` to ``z1``, priced at
  ``beta_dn * (z_h(L) - z1)`` where
  ``beta_dn = min_{vz in [-3,-0.5]} P(0, vz, W)/|vz|``.

This also makes endpoint constraints at rooftop vertiports feasible when
the clearance requirement at ``s = 0+`` or ``s = L-`` is higher than the
endpoint altitude.  Restricting the start maneuver to climb-only and the
end maneuver to descent-only is without loss of generality because the
clearance constraint is a lower bound (raising the horizontal profile only
relaxes it) and the horizontal energy depends only on slopes.
Interior vertical segments are intentionally not allowed; see the Supplementary
Material (Theorem A2 and the PAVA/T-2 profile construction) for this modelling limitation.

All energy computations call the current ``aero_gcs.physics`` BEMT model
(``gong_power_vec`` / ``evaluate_gong_power``) and therefore stay in sync
with the rest of the repository.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import coo_matrix

from . import physics as _physics
from .constants import (
    ENV_CONSTANTS,
    MAX_CLIMB_ANGLE_DEG,
    MAX_DESC_ANGLE_DEG,
    SPEED_LIMITS,
)

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------
TAN_CLIMB = math.tan(math.radians(float(MAX_CLIMB_ANGLE_DEG)))
TAN_DESC = math.tan(math.radians(float(MAX_DESC_ANGLE_DEG)))
R_MIN = -TAN_DESC
R_MAX = TAN_CLIMB

VH_MAX = float(SPEED_LIMITS["vh_max"])
VZ_CLIMB_MIN = float(SPEED_LIMITS["vz_climb_min"])       # 0.5
VZ_CLIMB_MAX = float(SPEED_LIMITS["vz_climb_max"])       # 6.0
VZ_DESC_ABS_MIN = abs(float(SPEED_LIMITS["vz_descend_max"]))  # 0.5
VZ_DESC_ABS_MAX = abs(float(SPEED_LIMITS["vz_descend_min"]))  # 3.0
R_DEAD = VZ_CLIMB_MIN / VH_MAX                           # 1/30

_TOL_R = 1e-12
_TOL_S = 1e-12


class HeightProfileInfeasibleError(RuntimeError):
    """Raised when no feasible continuous-height profile exists."""


# ---------------------------------------------------------------------------
# Clearance profile h(s)
# ---------------------------------------------------------------------------
class ClearanceProfile:
    """Piecewise-linear / piecewise-constant clearance lower bound h(s).

    Parameters
    ----------
    L : float
        Horizontal path length (m), >= 0.
    segments : sequence of (s0, s1, h0, h1)
        Each segment defines a linear height requirement between ``s0`` and
        ``s1``.  Segments are treated as closed intervals: at a breakpoint
        where two segments meet, ``h(s)`` is the maximum over the adjacent
        segment values.  This is convenient for building footprint windows
        with jumps (a window ``[a, b]`` at level ``H`` is represented as
        ``(a, b, H, H)``).  Gaps not covered by any segment have ``h = 0``.
    """

    def __init__(self, L: float, segments: Sequence[Sequence[float]] = ()):
        L = float(L)
        if not math.isfinite(L) or L < 0.0:
            raise ValueError(f"ClearanceProfile: L must be finite >= 0, got {L!r}")
        self.L = L
        segs: List[Tuple[float, float, float, float]] = []
        for seg in segments:
            if len(seg) == 3:
                a, b, ha = (float(seg[0]), float(seg[1]), float(seg[2]))
                hb = ha
            elif len(seg) == 4:
                a, b, ha, hb = (float(seg[0]), float(seg[1]),
                                float(seg[2]), float(seg[3]))
            else:
                raise ValueError(
                    "ClearanceProfile segments must be (s0,s1,h) or (s0,s1,h0,h1)")
            if not all(math.isfinite(v) for v in (a, b, ha, hb)):
                raise ValueError(f"ClearanceProfile: non-finite segment {seg!r}")
            if b < a - 1e-12:
                raise ValueError(f"ClearanceProfile: s1 < s0 in segment {seg!r}")
            a = min(max(a, 0.0), L)
            b = min(max(b, 0.0), L)
            if b < a:
                a, b = b, a
            segs.append((a, b, ha, hb))
        # Deterministic ordering
        segs.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        self.segments: Tuple[Tuple[float, float, float, float], ...] = tuple(segs)
        bps = [0.0, L]
        for a, b, _ha, _hb in segs:
            bps.extend((a, b))
        bps_arr = np.asarray(sorted(bps), dtype=float)
        # Deduplicate nearly identical breakpoints (keep exact 0 and L)
        if len(bps_arr) > 0:
            dedup = [float(bps_arr[0])]
            tol = 1e-12 * max(1.0, L)
            for x in bps_arr[1:]:
                if x - dedup[-1] > tol:
                    dedup.append(float(x))
                elif abs(x - L) <= tol:
                    dedup[-1] = L
            if abs(dedup[0]) <= tol:
                dedup[0] = 0.0
            if abs(dedup[-1] - L) <= tol:
                dedup[-1] = L
            self.breakpoints = np.asarray(dedup, dtype=float)
        else:
            self.breakpoints = np.asarray([0.0, L], dtype=float)

    def value_at(self, s: Any) -> Any:
        """Evaluate h(s) = max over closed segments containing s (0 if none)."""
        arr = np.asarray(s, dtype=float)
        scalar = arr.ndim == 0
        flat = np.atleast_1d(arr).astype(float, copy=False)
        out = np.zeros_like(flat, dtype=float)
        tol = 1e-11 * max(1.0, self.L)
        for a, b, ha, hb in self.segments:
            if b <= a + 1e-15:
                mask = np.abs(flat - a) <= tol
                if np.any(mask):
                    out[mask] = np.maximum(out[mask], max(ha, hb))
            else:
                mask = (flat >= a - tol) & (flat <= b + tol)
                if np.any(mask):
                    t = (flat[mask] - a) / (b - a)
                    t = np.clip(t, 0.0, 1.0)
                    val = ha + (hb - ha) * t
                    out[mask] = np.maximum(out[mask], val)
        if scalar:
            return float(out[0])
        return out

    def eval(self, s: Any) -> Any:
        return self.value_at(s)

    def max_height(self) -> float:
        if not self.segments:
            return 0.0
        return float(max(max(ha, hb) for _a, _b, ha, hb in self.segments))

    def __repr__(self) -> str:
        return (f"ClearanceProfile(L={self.L!r}, n_segments={len(self.segments)}, "
                f"max_h={self.max_height():.3f})")


def clearance_from_windows(L: float, windows: Iterable[Sequence[float]]) -> ClearanceProfile:
    """Build a step clearance profile from closed windows ``(s0, s1, height)``.

    ``h(s) = max(height_i)`` over all windows containing ``s``.  A zero-length
    window ``(s, s, height)`` creates a point requirement.
    """
    L = float(L)
    segs: List[Tuple[float, float, float, float]] = []
    for w in windows:
        if len(w) != 3:
            raise ValueError(f"windows must be (s0, s1, height), got {w!r}")
        a, b, h = float(w[0]), float(w[1]), float(w[2])
        if not all(math.isfinite(v) for v in (a, b, h)):
            raise ValueError(f"non-finite clearance window {w!r}")
        if b < a:
            a, b = b, a
        a = min(max(a, 0.0), L)
        b = min(max(b, 0.0), L)
        segs.append((a, b, h, h))
    return ClearanceProfile(L, segs)


def clearance_from_points(L: float,
                          points: Sequence[Sequence[float]]) -> ClearanceProfile:
    """Build a continuous piecewise-linear clearance profile from ``(s, h)`` points.

    Points are sorted by ``s``; the profile is linearly interpolated between
    consecutive points and held constant beyond the first/last point.  If the
    first point is not at ``0`` or the last is not at ``L``, the boundary
    values are filled with the nearest value (constant extension).
    """
    L = float(L)
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    if not pts:
        return ClearanceProfile(L, [])
    for s, h in pts:
        if not (math.isfinite(s) and math.isfinite(h)):
            raise ValueError(f"non-finite clearance point {(s, h)!r}")
    # clamp to [0, L] and add endpoints by constant extension if needed
    clipped = []
    for s, h in pts:
        if s < 0.0:
            continue
        if s > L:
            break
        clipped.append((s, h))
    if not clipped:
        return ClearanceProfile(L, [])
    if clipped[0][0] > 1e-12:
        clipped.insert(0, (0.0, clipped[0][1]))
    else:
        clipped[0] = (0.0, clipped[0][1])
    if clipped[-1][0] < L - 1e-12:
        clipped.append((L, clipped[-1][1]))
    else:
        clipped[-1] = (L, clipped[-1][1])
    segs = []
    for (a, ha), (b, hb) in zip(clipped[:-1], clipped[1:]):
        if b - a <= 1e-15:
            # zero-length point requirement
            segs.append((a, a, ha, ha))
        else:
            segs.append((a, b, ha, hb))
    return ClearanceProfile(L, segs)


def clearance_from_oracle(oracle: Any, p1: Sequence[float], p2: Sequence[float]
                          ) -> ClearanceProfile:
    """Extract the building clearance lower bound ``h(s)`` along a straight 2D path.

    The construction mirrors ``TangentOracle3D.check_los_obstruction``:
    for every building whose ``safety_margin_2d``-inflated footprint intersects
    the horizontal segment ``p1 -> p2``, the segment portion inside the
    polygon requires height ``>= building.height + oracle.h_safe``.
    The resulting ``h(s)`` is a step function over closed windows.

    Parameters
    ----------
    oracle : TangentOracle3D
        Pre-built oracle (uses its inflated footprints, ``h_safe``, and
        building list).
    p1, p2 : (x, y, z) sequences
        3D endpoints; only the 2D coordinates define the horizontal path.

    Notes
    -----
    Windows include a host building whose inflated footprint contains an
    endpoint.  If the required threshold there exceeds the endpoint altitude,
    the solver will price a vertical climb/descent at that endpoint (see
    ``continuous_height_energy``).
    """
    from shapely.geometry import LineString, Point

    L = math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]))
    if not math.isfinite(L):
        raise ValueError("non-finite endpoints")
    if L <= 1e-12:
        pt = Point(float(p1[0]), float(p1[1]))
        hmax = 0.0
        for idx in range(len(oracle.b)):
            poly = oracle._infl_poly(idx)
            if poly.contains(pt) or poly.covers(pt):
                hmax = max(hmax, float(oracle.b[idx]["h"]) + float(oracle.h_safe))
        return clearance_from_windows(0.0, [(0.0, 0.0, hmax)] if hmax > 0.0 else [])

    a2 = (float(p1[0]), float(p1[1]))
    b2 = (float(p2[0]), float(p2[1]))
    seg2d = LineString([a2, b2])
    tree = oracle._infl_tree_lazy()
    cand = tree.query(seg2d) if tree is not None else range(len(oracle.b))
    windows: List[Tuple[float, float, float]] = []
    for k in cand:
        idx = int(k)
        poly = oracle._infl_poly(idx)
        wins = _physics._seg_poly_t_windows(a2, b2, poly)
        if not wins:
            continue
        h_req = float(oracle.b[idx]["h"]) + float(oracle.h_safe)
        for t0, t1 in wins:
            s0, s1 = min(t0, t1) * L, max(t0, t1) * L
            windows.append((s0, s1, h_req))
    return clearance_from_windows(L, windows)


def clearance_from_oracle_path(oracle: Any, points: Sequence[Sequence[float]]
                               ) -> ClearanceProfile:
    """Extract ``h(s)`` along an arbitrary horizontal polyline.

    ``points`` is a sequence of ``(x, y)`` or ``(x, y, z)`` waypoints.  For
    every inflated building footprint intersecting a polyline segment, the
    corresponding sub-interval is marked with the roof-clearance threshold
    ``height + h_safe``.  The result is a closed step-window clearance
    profile over the cumulative horizontal arclength ``s in [0, L]``.
    """
    from shapely.geometry import LineString, Point

    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) == 0:
        raise ValueError("clearance_from_oracle_path requires at least one point")
    if len(pts) == 1:
        return clearance_from_oracle(oracle, (pts[0][0], pts[0][1], 0.0),
                                     (pts[0][0], pts[0][1], 0.0))
    seg_lengths = [math.hypot(pts[i + 1][0] - pts[i][0],
                              pts[i + 1][1] - pts[i][1])
                   for i in range(len(pts) - 1)]
    L = float(sum(seg_lengths))
    if L <= 1e-12:
        # Degenerate polyline: fall back to point query.
        return clearance_from_oracle(oracle, (pts[0][0], pts[0][1], 0.0),
                                     (pts[0][0], pts[0][1], 0.0))
    tree = oracle._infl_tree_lazy()
    windows: List[Tuple[float, float, float]] = []
    s_acc = 0.0
    for i in range(len(pts) - 1):
        a2, b2 = pts[i], pts[i + 1]
        seg_len = seg_lengths[i]
        if seg_len <= 1e-12:
            continue
        seg2d = LineString([a2, b2])
        cand = tree.query(seg2d) if tree is not None else range(len(oracle.b))
        for k in cand:
            idx = int(k)
            poly = oracle._infl_poly(idx)
            wins = _physics._seg_poly_t_windows(a2, b2, poly)
            if not wins:
                continue
            h_req = float(oracle.b[idx]["h"]) + float(oracle.h_safe)
            for t0, t1 in wins:
                lo, hi = min(t0, t1), max(t0, t1)
                if (hi - lo) * seg_len <= 1e-7:
                    # Zero-width grazing/touching at a tangent vertex: the
                    # path stays on or outside the inflated footprint and
                    # does not require roof clearance.
                    continue
                # Boundary-only overlaps (path running along an inflated edge)
                # are likewise laterally safe; require the midpoint strictly
                # inside the inflated footprint.
                tm = 0.5 * (lo + hi)
                pm = (a2[0] + tm * (b2[0] - a2[0]),
                      a2[1] + tm * (b2[1] - a2[1]))
                p_pt = Point(pm)
                if not poly.contains(p_pt):
                    continue
                # A path running along the inflated boundary is laterally
                # safe; ignore numerically-on-boundary windows.
                if poly.boundary.distance(p_pt) <= 1e-6:
                    continue
                windows.append((s_acc + lo * seg_len,
                                s_acc + hi * seg_len, h_req))
        s_acc += seg_len
    # Also cover a vertex lying inside an inflated footprint (both adjacent
    # segments may only touch it at t=0/1; closed windows handle that, but
    # isolated vertices need explicit point coverage).
    for i, (x, y) in enumerate(pts):
        if i == 0:
            s_v = 0.0
        elif i == len(pts) - 1:
            s_v = L
        else:
            s_v = float(sum(seg_lengths[:i]))
        pt = Point(x, y)
        if tree is not None:
            cand = tree.query(pt)
        else:
            cand = range(len(oracle.b))
        for k in cand:
            idx = int(k)
            poly = oracle._infl_poly(idx)
            # Strict containment only: a tangent waypoint on the inflated
            # boundary is laterally safe and must not trigger roof clearance.
            if poly.contains(pt) and poly.boundary.distance(pt) > 1e-6:
                windows.append((s_v, s_v,
                                float(oracle.b[idx]["h"]) + float(oracle.h_safe)))
    return clearance_from_windows(L, windows)


def _normalize_clearance(L: float, h_profile: Any) -> Tuple[Optional[ClearanceProfile], Optional[Callable]]:
    """Accept None (h=0), ClearanceProfile, callable, or (s,h)/(s0,s1,h) sequences."""
    if h_profile is None:
        return clearance_from_windows(L, []), None
    if isinstance(h_profile, ClearanceProfile):
        if abs(h_profile.L - L) > 1e-7 * max(1.0, L):
            raise ValueError(
                f"clearance profile L={h_profile.L} does not match path L={L}")
        return h_profile, None
    if callable(h_profile):
        return None, h_profile
    if isinstance(h_profile, (list, tuple, np.ndarray)):
        seq = list(h_profile)
        if len(seq) == 0:
            return clearance_from_windows(L, []), None
        first = seq[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            n = len(first)
            if n == 2:
                return clearance_from_points(L, seq), None
            if n == 3:
                return clearance_from_windows(L, seq), None
        raise ValueError(
            "h_profile sequence must be [(s,h),...] or [(s0,s1,height),...]")
    raise TypeError(
        "h_profile must be ClearanceProfile, callable h(s), or sequence of "
        "2/3-tuples")


# ---------------------------------------------------------------------------
# Pointwise speed elimination psi(r, W)
# ---------------------------------------------------------------------------
def feasible_vh_interval(r: float) -> Optional[Tuple[float, float]]:
    """Return the feasible interval U(r) = {vh in (0, 15] : r*vh in V_z, angle ok}.

    Returns ``None`` if ``r`` is outside the feasible slope set
    ``R = {0} U [1/30, tan25] U [-tan20, -1/30]``.
    """
    r = float(r)
    if not math.isfinite(r):
        return None
    if r > R_MAX + _TOL_R or r < R_MIN - _TOL_R:
        return None
    if abs(r) < 1e-13:
        # r = 0: vz = 0 allowed for any vh in (0, 15]; vh=0 is excluded
        # because P(0,0)/0 is infinite (hover time is unbounded per metre).
        return (1e-4, VH_MAX)
    if r > 0.0:
        if r < R_DEAD - _TOL_R:
            return None
        rr = max(r, R_DEAD)
        lo = VZ_CLIMB_MIN / rr
        hi = min(VH_MAX, VZ_CLIMB_MAX / rr)
    else:
        ar = -r
        if ar < R_DEAD - _TOL_R:
            return None
        ar = max(ar, R_DEAD)
        lo = VZ_DESC_ABS_MIN / ar
        hi = min(VH_MAX, VZ_DESC_ABS_MAX / ar)
    if hi < lo - 1e-9:
        return None
    if hi < lo:
        hi = lo
    return (max(0.0, lo), max(0.0, hi))


def _ratio_scalar(vh: float, r: float, W: float) -> float:
    vh = float(vh)
    if vh <= 0.0:
        return math.inf
    return float(_physics.evaluate_gong_power(vh, float(r) * vh, W)) / vh


def psi(r: float, W: float, *, n_grid: int = 65, refine: bool = True) -> float:
    """Exact pointwise energy per horizontal metre psi(r, W).

    ``psi(r, W) = inf_{vh in U(r)} P(vh, r*vh, W) / vh``.

    The inner one-dimensional minimization uses a vectorized grid followed by
    bounded Brent refinement around the best grid bracket.  Returns ``+inf``
    for infeasible slopes (including the VRS dead zones
    ``(-1/30, 0) U (0, 1/30)``).
    """
    r = float(r)
    W = float(W)
    if not (math.isfinite(W) and W > 0.0):
        raise ValueError(f"W must be finite > 0, got {W!r}")
    if not math.isfinite(r):
        return math.inf
    if abs(r) < 1e-13:
        r = 0.0
    interval = feasible_vh_interval(r)
    if interval is None:
        return math.inf
    lo, hi = interval
    if hi - lo <= 1e-11:
        vh = 0.5 * (lo + hi)
        if vh <= 0.0:
            return math.inf
        return float(_physics.evaluate_gong_power(vh, r * vh, W)) / vh

    vhs = np.linspace(lo, hi, int(n_grid))
    P = _physics.gong_power_vec(vhs, r * vhs, W)
    vals = P / vhs
    k = int(np.argmin(vals))
    best = float(vals[k])
    if refine and n_grid >= 5:
        a = float(vhs[max(k - 1, 0)])
        b = float(vhs[min(k + 1, len(vhs) - 1)])
        if b > a + 1e-12:
            def f(v: float) -> float:
                return _ratio_scalar(v, r, W)
            try:
                res = minimize_scalar(f, bounds=(a, b), method="bounded",
                                      options={"xatol": 1e-10, "maxiter": 200})
                if res.x is not None and math.isfinite(float(res.fun)):
                    best = min(best, float(res.fun))
            except Exception:
                pass
    return float(best)


# ---------------------------------------------------------------------------
# Convex envelope psi**
# ---------------------------------------------------------------------------
def _lower_convex_hull(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lower convex hull (greatest convex minorant on sampled points)."""
    idx: List[int] = []
    n = len(x)
    for i in range(n):
        while len(idx) >= 2:
            i1, i2 = idx[-2], idx[-1]
            cross = ((x[i2] - x[i1]) * (y[i] - y[i2])
                     - (y[i2] - y[i1]) * (x[i] - x[i2]))
            if cross <= 1e-14:
                idx.pop()
            else:
                break
        idx.append(i)
    ia = np.asarray(idx, dtype=int)
    return x[ia].copy(), y[ia].copy()


def _greedy_simplify_indices(x: np.ndarray, y: np.ndarray,
                             tol: float) -> List[int]:
    """Greedy vertex reduction of a convex chain with max chord error <= tol."""
    n = len(x)
    if n <= 2:
        return list(range(n))
    keep = [0]
    i = 0
    while i < n - 1:
        best = i + 1
        xi, yi = x[i], y[i]
        # Choose the farthest k whose chord from i to k stays within tol of
        # every intermediate vertex (for a convex chain the chord is above).
        for k in range(i + 2, n):
            xk = x[k]
            dx = xk - xi
            if dx <= 1e-15:
                continue
            chord = yi + (y[k] - yi) * (x[i + 1:k] - xi) / dx
            dev = float(np.max(chord - y[i + 1:k]))
            if dev <= tol:
                best = k
        keep.append(best)
        i = best
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return keep


def _simplify_convex_chain(x: np.ndarray, y: np.ndarray,
                           tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Simplify convex chain while forcing the r=0 vertex to remain exact."""
    n = len(x)
    if n <= 2:
        return x.copy(), y.copy()
    zero_candidates = np.where(np.abs(x) <= 1e-14)[0]
    mandatory = [0]
    if zero_candidates.size > 0:
        z = int(zero_candidates[0])
        if 0 < z < n - 1:
            mandatory.append(z)
    mandatory.append(n - 1)
    mandatory = sorted(set(mandatory))

    keep: List[int] = []
    for a, b in zip(mandatory[:-1], mandatory[1:]):
        if b <= a:
            continue
        sub = _greedy_simplify_indices(x[a:b + 1], y[a:b + 1], tol)
        sub_abs = [a + j for j in sub]
        if keep and sub_abs and keep[-1] == sub_abs[0]:
            sub_abs = sub_abs[1:]
        keep.extend(sub_abs)
    if not keep:
        keep = [0, n - 1]
    if keep[0] != 0:
        keep.insert(0, 0)
    if keep[-1] != n - 1:
        keep.append(n - 1)
    ia = np.asarray(sorted(set(keep)), dtype=int)
    return x[ia].copy(), y[ia].copy()


class PsiEnvelope:
    """Numerically constructed lower convex envelope ``psi**`` for a weight W.

    Attributes
    ----------
    W : float
    sample_r, sample_psi : np.ndarray
        Adaptive slope samples used to build the hull.
    hull_r, hull_psi : np.ndarray
        Dense lower convex hull vertices.
    break_r, break_psi : np.ndarray
        Tolerance-controlled simplified convex chain vertices used by the LP.
    line_slopes, line_intercepts : np.ndarray
        Affine pieces ``a_j * r + b_j`` whose max equals the simplified chain
        on ``[R_MIN, R_MAX]``.
    slope_validation_gap : float
        Largest observed ``chord - psi`` at validation midpoints on hull
        segments (an overestimation diagnostic for the adaptive sampling).
    lin_tol : float
        Maximum chord error allowed while simplifying the dense hull.
    """

    def __init__(self, W: float, *, n_per_branch: int = 161,
                 adaptive_tol: float = 2e-4, lin_tol: float = 2e-4,
                 n_vh_grid: int = 65, max_adaptive_rounds: int = 5):
        self.W = float(W)
        if not (math.isfinite(self.W) and self.W > 0.0):
            raise ValueError(f"W must be finite > 0, got {W!r}")
        self.n_per_branch = int(n_per_branch)
        self.adaptive_tol = float(adaptive_tol)
        self.lin_tol = float(lin_tol)
        self.n_vh_grid = int(n_vh_grid)
        self.max_adaptive_rounds = int(max_adaptive_rounds)
        self.r_min = R_MIN
        self.r_max = R_MAX

        neg = np.linspace(R_MIN, -R_DEAD, self.n_per_branch)
        pos = np.linspace(R_DEAD, R_MAX, self.n_per_branch)
        # Include the active-set kink slopes where the feasible vh upper
        # bound switches between vh_max and vz_max/|r|.  Without these exact
        # points the lower hull can miss a sharp local dip (for example at
        # r = -3/15 = -0.2 and r = 6/15 = 0.4).
        critical = np.asarray([
            0.0,
            R_DEAD,
            -R_DEAD,
            -VZ_DESC_ABS_MAX / VH_MAX,   # -0.2
            VZ_CLIMB_MAX / VH_MAX,       # +0.4
            R_MIN,
            R_MAX,
        ], dtype=float)
        critical = critical[(critical >= R_MIN - 1e-15) & (critical <= R_MAX + 1e-15)]
        r = np.unique(np.concatenate([neg, pos, critical]))
        vals = np.asarray(
            [psi(float(x), self.W, n_grid=self.n_vh_grid, refine=True) for x in r],
            dtype=float,
        )
        if not np.all(np.isfinite(vals)):
            raise RuntimeError("psi evaluation produced non-finite values on feasible grid")

        worst_gap = 0.0
        rounds_used = 0
        added_total = 0
        for round_idx in range(max(1, self.max_adaptive_rounds)):
            rounds_used = round_idx + 1
            hr, hv = _lower_convex_hull(r, vals)
            additions: List[Tuple[float, float]] = []
            worst_gap = 0.0
            for j in range(len(hr) - 1):
                ra, rb = float(hr[j]), float(hr[j + 1])
                fa, fb = float(hv[j]), float(hv[j + 1])
                if rb - ra <= 1e-12:
                    continue
                for frac in (0.25, 0.5, 0.75):
                    rm = ra + frac * (rb - ra)
                    if rm <= R_MIN or rm >= R_MAX:
                        continue
                    # Skip VRS dead-zone interiors where psi = +inf.
                    if (0.0 < rm < R_DEAD) or (-R_DEAD < rm < 0.0):
                        continue
                    fm = psi(rm, self.W, n_grid=self.n_vh_grid, refine=True)
                    if not math.isfinite(fm):
                        continue
                    chord = fa + (fb - fa) * (rm - ra) / (rb - ra)
                    gap = chord - fm
                    if gap > 0.0:
                        worst_gap = max(worst_gap, gap)
                        if gap > self.adaptive_tol:
                            additions.append((rm, fm))
            if not additions:
                break
            # Merge additions (deduplicate within tiny tolerance)
            add_r = np.asarray([a[0] for a in additions], dtype=float)
            add_v = np.asarray([a[1] for a in additions], dtype=float)
            order = np.argsort(add_r)
            add_r, add_v = add_r[order], add_v[order]
            new_r = [x for x in r.tolist()]
            new_v = [x for x in vals.tolist()]
            for ar, av in zip(add_r, add_v):
                if np.min(np.abs(r - ar)) > 1e-10:
                    new_r.append(float(ar))
                    new_v.append(float(av))
            if len(new_r) > 4000:
                break
            ord2 = np.argsort(new_r)
            r = np.asarray(new_r, dtype=float)[ord2]
            vals = np.asarray(new_v, dtype=float)[ord2]
            added_total += len(additions)

        # Final hull from the latest samples
        hr, hv = _lower_convex_hull(r, vals)
        self.sample_r = r
        self.sample_psi = vals
        self.hull_r = hr
        self.hull_psi = hv
        self.slope_validation_gap = float(worst_gap)
        self.adaptive_rounds = int(rounds_used)
        self.adaptive_added = int(added_total)

        # Simplify convex chain with tolerance.
        br, bv = _simplify_convex_chain(hr, hv, self.lin_tol)
        if len(br) < 2:
            br, bv = hr.copy(), hv.copy()
        slopes = np.diff(bv) / np.diff(br)
        if len(slopes) > 1 and np.any(np.diff(slopes) < -1e-9):
            # Fall back to unsimplified hull if numerical noise broke convexity
            br, bv = hr.copy(), hv.copy()
            slopes = np.diff(bv) / np.diff(br)
        self.break_r = br
        self.break_psi = bv
        self.line_slopes = slopes
        self.line_intercepts = bv[:-1] - slopes * br[:-1]
        self.n_lines = int(len(slopes))

        # Conservative numerical error diagnostics (J/m)
        self.max_slope_overestimate = max(float(self.slope_validation_gap),
                                          float(self.lin_tol))

    def psi_star(self, r: Any) -> Any:
        """Evaluate the simplified convex envelope (``+inf`` outside conv(R))."""
        arr = np.asarray(r, dtype=float)
        scalar = arr.ndim == 0
        flat = np.atleast_1d(arr).astype(float, copy=False)
        out = np.full(flat.shape, np.inf, dtype=float)
        mask = (flat >= self.r_min - 1e-9) & (flat <= self.r_max + 1e-9)
        if np.any(mask):
            rr = np.clip(flat[mask], self.r_min, self.r_max)
            out[mask] = np.interp(rr, self.break_r, self.break_psi)
        if scalar:
            return float(out[0])
        return out

    def line_values(self, r: Any) -> np.ndarray:
        """All affine pieces at r; shape (..., n_lines)."""
        arr = np.asarray(r, dtype=float)
        return arr[..., None] * self.line_slopes + self.line_intercepts

    def __repr__(self) -> str:
        return (f"PsiEnvelope(W={self.W:.6g}, n_hull={len(self.hull_r)}, "
                f"n_lines={self.n_lines}, "
                f"slope_gap={self.slope_validation_gap:.2e}, "
                f"lin_tol={self.lin_tol:.2e})")


_ENVELOPE_CACHE: Dict[Tuple[Any, ...], PsiEnvelope] = {}


def get_psi_envelope(W: float, *, n_per_branch: int = 161,
                     adaptive_tol: float = 2e-4, lin_tol: float = 2e-4,
                     n_vh_grid: int = 65,
                     max_adaptive_rounds: int = 5) -> PsiEnvelope:
    """Cached ``PsiEnvelope`` builder keyed by W and numerical settings."""
    key = (float(W), int(n_per_branch), float(adaptive_tol), float(lin_tol),
           int(n_vh_grid), int(max_adaptive_rounds))
    env = _ENVELOPE_CACHE.get(key)
    if env is None:
        env = PsiEnvelope(W, n_per_branch=n_per_branch,
                          adaptive_tol=adaptive_tol, lin_tol=lin_tol,
                          n_vh_grid=n_vh_grid,
                          max_adaptive_rounds=max_adaptive_rounds)
        _ENVELOPE_CACHE[key] = env
    return env


def psi_star(r: Any, W: float, **kwargs: Any) -> Any:
    """Convenience wrapper: simplified convex envelope psi**(r, W)."""
    return get_psi_envelope(W, **kwargs).psi_star(r)


# ---------------------------------------------------------------------------
# Pure vertical energy rates
# ---------------------------------------------------------------------------
_VERTICAL_RATE_CACHE: Dict[Tuple[float, int], Tuple[float, float, float, float]] = {}


def vertical_energy_rates(W: float, n_grid: int = 401
                          ) -> Tuple[float, float, float, float]:
    """Optimal pure-vertical energy per metre and optimal vertical speeds.

    Returns
    -------
    (beta_up, beta_dn, vz_up, vz_dn)
        beta_up = min_{vz in [0.5,6]} P(0,vz,W)/vz  [J/m]
        beta_dn = min_{vz in [-3,-0.5]} P(0,vz,W)/|vz|  [J/m]
        vz_up, vz_dn are the corresponding optimal vertical speeds (m/s).
    """
    W = float(W)
    if not (math.isfinite(W) and W > 0.0):
        raise ValueError(f"W must be finite > 0, got {W!r}")
    key = (W, int(n_grid))
    hit = _VERTICAL_RATE_CACHE.get(key)
    if hit is not None:
        return hit

    def _opt(sign: int) -> Tuple[float, float]:
        if sign > 0:
            grid = np.linspace(VZ_CLIMB_MIN, VZ_CLIMB_MAX, int(n_grid))
        else:
            grid = np.linspace(-VZ_DESC_ABS_MAX, -VZ_DESC_ABS_MIN, int(n_grid))
        P = _physics.gong_power_vec(np.zeros_like(grid), grid, W)
        rate = P / np.abs(grid)
        k = int(np.argmin(rate))
        best = float(rate[k])
        vz_best = float(grid[k])
        a = float(grid[max(k - 1, 0)])
        b = float(grid[min(k + 1, len(grid) - 1)])
        if b > a + 1e-12:
            def f(vz: float) -> float:
                return float(_physics.evaluate_gong_power(0.0, vz, W)) / abs(vz)
            try:
                res = minimize_scalar(f, bounds=(a, b), method="bounded",
                                      options={"xatol": 1e-10, "maxiter": 200})
                if res.x is not None and math.isfinite(float(res.fun)):
                    if float(res.fun) < best:
                        best = float(res.fun)
                        vz_best = float(res.x)
            except Exception:
                pass
        return best, vz_best

    beta_up, vz_up = _opt(+1)
    beta_dn, vz_dn = _opt(-1)
    res = (float(beta_up), float(beta_dn), float(vz_up), float(vz_dn))
    _VERTICAL_RATE_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class HeightProfile:
    """Result of the continuous-height convex obstacle problem.

    The physical vertical profile is::

        (s=0, z0) --vertical climb--> (s=0, z[0])
                    --horizontal z(s)--> (s=L, z[-1])
                    --vertical descent--> (s=L, z1)

    ``z`` is the horizontal AC profile satisfying ``z(s) >= h(s)``; its
    values at the grid endpoints are the heights after the start vertical
    maneuver and before the end vertical maneuver.  Physical endpoints are
    always the requested ``z0`` and ``z1``.
    """

    L: float
    z0: float
    z1: float
    W: float
    energy: float
    energy_horizontal: float
    energy_vertical_start: float
    energy_vertical_end: float
    s: np.ndarray
    z: np.ndarray
    h: np.ndarray
    slopes: np.ndarray
    ds: np.ndarray
    psi_star_slopes: np.ndarray
    clearance_profile: Optional[ClearanceProfile]
    psi_envelope: PsiEnvelope
    beta_up: float
    beta_dn: float
    vz_up: float
    vz_dn: float
    n_segments: int
    lp_status: int
    lp_message: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Make both ``res.energy`` and ``E, profile = continuous_height_energy(...)``
    # work naturally.
    def __iter__(self):
        yield self.energy
        yield self

    @property
    def z_start_horizontal(self) -> float:
        return float(self.z[0])

    @property
    def z_end_horizontal(self) -> float:
        return float(self.z[-1])

    @property
    def vertical_climb_start(self) -> float:
        return max(0.0, float(self.z[0] - self.z0))

    @property
    def vertical_descent_end(self) -> float:
        return max(0.0, float(self.z[-1] - self.z1))

    def height_at(self, s_query: Any) -> Any:
        """Horizontal profile z(s) by piecewise-linear interpolation on the grid."""
        arr = np.asarray(s_query, dtype=float)
        scalar = arr.ndim == 0
        flat = np.atleast_1d(arr).astype(float, copy=False)
        if len(self.s) == 1:
            out = np.full(flat.shape, float(self.z[0]))
        else:
            out = np.interp(flat, self.s, self.z)
        if scalar:
            return float(out[0])
        return out

    def full_polyline(self) -> List[Tuple[float, float]]:
        """Full physical (s, z) polyline including endpoint vertical segments."""
        pts: List[Tuple[float, float]] = [(0.0, float(self.z0))]
        # vertical climb at s=0 (skip if zero)
        if abs(float(self.z[0]) - float(self.z0)) > 1e-12:
            pts.append((0.0, float(self.z[0])))
        if len(self.s) == 1:
            pts.append((float(self.s[0]), float(self.z[0])))
        else:
            for si, zi in zip(self.s[1:], self.z[1:]):
                pts.append((float(si), float(zi)))
        if abs(float(self.z[-1]) - float(self.z1)) > 1e-12:
            pts.append((float(self.L), float(self.z1)))
        else:
            # ensure endpoint exactly (L, z1)
            pts[-1] = (float(self.L), float(self.z1))
        return pts

    def min_clearance_margin(self) -> float:
        if len(self.h) == 0:
            return 0.0
        return float(np.min(self.z - self.h))

    def max_slope(self) -> float:
        if len(self.slopes) == 0:
            return 0.0
        return float(np.max(self.slopes))

    def min_slope(self) -> float:
        if len(self.slopes) == 0:
            return 0.0
        return float(np.min(self.slopes))

    def is_feasible(self, tol: float = 1e-6) -> bool:
        """Basic post-solve feasibility checks (obstacle, slope, endpoints)."""
        if self.z0 > self.z[0] + tol:
            return False
        if self.z1 > self.z[-1] + tol:
            return False
        if len(self.h) and self.min_clearance_margin() < -tol:
            return False
        if len(self.slopes):
            if self.min_slope() < R_MIN - tol or self.max_slope() > R_MAX + tol:
                return False
        return True

    def energy_breakdown(self) -> Dict[str, float]:
        return {
            "total": float(self.energy),
            "horizontal": float(self.energy_horizontal),
            "vertical_start": float(self.energy_vertical_start),
            "vertical_end": float(self.energy_vertical_end),
        }


# ---------------------------------------------------------------------------
# LP solver on a fixed s-grid
# ---------------------------------------------------------------------------
def _build_s_grid(L: float, breakpoints: Sequence[float],
                  n_segments: int) -> np.ndarray:
    """Merge user/profile breakpoints with a uniform subdivision.

    Every profile breakpoint is included exactly.  Each base interval is
    subdivided into ``m = max(1, ceil(length / (L/n_segments)))`` equal
    subintervals, so the total number of segments is approximately
    ``n_segments + O(#merge breakpoints)``.
    """
    n_segments = max(1, int(n_segments))
    target = L / float(n_segments)
    raw = [0.0, L]
    for b in breakpoints:
        fb = float(b)
        if -1e-9 <= fb <= L + 1e-9:
            raw.append(min(max(fb, 0.0), L))
    arr = np.asarray(sorted(raw), dtype=float)
    # Deduplicate with a small tolerance, preferring exact endpoints.
    dedup = [0.0]
    tol = 1e-10 * max(1.0, L)
    for x in arr:
        if x - dedup[-1] > tol:
            dedup.append(float(x))
    if L - dedup[-1] <= tol:
        dedup[-1] = L
    else:
        dedup.append(L)
    s_parts: List[float] = [dedup[0]]
    for a, b in zip(dedup[:-1], dedup[1:]):
        length = b - a
        if length <= 1e-15:
            continue
        m = max(1, int(math.ceil(length / target - 1e-12)))
        pts = np.linspace(a, b, m + 1)[1:]
        s_parts.extend(pts.tolist())
    s = np.asarray(s_parts, dtype=float)
    s[0] = 0.0
    s[-1] = L
    # remove possible duplicate due to floating endpoints
    if np.any(np.diff(s) <= 0.0):
        keep = [0]
        for i in range(1, len(s)):
            if s[i] - s[keep[-1]] > tol:
                keep.append(i)
        s = s[keep]
        s[-1] = L
    return s


def _solve_lp_on_grid(s: np.ndarray, h_nodes: np.ndarray,
                      z0: float, z1: float, envelope: PsiEnvelope,
                      beta_up: float, beta_dn: float, W: float,
                      clearance_profile: Optional[ClearanceProfile],
                      metadata: Optional[Dict[str, Any]] = None) -> HeightProfile:
    N = len(s) - 1
    if N <= 0:
        raise ValueError("s grid must contain at least one segment")
    ds = np.diff(s)
    if np.any(ds <= 0.0):
        raise ValueError("s grid must be strictly increasing")
    if not np.all(np.isfinite(h_nodes)):
        raise ValueError("clearance profile has non-finite values on grid")

    # Variable layout:
    #   z_i: indices 0 .. N          (N+1 variables)
    #   t_i: indices N+1 .. 2N       (N variables, psi** per segment)
    V = 2 * N + 1
    n_z = N + 1
    n_t = N

    c = np.zeros(V, dtype=float)
    c[0] = float(beta_up)          # vertical climb at s=0: beta_up * (z_0-z0)
    c[N] = float(beta_dn)          # vertical descent at s=L: beta_dn*(z_N-z1)
    c[n_z:] = ds                   # sum ds_i * t_i

    bounds: List[Tuple[Optional[float], Optional[float]]] = []
    for i in range(n_z):
        lo = float(h_nodes[i])
        if i == 0:
            lo = max(lo, float(z0))
        if i == N:
            lo = max(lo, float(z1))
        bounds.append((lo, None))
    for _ in range(n_t):
        bounds.append((0.0, None))

    K = envelope.n_lines
    a_lines = envelope.line_slopes
    b_lines = envelope.line_intercepts
    ii = np.arange(N, dtype=int)

    def _solve_with_lines(sel: Sequence[int]):
        Ksel = len(sel)
        sel_arr = np.asarray(sel, dtype=int)
        a_sel = a_lines[sel_arr]
        b_sel = b_lines[sel_arr]
        n_rows = 2 * N + N * Ksel
        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        data: List[np.ndarray] = []
        rhs = np.empty(n_rows, dtype=float)
        row = 0
        # Slope lower bound: z_{i+1} - z_i >= r_min * ds_i
        rows.append(row + ii)
        cols.append(ii)
        data.append(np.ones(N, dtype=float))
        rows.append(row + ii)
        cols.append(ii + 1)
        data.append(-np.ones(N, dtype=float))
        rhs[row:row + N] = -envelope.r_min * ds
        row += N
        # Slope upper bound: z_{i+1} - z_i <= r_max * ds_i
        rows.append(row + ii)
        cols.append(ii + 1)
        data.append(np.ones(N, dtype=float))
        rows.append(row + ii)
        cols.append(ii)
        data.append(-np.ones(N, dtype=float))
        rhs[row:row + N] = envelope.r_max * ds
        row += N
        # Epigraph constraints for the selected affine pieces:
        #   a_j * (z_{i+1}-z_i) + b_j * ds_i <= ds_i * t_i
        for i in range(N):
            r0 = row + i * Ksel
            r_idx = np.arange(r0, r0 + Ksel, dtype=int)
            rows.append(r_idx)
            cols.append(np.full(Ksel, i + 1, dtype=int))
            data.append(a_sel)
            rows.append(r_idx)
            cols.append(np.full(Ksel, i, dtype=int))
            data.append(-a_sel)
            rows.append(r_idx)
            cols.append(np.full(Ksel, n_z + i, dtype=int))
            data.append(np.full(Ksel, -ds[i], dtype=float))
            rhs[r0:r0 + Ksel] = -b_sel * ds[i]
        row += N * Ksel
        A = coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_rows, V),
        ).tocsc()
        res_loc = linprog(c, A_ub=A, b_ub=rhs, bounds=bounds, method="highs",
                          options={"presolve": True})
        return res_loc, n_rows

    # Cutting-plane epigraph: only the affine piece active at each segment's
    # slope can be binding (psi** is the maximum of its supporting lines).
    # Start with a representative subset, solve, add active lines where the
    # relaxed epigraph variable lies below psi**(slope), and repeat.  Once no
    # segment violates psi**, every full-catalog line is satisfied at the
    # current solution, so the restricted optimum equals the full LP optimum.
    target_r = (-0.36, -0.2, -R_DEAD, 0.0, R_DEAD, 0.2, 0.4, 0.466)
    init_sel = {0, K - 1}
    for rr in target_r:
        vals = a_lines * rr + b_lines
        init_sel.add(int(np.argmax(vals)))
    if K > 12:
        for j in range(0, K, max(1, K // 10)):
            init_sel.add(int(j))
    else:
        init_sel.update(range(K))
    sel = sorted(init_sel)
    res = None
    n_rows = 0
    lines_used = len(sel)
    if K <= 24:
        res, n_rows = _solve_with_lines(list(range(K)))
        lines_used = K
    else:
        rounds = 0
        for _round in range(14):
            rounds += 1
            res, n_rows = _solve_with_lines(sel)
            lines_used = len(sel)
            if not res.success:
                break
            x_try = np.asarray(res.x, dtype=float)
            z_try = x_try[:n_z]
            t_try = x_try[n_z:]
            sl_try = np.diff(z_try) / ds
            sl_eval = np.clip(sl_try, envelope.r_min, envelope.r_max)
            req = np.asarray(envelope.psi_star(sl_eval), dtype=float)
            tol = 1e-7 * np.maximum(1.0, np.abs(req))
            viol = np.nonzero(t_try < req - tol)[0]
            if viol.size == 0:
                break
            new_sel = set(sel)
            for i_v in viol:
                rv = float(sl_eval[int(i_v)])
                j = int(np.searchsorted(envelope.break_r, rv, side="right") - 1)
                j = max(0, min(K - 1, j))
                new_sel.add(j)
                if j > 0:
                    new_sel.add(j - 1)
                if j + 1 < K:
                    new_sel.add(j + 1)
            if len(new_sel) == len(sel):
                break
            sel = sorted(new_sel)
        else:
            # Safety net: solve the full catalog if cutting-plane did not settle.
            res, n_rows = _solve_with_lines(list(range(K)))
            lines_used = K
        if res is not None and res.success:
            # Verify the restricted solution against the full catalog; fall
            # back to all lines on any residual violation.
            x_chk = np.asarray(res.x, dtype=float)
            sl_chk = np.diff(x_chk[:n_z]) / ds
            req_chk = np.asarray(
                envelope.psi_star(np.clip(sl_chk, envelope.r_min,
                                          envelope.r_max)), dtype=float)
            if np.any(x_chk[n_z:] < req_chk -
                      1e-6 * np.maximum(1.0, np.abs(req_chk))):
                res, n_rows = _solve_with_lines(list(range(K)))
                lines_used = K
    if res is None:
        res, n_rows = _solve_with_lines(list(range(K)))
        lines_used = K
    if not res.success:
        if int(res.status) == 2:
            raise HeightProfileInfeasibleError(
                "Continuous-height LP is infeasible: "
                f"L={float(s[-1]):.6g}, z0={z0:.6g}, z1={z1:.6g}, "
                f"max h={float(np.max(h_nodes)):.6g}, "
                f"slope bounds=[{envelope.r_min:.6g}, {envelope.r_max:.6g}], "
                f"status={res.status}, message={res.message}")
        raise RuntimeError(
            "Continuous-height LP failed: "
            f"status={res.status}, message={res.message}")

    x = np.asarray(res.x, dtype=float)
    z = x[:n_z].copy()
    t = x[n_z:].copy()
    slopes = np.diff(z) / ds
    # Clip only solver-tolerance-level slope violations for psi evaluation
    slopes_eval = np.clip(slopes, envelope.r_min, envelope.r_max)
    psi_vals = np.asarray(envelope.psi_star(slopes_eval), dtype=float)
    if not np.all(np.isfinite(psi_vals)):
        raise RuntimeError("psi_star returned non-finite on LP slopes")

    energy_horiz = float(np.sum(ds * psi_vals))
    z_start = float(z[0])
    z_end = float(z[-1])
    v_start = float(beta_up) * max(0.0, z_start - float(z0))
    v_end = float(beta_dn) * max(0.0, z_end - float(z1))
    energy = energy_horiz + v_start + v_end

    # Sanity checks with tolerances
    max_slope_viol = max(
        float(np.max(np.maximum(envelope.r_min - slopes, 0.0))),
        float(np.max(np.maximum(slopes - envelope.r_max, 0.0))),
    )
    margin = float(np.min(z - h_nodes))
    if max_slope_viol > 1e-5:
        raise RuntimeError(
            f"LP slope violation too large: {max_slope_viol:.3e}")
    if margin < -1e-5:
        raise RuntimeError(
            f"LP clearance violation too large: {margin:.3e}")
    lp_obj_energy = float(res.fun) - float(beta_up) * float(z0) - float(beta_dn) * float(z1)
    if abs(lp_obj_energy - energy) > 1e-4 * max(1.0, abs(energy)) + 1e-6:
        # The recomputed chain cost and LP objective should agree closely.
        # Keep the recomputed value but record the discrepancy.
        pass

    meta = dict(metadata or {})
    meta.update({
        "lp_objective_energy": lp_obj_energy,
        "lp_objective_abs_diff": abs(lp_obj_energy - energy),
        "lp_slope_violation": max_slope_viol,
        "lp_clearance_margin": margin,
        "psi_star_max_t_minus_line": float(np.max(t - psi_vals)) if len(t) else 0.0,
        "psi_star_max_line_minus_t": float(np.max(psi_vals - t)) if len(t) else 0.0,
        "lp_n_rows": int(n_rows),
        "lp_n_vars": int(V),
        "lp_n_lines": int(K),
    })

    return HeightProfile(
        L=float(s[-1]),
        z0=float(z0),
        z1=float(z1),
        W=float(W),
        energy=float(energy),
        energy_horizontal=float(energy_horiz),
        energy_vertical_start=float(v_start),
        energy_vertical_end=float(v_end),
        s=s.copy(),
        z=z,
        h=h_nodes.copy(),
        slopes=slopes,
        ds=ds,
        psi_star_slopes=psi_vals,
        clearance_profile=clearance_profile,
        psi_envelope=envelope,
        beta_up=float(beta_up),
        beta_dn=float(beta_dn),
        vz_up=float(vertical_energy_rates(W)[2]),
        vz_dn=float(vertical_energy_rates(W)[3]),
        n_segments=int(N),
        lp_status=int(res.status),
        lp_message=str(res.message),
        metadata=meta,
    )


def _solve_zero_length(L: float, z0: float, z1: float,
                       h_profile: Any, clearance: Optional[ClearanceProfile],
                       h_callable: Optional[Callable],
                       W: float, envelope: PsiEnvelope,
                       beta_up: float, beta_dn: float) -> HeightProfile:
    if clearance is not None:
        h0 = float(clearance.value_at(0.0))
    elif h_callable is not None:
        h0 = float(h_callable(0.0))
    else:
        h0 = 0.0
    if not math.isfinite(h0):
        raise ValueError("clearance at s=0 is non-finite")
    Z = max(float(z0), float(z1), h0)
    v_start = float(beta_up) * max(0.0, Z - float(z0))
    v_end = float(beta_dn) * max(0.0, Z - float(z1))
    energy = v_start + v_end
    meta = {"lp_n_rows": 0, "lp_n_vars": 0, "lp_n_lines": 0,
            "zero_length_case": True}
    return HeightProfile(
        L=float(L),
        z0=float(z0),
        z1=float(z1),
        W=float(W),
        energy=float(energy),
        energy_horizontal=0.0,
        energy_vertical_start=float(v_start),
        energy_vertical_end=float(v_end),
        s=np.asarray([0.0], dtype=float),
        z=np.asarray([Z], dtype=float),
        h=np.asarray([h0], dtype=float),
        slopes=np.asarray([], dtype=float),
        ds=np.asarray([], dtype=float),
        psi_star_slopes=np.asarray([], dtype=float),
        clearance_profile=clearance,
        psi_envelope=envelope,
        beta_up=float(beta_up),
        beta_dn=float(beta_dn),
        vz_up=float(vertical_energy_rates(W)[2]),
        vz_dn=float(vertical_energy_rates(W)[3]),
        n_segments=0,
        lp_status=0,
        lp_message="zero-length path handled analytically",
        metadata=meta,
    )


def _continuous_height_solve(L: float, z0: float, z1: float,
                             clearance: Optional[ClearanceProfile],
                             h_callable: Optional[Callable],
                             W: float, envelope: PsiEnvelope,
                             beta_up: float, beta_dn: float,
                             *, n_segments: int,
                             metadata: Optional[Dict[str, Any]] = None) -> HeightProfile:
    L = float(L)
    if L <= 1e-12:
        return _solve_zero_length(L, z0, z1, None, clearance, h_callable,
                                  W, envelope, beta_up, beta_dn)

    if clearance is not None:
        breaks = clearance.breakpoints
    else:
        breaks = np.asarray([0.0, L], dtype=float)
    s = _build_s_grid(L, breaks, n_segments)
    if clearance is not None:
        h_nodes = np.asarray(clearance.value_at(s), dtype=float)
    else:
        # callable: evaluate at grid nodes (piecewise-linear approximation)
        vals = []
        for si in s:
            hv = float(h_callable(float(si)))
            if not math.isfinite(hv):
                raise ValueError(f"clearance callable returned non-finite at s={si}")
            vals.append(hv)
        h_nodes = np.asarray(vals, dtype=float)
    if np.any(h_nodes < -1e-9):
        # Allow tiny negative values? h is a height lower bound; negative
        # values are harmless but surface likely data error only if extreme.
        pass
    meta = dict(metadata or {})
    meta.update({
        "n_segments_requested": int(n_segments),
        "n_segments_actual": int(len(s) - 1),
        "h_breakpoints": int(len(breaks)),
    })
    return _solve_lp_on_grid(s, h_nodes, z0, z1, envelope,
                             beta_up, beta_dn, W, clearance, metadata=meta)


def continuous_height_energy(L: float, z0: float, z1: float,
                             h_profile: Any, W: float, *,
                             n_segments: int = 200,
                             envelope: Optional[PsiEnvelope] = None,
                             n_slope_per_branch: int = 161,
                             adaptive_tol: float = 2e-4,
                             lin_tol: float = 2e-4,
                             n_vh_grid: int = 65,
                             max_adaptive_rounds: int = 5,
                             auto_refine: bool = False,
                             refine_tol: float = 1e-5,
                             max_refine: int = 2) -> HeightProfile:
    """Solve the continuous-height energy-optimal obstacle profile.

    Parameters
    ----------
    L : float
        Horizontal path length (m), >= 0.
    z0, z1 : float
        Physical start/end altitudes (m).
    h_profile : ClearanceProfile | callable | sequence
        Clearance lower bound ``h(s)`` on ``[0, L]``.  A sequence of
        ``(s, h)`` points is interpreted as continuous piecewise-linear;
        a sequence of ``(s0, s1, height)`` windows as closed step windows.
    W : float
        Total vehicle weight (N).
    n_segments : int
        Target number of horizontal segments in the LP grid.  Profile
        breakpoints are always included in addition to this subdivision.
    envelope : PsiEnvelope, optional
        Pre-built convex envelope (e.g. reused across arcs with the same W).
    auto_refine : bool
        If True, solve on ``n_segments``, ``2*n_segments``, ... until the
        relative energy change is <= ``refine_tol`` or ``max_refine``
        doublings have been performed.
    refine_tol, max_refine : float, int
        Convergence controls for ``auto_refine``.

    Returns
    -------
    HeightProfile
        Result object carrying ``energy`` and the full horizontal profile.
        It is also iterable as ``(energy, profile)`` for convenience:
        ``E, prof = continuous_height_energy(...)`` works.

    Raises
    ------
    HeightProfileInfeasibleError
        If the LP reports infeasibility.
    ValueError
        For invalid lengths/weights/clearance inputs.
    """
    L = float(L)
    z0 = float(z0)
    z1 = float(z1)
    W = float(W)
    if not math.isfinite(L) or L < 0.0:
        raise ValueError(f"L must be finite >= 0, got {L!r}")
    if not (math.isfinite(z0) and math.isfinite(z1)):
        raise ValueError(f"z0, z1 must be finite, got {z0!r}, {z1!r}")
    if not (math.isfinite(W) and W > 0.0):
        raise ValueError(f"W must be finite > 0, got {W!r}")

    clearance, h_callable = _normalize_clearance(L, h_profile)
    if envelope is None:
        envelope = get_psi_envelope(
            W, n_per_branch=n_slope_per_branch,
            adaptive_tol=adaptive_tol, lin_tol=lin_tol,
            n_vh_grid=n_vh_grid, max_adaptive_rounds=max_adaptive_rounds)
    beta_up, beta_dn, _vz_up, _vz_dn = vertical_energy_rates(W)

    base_meta = {
        "n_segments_requested": int(n_segments),
        "auto_refine": bool(auto_refine),
        "refine_tol": float(refine_tol),
        "max_refine": int(max_refine),
    }
    if not auto_refine or L <= 1e-12:
        return _continuous_height_solve(
            L, z0, z1, clearance, h_callable, W, envelope,
            beta_up, beta_dn, n_segments=n_segments, metadata=base_meta)

    n_cur = max(1, int(n_segments))
    prev: Optional[HeightProfile] = None
    for level in range(int(max_refine) + 1):
        prof = _continuous_height_solve(
            L, z0, z1, clearance, h_callable, W, envelope,
            beta_up, beta_dn, n_segments=n_cur,
            metadata=dict(base_meta, refine_level=level))
        if prev is not None:
            rel = abs(prof.energy - prev.energy) / max(1.0, abs(prof.energy))
            if rel <= refine_tol:
                prof.metadata["converged"] = True
                prof.metadata["refine_relative_change"] = rel
                prof.metadata["refine_previous_energy"] = float(prev.energy)
                return prof
            prof.metadata["refine_relative_change"] = rel
            prof.metadata["refine_previous_energy"] = float(prev.energy)
        prev = prof
        n_cur *= 2
    if prev is not None:
        prev.metadata["converged"] = False
    return prev


@dataclass
class RealizedSegment:
    """One physically flyable segment of a realized height profile."""

    kind: str                 # "horizontal" | "vertical_start" | "vertical_end"
    s0: float
    s1: float
    z0: float
    z1: float
    slope: float
    length: float
    energy: float


@dataclass
class RealizedHeightProfile:
    """A physically realizable piecewise-linear height profile.

    The convexified LP solution may contain slopes in the VRS dead zone or
    on a chord of ``psi**``.  Following the T-2 two-slope construction in the Supplementary Material
    (Theorem A2), each LP segment is
    replaced by at most two segments with feasible slopes chosen from the
    convex-envelope breakpoints, preserving endpoints, staying above the
    chord (hence above the clearance profile), and preserving the LP energy
    up to the envelope's numerical tolerance.
    """

    L: float
    z0: float
    z1: float
    W: float
    segments: List[RealizedSegment]
    energy: float
    energy_horizontal: float
    energy_vertical_start: float
    energy_vertical_end: float
    margin: float
    feasible: bool
    lp_energy: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def height_at(self, s_query: Any) -> Any:
        arr = np.asarray(s_query, dtype=float)
        scalar = arr.ndim == 0
        flat = np.atleast_1d(arr).astype(float, copy=False)
        out = np.full(flat.shape, float(self.z0), dtype=float)
        # Horizontal segments define z(s); vertical endpoint segments operate
        # at s=0 or s=L.  Prefer the horizontal envelope between them.
        hs = [seg for seg in self.segments if seg.kind == "horizontal"]
        if hs:
            s_pts = [hs[0].s0] + [seg.s1 for seg in hs]
            z_pts = [hs[0].z0] + [seg.z1 for seg in hs]
            out = np.interp(flat, s_pts, z_pts)
        if scalar:
            return float(out[0])
        return out

    def horizontal_polyline(self) -> List[Tuple[float, float]]:
        """Horizontal (s, z) polyline including endpoint vertical maneuvers."""
        pts: List[Tuple[float, float]] = [(0.0, float(self.z0))]
        for seg in self.segments:
            if seg.kind == "vertical_start":
                pts.append((0.0, float(seg.z1)))
        hs = [seg for seg in self.segments if seg.kind == "horizontal"]
        for seg in hs:
            if abs(pts[-1][1] - seg.z0) > 1e-10:
                pts.append((seg.s0, float(seg.z0)))
            pts.append((seg.s1, float(seg.z1)))
        for seg in self.segments:
            if seg.kind == "vertical_end":
                if abs(pts[-1][1] - seg.z0) > 1e-10:
                    pts.append((self.L, float(seg.z0)))
                pts.append((self.L, float(seg.z1)))
        if abs(pts[-1][1] - self.z1) > 1e-10:
            pts.append((float(self.L), float(self.z1)))
        return pts

    def summary(self) -> Dict[str, Any]:
        return {
            "energy": float(self.energy),
            "energy_horizontal": float(self.energy_horizontal),
            "energy_vertical_start": float(self.energy_vertical_start),
            "energy_vertical_end": float(self.energy_vertical_end),
            "lp_energy": float(self.lp_energy),
            "margin": float(self.margin),
            "feasible": bool(self.feasible),
            "n_segments": len(self.segments),
        }


def realize_height_profile(res: HeightProfile, *,
                           clearance: Optional[ClearanceProfile] = None,
                           clearance_tol: float = 1e-5,
                           n_validate: int = 5) -> RealizedHeightProfile:
    """Convert a convexified LP solution into a physically feasible profile.

    Uses the T-2 construction: each LP segment with average slope ``rbar`` is
    represented by two segments whose slopes are consecutive convex-envelope
    breakpoints ``r1 <= rbar <= r2``, taking the larger slope first so the
    realized height stays above the chord (and hence above ``h(s)``).
    """
    if not isinstance(res, HeightProfile):
        raise TypeError("res must be a HeightProfile")
    env = res.psi_envelope
    br = np.asarray(env.break_r, dtype=float)
    if len(br) < 2:
        raise ValueError("degenerate psi envelope")
    # Ensure finite, feasible breakpoint values.
    br = br[(br >= R_MIN - 1e-12) & (br <= R_MAX + 1e-12)]
    br = np.unique(br)
    if len(br) < 2:
        raise ValueError("psi envelope has <2 feasible breakpoints")

    def _decompose(rbar: float, ds: float) -> List[Tuple[float, float]]:
        rbar = float(np.clip(rbar, R_MIN, R_MAX))
        idx = int(np.searchsorted(br, rbar))
        if idx < len(br) and abs(br[idx] - rbar) <= 1e-12:
            return [(float(br[idx]), float(ds))]
        if idx > 0 and abs(br[idx - 1] - rbar) <= 1e-12:
            return [(float(br[idx - 1]), float(ds))]
        idx = max(1, min(idx, len(br) - 1))
        r1 = float(br[idx - 1])
        r2 = float(br[idx])
        if r2 - r1 <= 1e-15:
            return [(r1, float(ds))]
        alpha = float(np.clip((rbar - r1) / (r2 - r1), 0.0, 1.0))
        # First high slope r2 then low slope r1 (T-2 ordering).
        len_hi = alpha * float(ds)
        len_lo = float(ds) - len_hi
        out: List[Tuple[float, float]] = []
        if len_hi > 1e-15:
            out.append((r2, len_hi))
        if len_lo > 1e-15:
            out.append((r1, len_lo))
        if not out:
            out.append((rbar, float(ds)))
        return out

    segments: List[RealizedSegment] = []
    e_horiz = 0.0
    psi_cache: Dict[float, float] = {}
    z_cursor = float(res.z0)
    # Endpoint vertical climb at s=0 (only upward per LP convention).
    z_start_h = float(res.z[0])
    e_vs = 0.0
    if z_start_h > res.z0 + 1e-12:
        e_vs = float(res.beta_up) * (z_start_h - float(res.z0))
        segments.append(RealizedSegment(
            "vertical_start", 0.0, 0.0, float(res.z0), z_start_h,
            0.0, z_start_h - float(res.z0), e_vs))
        z_cursor = z_start_h
    elif z_start_h < res.z0 - 1e-9:
        raise HeightProfileInfeasibleError(
            "realize_height_profile: horizontal start below physical z0")

    for i in range(len(res.s) - 1):
        s0 = float(res.s[i])
        s1 = float(res.s[i + 1])
        ds = s1 - s0
        if ds <= 1e-15:
            continue
        z0_seg = float(res.z[i])
        z1_seg = float(res.z[i + 1])
        if abs(z0_seg - z_cursor) > 1e-7:
            # LP grid is contiguous; tolerate only tiny numerical drift.
            if abs(z0_seg - z_cursor) > 1e-4 * max(1.0, abs(z_cursor)):
                raise RuntimeError(
                    f"realize_height_profile: discontinuous profile at s={s0}")
            z0_seg = z_cursor
        rbar = (z1_seg - z0_seg) / ds
        parts = _decompose(rbar, ds)
        # Adjust final endpoint to exact LP z1_seg to avoid drift.
        s_cur = s0
        z_cur = z0_seg
        for j, (r, length) in enumerate(parts):
            if j == len(parts) - 1:
                s_next = s1
                z_next = z1_seg
                length_eff = s_next - s_cur
                if length_eff <= 1e-15:
                    continue
            else:
                length_eff = length
                s_next = s_cur + length_eff
                z_next = z_cur + r * length_eff
            if abs(r) < 1e-12:
                r_use = 0.0
            elif abs(r) >= R_DEAD - 1e-12:
                r_use = float(r)
            else:
                raise RuntimeError(
                    f"realize_height_profile: infeasible slope {r} in dead zone")
            rkey = round(float(r_use), 12)
            pval = psi_cache.get(rkey)
            if pval is None:
                pval = float(psi(r_use, res.W))
                psi_cache[rkey] = pval
            e_seg = pval * length_eff
            segments.append(RealizedSegment(
                "horizontal", s_cur, s_next, z_cur, z_next,
                r_use, length_eff, e_seg))
            e_horiz += e_seg
            s_cur, z_cur = s_next, z_next
        z_cursor = z1_seg

    z_end_h = float(res.z[-1])
    e_ve = 0.0
    if z_end_h > res.z1 + 1e-12:
        e_ve = float(res.beta_dn) * (z_end_h - float(res.z1))
        segments.append(RealizedSegment(
            "vertical_end", float(res.L), float(res.L), z_end_h, float(res.z1),
            0.0, z_end_h - float(res.z1), e_ve))
    elif z_end_h < res.z1 - 1e-9:
        raise HeightProfileInfeasibleError(
            "realize_height_profile: horizontal end below physical z1")

    total = float(e_horiz + e_vs + e_ve)
    # Clearance validation on the realized horizontal profile.  Both the
    # realized profile and the clearance profile are piecewise linear, so
    # their difference attains its minimum at a union of their breakpoints.
    # Including every breakpoint (plus a dense sample for safety) makes the
    # admission test exact rather than a sparse-grid check.
    margin = float("inf")
    if clearance is not None:
        hs = [seg for seg in segments if seg.kind == "horizontal"]
        if not hs:
            margin = 0.0
        else:
            s_probe: List[float] = [0.0, float(res.L)]
            for seg in hs:
                s_probe.extend((float(seg.s0), float(seg.s1)))
                s_probe.extend(np.linspace(seg.s0, seg.s1,
                                           max(2, int(n_validate) + 1)).tolist())
            s_probe.extend(float(v) for v in clearance.breakpoints)
            s_arr = np.asarray(sorted(set(s_probe)), dtype=float)
            z_nodes = np.asarray([float(hs[0].s0)] + [float(seg.s1) for seg in hs],
                                 dtype=float)
            z_vals = np.asarray([float(hs[0].z0)] + [float(seg.z1) for seg in hs],
                                dtype=float)
            z_arr = np.interp(s_arr, z_nodes, z_vals)
            h_arr = np.asarray(clearance.value_at(s_arr), dtype=float)
            margin = float(np.min(z_arr - h_arr))
    else:
        margin = float(min(res.min_clearance_margin(), 0.0))
    feasible = bool(np.isfinite(total) and total >= 0.0
                    and margin >= -float(clearance_tol))
    return RealizedHeightProfile(
        L=float(res.L), z0=float(res.z0), z1=float(res.z1), W=float(res.W),
        segments=segments, energy=total, energy_horizontal=float(e_horiz),
        energy_vertical_start=float(e_vs), energy_vertical_end=float(e_ve),
        margin=float(margin), feasible=feasible,
        lp_energy=float(res.energy),
        metadata={"n_lp_segments": int(len(res.s) - 1),
                  "n_realized_segments": len(segments),
                  "clearance_tol": float(clearance_tol)})


__all__ = [
    "TAN_CLIMB", "TAN_DESC", "R_MIN", "R_MAX", "R_DEAD",
    "HeightProfileInfeasibleError",
    "ClearanceProfile",
    "clearance_from_windows", "clearance_from_points", "clearance_from_oracle",
    "clearance_from_oracle_path",
    "feasible_vh_interval", "psi", "PsiEnvelope", "get_psi_envelope",
    "psi_star", "vertical_energy_rates",
    "HeightProfile", "continuous_height_energy",
    "RealizedSegment", "RealizedHeightProfile", "realize_height_profile",
]
