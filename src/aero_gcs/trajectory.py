# -*- coding: utf-8 -*-
"""Online, obstacle-coupled trajectory planning for Aero-GCS.

The module replaces the legacy three-branch scalar evaluator with an explicit
trajectory planner.  For a query ``(p1, p2, payload)`` it

1. generates horizontal candidates on the tangent/visibility graph (direct,
   shortest bypass, and -- when enabled -- layered active-obstacle paths that
   avoid only the buildings taller than a critical altitude layer, allowing
   lower obstacles to be overflown);
2. extracts the exact closed-window clearance profile ``h(s)`` along each
   candidate polyline;
3. solves the continuous-height convexified problem for a physically
   realizable profile (``height_profile.realize_height_profile``) and validates
   the clearance margin pointwise;
4. returns an explicit 3D waypoint polyline, the realized profile and a
   certified path-independent lower bound.

All computations are performed at query time from static geometry and the
BEMT physics model; geometry caches only store static visibility/clearance
data, never an arc-energy table.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import physics as M
from . import height_profile as HP
from .constants import ENV_CONSTANTS

Q_MAX_KG = float(ENV_CONSTANTS["Q_max"])


@dataclass
class TrajectoryResult:
    """Result of one online arc-trajectory query."""

    branch: str
    cost_ub: float                  # realized feasible trajectory energy (J)
    cost_lb: float                  # certified affine lower bound (J)
    path_xy: Tuple[Tuple[float, float], ...]
    profile: Optional[HP.RealizedHeightProfile]
    polyline_3d: Tuple[Tuple[float, float, float], ...]
    clearance_margin: float
    feasible: bool
    stats: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "branch": self.branch,
            "cost_ub_J": float(self.cost_ub),
            "cost_lb_J": float(self.cost_lb),
            "feasible": bool(self.feasible),
            "clearance_margin_m": float(self.clearance_margin),
            "n_path_waypoints": len(self.path_xy),
            "n_polyline_points": len(self.polyline_3d),
            "stats": dict(self.stats),
        }


def _polyline_length(points: Sequence[Sequence[float]]) -> float:
    return float(sum(math.hypot(points[i + 1][0] - points[i][0],
                                points[i + 1][1] - points[i][1])
                     for i in range(len(points) - 1)))


def _point_at_s(path_xy: Sequence[Sequence[float]], s: float) -> Tuple[float, float]:
    """Interpolate a 2D polyline at arclength ``s``."""
    if len(path_xy) == 1:
        return float(path_xy[0][0]), float(path_xy[0][1])
    rem = max(0.0, float(s))
    for i in range(len(path_xy) - 1):
        x0, y0 = float(path_xy[i][0]), float(path_xy[i][1])
        x1, y1 = float(path_xy[i + 1][0]), float(path_xy[i + 1][1])
        seg = math.hypot(x1 - x0, y1 - y0)
        if rem <= seg + 1e-12:
            t = 0.0 if seg <= 1e-15 else min(1.0, rem / seg)
            return x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        rem -= seg
    return float(path_xy[-1][0]), float(path_xy[-1][1])


def _build_polyline_3d(path_xy: Sequence[Sequence[float]],
                       profile: HP.RealizedHeightProfile
                       ) -> Tuple[Tuple[float, float, float], ...]:
    """Build an explicit 3D polyline with vertical endpoint maneuvers.

    All horizontal path vertices are preserved (not only profile segment
    endpoints) so the returned 3D polyline exactly follows the planned ground
    track; altitudes are interpolated linearly on each realized profile piece.
    """
    pts: List[Tuple[float, float, float]] = []
    x0, y0 = _point_at_s(path_xy, 0.0)
    pts.append((x0, y0, float(profile.z0)))
    for seg in profile.segments:
        if seg.kind == "vertical_start":
            pts.append((x0, y0, float(seg.z1)))
    # cumulative arclength of horizontal waypoints
    cum = [0.0]
    for i in range(len(path_xy) - 1):
        cum.append(cum[-1] + math.hypot(path_xy[i + 1][0] - path_xy[i][0],
                                        path_xy[i + 1][1] - path_xy[i][1]))
    for seg in profile.segments:
        if seg.kind != "horizontal":
            continue
        s0, s1 = float(seg.s0), float(seg.s1)
        if s1 - s0 <= 1e-12:
            continue
        # collect path waypoints strictly inside (s0, s1), plus endpoints
        s_list = [s0]
        for s_w in cum:
            if s0 + 1e-9 < s_w < s1 - 1e-9:
                s_list.append(float(s_w))
        s_list.append(s1)
        for s in s_list:
            xq, yq = _point_at_s(path_xy, s)
            frac = (s - s0) / (s1 - s0)
            zq = float(seg.z0 + frac * (seg.z1 - seg.z0))
            if not pts or (abs(pts[-1][0] - xq) > 1e-9
                           or abs(pts[-1][1] - yq) > 1e-9
                           or abs(pts[-1][2] - zq) > 1e-8):
                pts.append((xq, yq, zq))
    for seg in profile.segments:
        if seg.kind == "vertical_end":
            xL, yL = _point_at_s(path_xy, profile.L)
            if abs(pts[-1][2] - seg.z0) > 1e-8 or abs(pts[-1][0] - xL) > 1e-9:
                pts.append((xL, yL, float(seg.z0)))
            pts.append((xL, yL, float(seg.z1)))
    x1, y1 = _point_at_s(path_xy, profile.L)
    if abs(pts[-1][2] - profile.z1) > 1e-8:
        pts.append((x1, y1, float(profile.z1)))
    elif abs(pts[-1][0] - x1) > 1e-9 or abs(pts[-1][1] - y1) > 1e-9:
        pts[-1] = (x1, y1, float(profile.z1))
    return tuple(pts)


_FAST_PROFILE_CACHE: Dict[float, Dict[str, float]] = {}


def _fast_profile_constants(W: float) -> Dict[str, float]:
    key = round(float(W), 6)
    hit = _FAST_PROFILE_CACHE.get(key)
    if hit is not None:
        return hit
    beta_up, beta_dn, vz_up, vz_dn = HP.vertical_energy_rates(float(W))
    c = {
        "beta_up": float(beta_up),
        "beta_dn": float(beta_dn),
        "vz_up": float(vz_up),
        "vz_dn": float(vz_dn),
        "psi0": float(HP.psi(0.0, float(W))),
        "P_cruise": float(M.compute_bemt_power(15.0, 0.0, float(W))),
    }
    _FAST_PROFILE_CACHE[key] = c
    return c


def _fast_realized_profile(path_xy: Sequence[Sequence[float]],
                           clearance: HP.ClearanceProfile,
                           z0: float, z1: float, W: float) -> HP.RealizedHeightProfile:
    """Construct a cheap, explicitly feasible piecewise-linear profile.

    Two analytic candidates are tried:

    * an angle-limited climb / cruise / descent profile when the entry and exit
      windows leave enough horizontal room;
    * a pure vertical climb at the start, level cruise at the highest clearance
      level, and pure vertical descent at the end (always feasible under the
      declared clearance-disjunction semantics).

    The profile is validated pointwise on the clearance breakpoints and on a
    dense sampling grid; the cheaper feasible candidate is returned.
    """
    L = _polyline_length(path_xy)
    segs = list(clearance.segments) if clearance is not None else []
    h_max = 0.0
    for a, b, ha, hb in segs:
        h_max = max(h_max, float(ha), float(hb))
    Z = max(float(h_max), float(z0), float(z1))
    consts = _fast_profile_constants(W)
    beta_up = consts["beta_up"]
    beta_dn = consts["beta_dn"]
    vz_up = consts["vz_up"]
    vz_dn = consts["vz_dn"]
    psi0 = consts["psi0"]
    P_cruise = consts["P_cruise"]
    candidates: List[Tuple[float, List[HP.RealizedSegment], float]] = []

    # Candidate A: vertical climb -> level at Z -> vertical descent.
    e_vs = beta_up * max(0.0, Z - z0)
    e_ve = beta_dn * max(0.0, Z - z1)
    e_el = e_vs + psi0 * L + e_ve
    seg_el: List[HP.RealizedSegment] = []
    if Z > z0 + 1e-12:
        seg_el.append(HP.RealizedSegment(
            "vertical_start", 0.0, 0.0, float(z0), float(Z), 0.0,
            Z - z0, e_vs))
    if L > 1e-12:
        seg_el.append(HP.RealizedSegment(
            "horizontal", 0.0, float(L), float(Z), float(Z), 0.0, float(L),
            psi0 * L))
    else:
        seg_el.append(HP.RealizedSegment(
            "horizontal", 0.0, 0.0, float(Z), float(Z), 0.0, 0.0, 0.0))
    if Z > z1 + 1e-12:
        seg_el.append(HP.RealizedSegment(
            "vertical_end", float(L), float(L), float(Z), float(z1), 0.0,
            Z - z1, e_ve))
    candidates.append((e_el, seg_el, 0.0))  # clearance margin computed below

    # Candidate B: angle-limited oblique climb/cruise/descent.
    if L > 1e-12:
        tan_c = math.tan(math.radians(25.0))
        tan_d = math.tan(math.radians(20.0))
        up_tot = max(0.0, Z - z0)
        dn_tot = max(0.0, Z - z1)
        vh_c = min(15.0, abs(vz_up) / tan_c) if up_tot > 1e-12 else 0.0
        vh_d = min(15.0, abs(vz_dn) / tan_d) if dn_tot > 1e-12 else 0.0
        # Keep actual vertical speeds consistent with capped horizontal speed.
        vz_c = min(abs(vz_up), vh_c * tan_c) if up_tot > 1e-12 else 0.0
        vz_d = min(abs(vz_dn), vh_d * tan_d) if dn_tot > 1e-12 else 0.0
        h_c = up_tot / tan_c if up_tot > 1e-12 else 0.0
        h_d = dn_tot / tan_d if dn_tot > 1e-12 else 0.0
        entry = min((float(a) for a, _b, _ha, _hb in segs
                     if max(_ha, _hb) > z0 + 1e-9), default=float(L))
        exit_s = max((float(b) for _a, b, _ha, _hb in segs
                      if max(_ha, _hb) > z1 + 1e-9), default=0.0)
        if h_c + h_d <= L + 1e-9 and h_c <= entry + 1e-6 and h_d <= L - exit_s + 1e-6:
            e_c = 0.0
            if up_tot > 1e-12:
                e_c += float(M.compute_bemt_power(vh_c, vz_c, W)) * (up_tot / vz_c)
            if dn_tot > 1e-12:
                e_c += float(M.compute_bemt_power(vh_d, -vz_d, W)) * (dn_tot / vz_d)
            cruise = max(0.0, L - h_c - h_d)
            if cruise > 1e-12:
                e_c += P_cruise * (cruise / 15.0)
            segs_b: List[HP.RealizedSegment] = []
            s_cur, z_cur = 0.0, float(z0)
            if h_c > 1e-12:
                e_climb = float(M.compute_bemt_power(vh_c, vz_c, W)) * (up_tot / vz_c)
                segs_b.append(HP.RealizedSegment(
                    "horizontal", 0.0, h_c, z0, Z,
                    up_tot / h_c if h_c > 1e-12 else 0.0, h_c, e_climb))
                s_cur, z_cur = h_c, Z
            if cruise > 1e-12:
                segs_b.append(HP.RealizedSegment(
                    "horizontal", s_cur, s_cur + cruise, Z, Z, 0.0, cruise,
                    P_cruise * (cruise / 15.0)))
                s_cur += cruise
            if h_d > 1e-12:
                segs_b.append(HP.RealizedSegment(
                    "horizontal", s_cur, L, Z, z1,
                    -dn_tot / h_d if h_d > 1e-12 else 0.0, h_d,
                    float(M.compute_bemt_power(vh_d, -vz_d, W)) * (dn_tot / vz_d)))
            candidates.append((e_c, segs_b, 0.0))

    # Validate candidates pointwise against the clearance profile.  Both the
    # analytic profile and the clearance profile are piecewise linear, so the
    # difference is checked on the union of all breakpoints plus dense samples.
    def _margin_of(segs_c: List[HP.RealizedSegment]) -> float:
        hs = [s for s in segs_c if s.kind == "horizontal"]
        if clearance is None or not hs:
            return 0.0
        s_pts = [0.0, float(L)]
        for s in hs:
            s_pts.extend((float(s.s0), float(s.s1)))
            s_pts.extend(np.linspace(s.s0, s.s1, 6).tolist())
        s_pts.extend(float(v) for v in clearance.breakpoints)
        s_arr = np.asarray(sorted(set(s_pts)), dtype=float)
        s_nodes = [hs[0].s0] + [s.s1 for s in hs]
        z_nodes = [hs[0].z0] + [s.z1 for s in hs]
        z_arr = np.interp(s_arr, s_nodes, z_nodes)
        h_arr = np.asarray(clearance.value_at(s_arr), dtype=float)
        return float(np.min(z_arr - h_arr))

    best = None
    for e_c, segs_c, _ in candidates:
        m = _margin_of(segs_c)
        if m >= -1e-5 and (best is None or e_c < best[0]):
            best = (e_c, segs_c, m)
    if best is None:
        # Elevator is supposed to be feasible; fall back to it with its margin.
        m = _margin_of(seg_el)
        best = (e_el, seg_el, m)
    e_best, seg_best, margin_best = best
    # Compute separate energy components for the summary.
    e_h = sum(s.energy for s in seg_best if s.kind == "horizontal")
    e_vs2 = sum(s.energy for s in seg_best if s.kind == "vertical_start")
    e_ve2 = sum(s.energy for s in seg_best if s.kind == "vertical_end")
    return HP.RealizedHeightProfile(
        L=float(L), z0=float(z0), z1=float(z1), W=float(W),
        segments=seg_best, energy=float(e_best),
        energy_horizontal=float(e_h),
        energy_vertical_start=float(e_vs2),
        energy_vertical_end=float(e_ve2),
        margin=float(margin_best), feasible=bool(margin_best >= -1e-5),
        lp_energy=float("nan"),
        metadata={"mode": "fast_analytic", "Z_peak": float(Z),
                  "n_realized_segments": len(seg_best)})


def validate_polyline_3d_solid(polyline: Sequence[Sequence[float]],
                               oracle: Any, tol: float = 1e-5,
                               horizontal_certified: bool = False
                               ) -> Tuple[bool, float]:
    """Check that a 3D polyline never enters a solid LOD1 building prism.

    Returns ``(valid, worst_clearance_m)`` where ``worst_clearance_m`` is the
    minimum signed margin (negative when a segment penetrates a prism).  This
    complements the horizontal clearance-profile check by covering vertical
    endpoint maneuvers and any oblique/diagonal segment.

    If ``horizontal_certified`` is true, horizontal segments are skipped:
    the exact clearance profile ``z(s) >= h_pi(s)`` already certifies them,
    because every raw footprint is contained in its ``d_safe``-inflated
    footprint and ``h_pi`` enforces that building's roof clearance.  Vertical
    terminal segments are always checked against the raw prisms.
    """
    pts = [tuple(float(v) for v in p) for p in polyline]
    if len(pts) < 2 or not getattr(oracle, "b", None):
        return True, float("inf")
    from shapely.geometry import LineString, Point
    from . import physics as _M

    oracle._ensure_raw_geom()
    raw_polys = oracle._raw_polys
    tree = oracle._raw_tree
    worst = float("inf")
    for a, b in zip(pts[:-1], pts[1:]):
        x0, y0, z0 = a
        x1, y1, z1 = b
        dz = z1 - z0
        horiz = math.hypot(x1 - x0, y1 - y0)
        if horiz < 1e-9:
            pt = Point(x0, y0)
            cand = tree.query(pt) if tree is not None else range(len(oracle.b))
            for idx in cand:
                idx = int(idx)
                poly = raw_polys[idx]
                if poly.contains(pt) or poly.boundary.distance(pt) <= 1e-9:
                    h = float(oracle.b[idx]["h"])
                    # vertical segment occupies [min z, max z]; clearance to roof
                    margin = min(z0, z1) - h
                    worst = min(worst, margin)
                    if margin < -tol and max(z0, z1) > 0.0:
                        # inside footprint below roof: check actual overlap
                        if min(z0, z1) < h - tol:
                            return False, margin
            continue
        if horizontal_certified and abs(dz) <= 1e-9:
            continue
        seg = LineString([(x0, y0), (x1, y1)])
        cand = tree.query(seg) if tree is not None else range(len(oracle.b))
        for idx in cand:
            idx = int(idx)
            poly = raw_polys[idx]
            wins = _M._seg_poly_t_windows((x0, y0), (x1, y1), poly)
            if not wins:
                continue
            h = float(oracle.b[idx]["h"])
            for t0, t1 in wins:
                if (t1 - t0) * horiz <= 1e-9 and poly.boundary.distance(
                        seg.interpolate(0.5 * (t0 + t1), normalized=True)) <= 1e-9:
                    pass
                z_a = z0 + t0 * dz
                z_b = z0 + t1 * dz
                margin = min(z_a, z_b) - h
                worst = min(worst, margin)
                if margin < -tol:
                    return False, margin
    return True, worst


class VisibilityHeightPlanner:
    """Energy-aware visibility/height-layer trajectory planner.

    Parameters
    ----------
    oracle : TangentOracle3D
        Static geometry oracle (inflated footprints, STRtree, safety margins).
    n_segments : int
        LP grid target passed to ``continuous_height_energy``.
    max_layers : int
        Number of layered active-obstacle candidate paths beyond direct and
        full bypass.  ``0`` disables layered candidates.
    entry_window_pad : float
        Bounding-box expansion (m) used to collect local obstacles.
    profile_mode : {"fast", "lp"}
        ``"fast"`` uses the analytic feasible three-phase/elevator profile;
        ``"lp"`` solves the continuous-height convexified LP and realizes the
        T-2 two-slope feasible profile.
    candidate_mode : {"legacy", "height_layers"}
        ``"legacy"`` keeps the original tangent/grid candidate set.
        ``"height_layers"`` uses the rasterized critical-height layer search
        in :mod:`aero_gcs.layered_paths` (endpoint-covering footprints are
        lifted, every critical roof-clearance height is searched, and the
        best candidates are refined by the continuous-height LP).
    """

    def __init__(self, oracle: Any, n_segments: int = 80,
                 max_layers: int = 2, entry_window_pad: float = 80.0,
                 use_layered: bool = True, profile_mode: str = "lp",
                 max_visibility_buildings: int = 15,
                 candidate_mode: str = "legacy",
                 layer_pad: float = 80.0, layer_res_max: float = 10.0,
                 layer_max_layers: Optional[int] = None,
                 lp_top_k: int = 0, validate_solid: bool = True,
                 tangent_candidates: bool = False,
                 tangent_max_caps: Optional[int] = None):
        self.oracle = oracle
        self.n_segments = int(n_segments)
        self.max_layers = int(max_layers)
        self.entry_window_pad = float(entry_window_pad)
        self.use_layered = bool(use_layered)
        self.max_visibility_buildings = int(max_visibility_buildings)
        if profile_mode not in ("fast", "lp"):
            raise ValueError(f"unknown profile_mode={profile_mode!r}")
        if candidate_mode not in ("legacy", "height_layers"):
            raise ValueError(f"unknown candidate_mode={candidate_mode!r}")
        self.profile_mode = str(profile_mode)
        self.candidate_mode = str(candidate_mode)
        self.layer_pad = float(layer_pad)
        self.layer_res_max = float(layer_res_max)
        self.layer_max_layers = layer_max_layers
        self.lp_top_k = max(0, int(lp_top_k))  # 0/None: evaluate every candidate
        self.validate_solid = bool(validate_solid)
        self.tangent_candidates = bool(tangent_candidates)
        self.tangent_max_caps = tangent_max_caps
        self._path_cache: Dict[Tuple, List[Tuple[str, Tuple[Tuple[float, float], ...]]]] = {}
        self._layer_path_cache: Dict[Tuple, List[Dict[str, Any]]] = {}
        self._clear_cache: Dict[Tuple, HP.ClearanceProfile] = {}
        self._env_cache: Dict[float, HP.PsiEnvelope] = {}
        self._poly_edge_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._stats = {"queries": 0, "candidate_paths": 0,
                       "lp_solves": 0, "lp_failures": 0, "fallbacks": 0}

    def _poly_edges(self, idx: int):
        hit = self._poly_edge_cache.get(int(idx))
        if hit is not None:
            return hit
        poly = self.oracle._infl_poly(int(idx))
        cs = np.asarray(poly.exterior.coords, dtype=float)
        if cs.shape[0] >= 2 and np.allclose(cs[0], cs[-1]):
            cs = cs[:-1]
        x1, y1 = cs[:, 0], cs[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        bounds = (float(cs[:, 0].min()), float(cs[:, 0].max()),
                  float(cs[:, 1].min()), float(cs[:, 1].max()))
        out = (np.column_stack([x1, y1, x2, y2]), np.asarray(bounds))
        self._poly_edge_cache[int(idx)] = out
        return out

    def _segment_enters_poly(self, ax: float, ay: float, bx: float, by: float,
                             idx: int) -> bool:
        """True iff segment (a,b) enters the strict interior of inflated poly."""
        E, bb = self._poly_edges(idx)
        if (max(ax, bx) < bb[0] or min(ax, bx) > bb[1]
                or max(ay, by) < bb[2] or min(ay, by) > bb[3]):
            return False
        x1, y1, x2, y2 = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
        dx, dy = x2 - x1, y2 - y1
        vx, vy = bx - ax, by - ay
        e1ux, e1uy = x1 - ax, y1 - ay
        e2ux, e2uy = x2 - ax, y2 - ay
        d1 = vx * e1uy - vy * e1ux
        d2 = vx * e2uy - vy * e2ux
        d3 = -dx * e1uy + dy * e1ux
        d4 = dx * (by - y1) - dy * (bx - x1)
        if np.any((d1 * d2 < -1e-12) & (d3 * d4 < -1e-12)):
            return True
        # Sample interior points and use ray casting for non-proper touches.
        dx_e, dy_e = dx, dy
        l2 = dx_e * dx_e + dy_e * dy_e
        for frac in (0.2, 0.4, 0.5, 0.6, 0.8):
            px = ax + frac * vx
            py = ay + frac * vy
            # Points on the inflated boundary are laterally safe (tangent).
            qx, qy = px - x1, py - y1
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = np.clip((qx * dx_e + qy * dy_e) / l2, 0.0, 1.0)
            cx, cy = qx - tt * dx_e, qy - tt * dy_e
            if np.min(cx * cx + cy * cy) <= 1e-12:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            cond = (((y1 > py) != (y2 > py)) & (px < xint))
            if int(np.count_nonzero(cond)) % 2 == 1:
                return True
        return False

    # ------------------------------------------------------------------
    def _envelope(self, W: float) -> HP.PsiEnvelope:
        key = round(float(W), 6)
        env = self._env_cache.get(key)
        if env is None:
            env = HP.get_psi_envelope(float(W))
            self._env_cache[key] = env
        return env

    def _lp_profile(self, L: float, z0: float, z1: float,
                    clearance: HP.ClearanceProfile, W: float,
                    n_segments: int, env: Optional[HP.PsiEnvelope]):
        """Exact continuous-height profile via PAVA with full-LP fallback."""
        try:
            from .fast_height import fast_height_profile
            prof = fast_height_profile(
                L, z0, z1, clearance, W, envelope=env,
                n_segments=n_segments)
            if prof.is_feasible(tol=1e-5):
                return prof
        except Exception:
            pass
        return HP.continuous_height_energy(
            L, z0, z1, clearance, W,
            n_segments=n_segments, envelope=env)

    # ------------------------------------------------------------------
    def _local_buildings(self, x1: float, y1: float, x2: float, y2: float
                         ) -> List[int]:
        min_x = min(x1, x2) - self.entry_window_pad
        max_x = max(x1, x2) + self.entry_window_pad
        min_y = min(y1, y2) - self.entry_window_pad
        max_y = max(y1, y2) + self.entry_window_pad
        out: List[int] = []
        for idx, bd in enumerate(self.oracle.b):
            poly = bd["poly"]
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            if (max(xs) >= min_x and min(xs) <= max_x
                    and max(ys) >= min_y and min(ys) <= max_y):
                out.append(idx)
        return out

    def _point_in_any(self, pt: Tuple[float, float], active: Sequence[int]) -> bool:
        from shapely.geometry import Point
        p = Point(pt[0], pt[1])
        for idx in active:
            poly = self.oracle._infl_poly(int(idx))
            if poly.covers(p):
                return True
        return False

    def _visibility_path(self, p1: Tuple[float, float], p2: Tuple[float, float],
                         active: Sequence[int]) -> Optional[Tuple[Tuple[float, float], ...]]:
        """Euclidean shortest path avoiding the inflated polygons in ``active``.

        This is a compact tangent/visibility A* (Euclidean heuristic), used to
        build layered active-obstacle candidates.  Returns ``None`` if an
        endpoint lies inside an active footprint or no path is found.
        """
        from shapely.geometry import LineString

        if not active:
            return (p1, p2)
        if self._point_in_any(p1, active) or self._point_in_any(p2, active):
            return None

        nodes: List[Tuple[float, float]] = [p1, p2]
        node_poly: List[int] = [-1, -1]
        for idx in active:
            poly = self.oracle._infl_poly(int(idx))
            coords = list(poly.exterior.coords)[:-1]
            for c in coords:
                nodes.append((float(c[0]), float(c[1])))
                node_poly.append(int(idx))
        # Deduplicate near-identical vertices deterministically.
        uniq: List[Tuple[float, float]] = []
        uniq_poly: List[int] = []
        seen = set()
        for q, pi in zip(nodes, node_poly):
            key = (round(q[0], 6), round(q[1], 6))
            if key in seen:
                continue
            seen.add(key)
            uniq.append(q)
            uniq_poly.append(pi)
        nodes, node_poly = uniq, uniq_poly
        V = len(nodes)
        if V <= 2:
            return (p1, p2)

        # Cache visibility masks lazily within this query.
        vis_cache: Dict[int, np.ndarray] = {}

        def visible_mask(ui: int) -> np.ndarray:
            hit = vis_cache.get(ui)
            if hit is not None:
                return hit
            ux, uy = nodes[ui]
            mask = np.ones(V, dtype=bool)
            mask[ui] = False
            for vi in range(V):
                if not mask[vi]:
                    continue
                vx, vy = nodes[vi]
                if abs(vx - ux) < 1e-12 and abs(vy - uy) < 1e-12:
                    mask[vi] = False
                    continue
                for idx in active:
                    if self._segment_enters_poly(ux, uy, vx, vy, int(idx)):
                        mask[vi] = False
                        break
            vis_cache[ui] = mask
            return mask

        g_best = np.full(V, math.inf)
        g_best[0] = 0.0
        prev = np.full(V, -1, dtype=np.int64)
        closed = np.zeros(V, dtype=bool)
        h0 = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        pq: List[Tuple[float, float, int]] = [(h0, 0.0, 0)]
        found = False
        while pq:
            _, gu, u = heapq.heappop(pq)
            if closed[u]:
                continue
            closed[u] = True
            if u == 1:
                found = True
                break
            vm = visible_mask(u)
            nbs = np.nonzero(vm)[0]
            if nbs.size == 0:
                continue
            ux, uy = nodes[u]
            costs = np.hypot(np.asarray([nodes[v][0] for v in nbs]) - ux,
                             np.asarray([nodes[v][1] for v in nbs]) - uy)
            ng = gu + costs
            better = ng < g_best[nbs] - 1e-12
            upd = nbs[better]
            if upd.size:
                g_best[upd] = ng[better]
                prev[upd] = u
                hs = np.hypot(np.asarray([nodes[v][0] for v in upd]) - p2[0],
                              np.asarray([nodes[v][1] for v in upd]) - p2[1])
                for v, gv, hv in zip(upd, ng[better], hs):
                    heapq.heappush(pq, (float(gv + hv), float(gv), int(v)))
        if not found:
            return None
        path: List[Tuple[float, float]] = []
        cur = 1
        while cur != -1:
            path.append(nodes[cur])
            cur = int(prev[cur])
        path.reverse()
        return tuple(path)

    # ------------------------------------------------------------------
    def _grid_visibility_path(self, p1: Tuple[float, float],
                              p2: Tuple[float, float],
                              active: Sequence[int]
                              ) -> Optional[Tuple[Tuple[float, float], ...]]:
        """Fast grid A* around inflated footprints (coarse candidate generator).

        Used for dense corridors where the exact all-vertices visibility graph
        is too expensive per query.  The returned polyline is only a candidate:
        the planner subsequently extracts its exact clearance profile, solves
        the height profile and validates feasibility pointwise.
        """
        from shapely.ops import unary_union
        from shapely import contains_xy

        if not active:
            return (p1, p2)
        if self._point_in_any(p1, active) or self._point_in_any(p2, active):
            return None
        polys = [self.oracle._infl_poly(int(i)) for i in active]
        union = unary_union(polys)
        pad = 20.0
        ub = union.bounds
        minx = min(p1[0], p2[0], ub[0]) - pad
        maxx = max(p1[0], p2[0], ub[2]) + pad
        miny = min(p1[1], p2[1], ub[1]) - pad
        maxy = max(p1[1], p2[1], ub[3]) + pad
        span = max(maxx - minx, maxy - miny)
        res = max(5.0, min(12.0, span / 120.0))
        nx = int(math.ceil((maxx - minx) / res)) + 1
        ny = int(math.ceil((maxy - miny) / res)) + 1
        xs = minx + np.arange(nx) * res
        ys = miny + np.arange(ny) * res
        xx, yy = np.meshgrid(xs, ys)
        # Conservatively block cells whose centre lies within 0.75*res of the
        # inflated union.  With this buffer every straight segment between
        # adjacent free cell centres is guaranteed to stay outside the union.
        blocked = contains_xy(union.buffer(0.75 * res), xx, yy)
        active_list = [int(i) for i in active]

        def cell_of(q):
            ix = int(round((q[0] - minx) / res))
            iy = int(round((q[1] - miny) / res))
            return max(0, min(nx - 1, ix)), max(0, min(ny - 1, iy))

        def _visible(a, b):
            return not any(self._segment_enters_poly(a[0], a[1], b[0], b[1], k)
                           for k in active_list)

        def attach(q):
            """Find a free cell centre visible from endpoint q near its cell."""
            cx0, cy0 = cell_of(q)
            if not blocked[cy0, cx0] and _visible(q, (xs[cx0], ys[cy0])):
                return cx0, cy0
            best = None
            for rad in range(1, max(nx, ny) + 1):
                for dy in range(-rad, rad + 1):
                    for dx in range(-rad, rad + 1):
                        if max(abs(dx), abs(dy)) != rad:
                            continue
                        cx, cy = cx0 + dx, cy0 + dy
                        if not (0 <= cx < nx and 0 <= cy < ny):
                            continue
                        if blocked[cy, cx]:
                            continue
                        if not _visible(q, (xs[cx], ys[cy])):
                            continue
                        d = math.hypot(xs[cx] - q[0], ys[cy] - q[1])
                        if best is None or d < best[0]:
                            best = (d, cx, cy)
                if best is not None:
                    return best[1], best[2]
            return None

        s_att = attach(p1)
        g_att = attach(p2)
        if s_att is None or g_att is None:
            return None
        sx, sy = s_att
        gx, gy = g_att
        open_heap: List[Tuple[float, int, int]] = []
        g_best = np.full((ny, nx), math.inf)
        g_best[sy, sx] = 0.0
        prev = np.full((ny, nx, 2), -1, dtype=np.int32)
        closed = np.zeros((ny, nx), dtype=bool)
        h0 = math.hypot(p1[0] - p2[0], p1[1] - p2[1]) / res
        heapq.heappush(open_heap, (h0, 0.0, sx + sy * nx))
        found = False
        dirs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                (1, 1, 1.41421356237), (1, -1, 1.41421356237),
                (-1, 1, 1.41421356237), (-1, -1, 1.41421356237)]
        while open_heap:
            _, gu, code = heapq.heappop(open_heap)
            cx, cy = code % nx, code // nx
            if closed[cy, cx]:
                continue
            closed[cy, cx] = True
            if cx == gx and cy == gy:
                found = True
                break
            for dx, dy, cost in dirs:
                nx_, ny_ = cx + dx, cy + dy
                if not (0 <= nx_ < nx and 0 <= ny_ < ny):
                    continue
                if blocked[ny_, nx_] or closed[ny_, nx_]:
                    continue
                if dx != 0 and dy != 0:
                    if blocked[cy, nx_] or blocked[ny_, cx]:
                        continue
                ng = gu + cost
                if ng < g_best[ny_, nx_] - 1e-12:
                    g_best[ny_, nx_] = ng
                    prev[ny_, nx_, 0] = cx
                    prev[ny_, nx_, 1] = cy
                    h = math.hypot(nx_ - gx, ny_ - gy)
                    heapq.heappush(open_heap, (ng + h, ng, nx_ + ny_ * nx))
        if not found:
            return None
        cells: List[Tuple[float, float]] = []
        cx, cy = gx, gy
        for _ in range(nx * ny + 5):
            cells.append((xs[cx], ys[cy]))
            if cx == sx and cy == sy:
                break
            px, py = int(prev[cy, cx, 0]), int(prev[cy, cx, 1])
            if px < 0:
                return None
            cx, cy = px, py
        cells.reverse()
        pts: List[Tuple[float, float]] = [p1]
        for q in cells:
            if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > 1e-6:
                pts.append(q)
        if math.hypot(p2[0] - pts[-1][0], p2[1] - pts[-1][1]) > 1e-6:
            pts.append(p2)
        # Remove near-collinear intermediate points.
        out: List[Tuple[float, float]] = [pts[0]]
        for q in pts[1:-1]:
            if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) < 1e-6:
                continue
            if len(out) >= 2:
                a, b = out[-2], out[-1]
                ab = (b[0] - a[0], b[1] - a[1])
                bq = (q[0] - b[0], q[1] - b[1])
                cross = abs(ab[0] * bq[1] - ab[1] * bq[0])
                if cross <= 1e-6 * max(1.0, math.hypot(*ab) * math.hypot(*bq)):
                    out[-1] = q
                    continue
            out.append(q)
        if math.hypot(pts[-1][0] - out[-1][0], pts[-1][1] - out[-1][1]) > 1e-6:
            out.append(pts[-1])
        # String-pulling / line-of-sight shortcutting (each shortcut is
        # explicitly checked against the inflated footprints).
        pulled: List[Tuple[float, float]] = [out[0]]
        i0 = 0
        while i0 < len(out) - 1:
            j0 = len(out) - 1
            while j0 > i0 + 1:
                a = out[i0]
                b = out[j0]
                if _visible(a, b):
                    break
                j0 -= 1
            pulled.append(out[j0])
            i0 = j0
        # Final safety check: every output edge must be laterally clear.
        for a, b in zip(pulled[:-1], pulled[1:]):
            if not _visible(a, b):
                return None
        return tuple(pulled)

    def _candidate_paths(self, p1: Sequence[float], p2: Sequence[float],
                         cache_key: Optional[Tuple] = None
                         ) -> List[Tuple[str, Tuple[Tuple[float, float], ...]]]:
        p1_xy = (float(p1[0]), float(p1[1]))
        p2_xy = (float(p2[0]), float(p2[1]))
        key = cache_key if cache_key is not None else (
            round(p1_xy[0], 2), round(p1_xy[1], 2),
            round(p2_xy[0], 2), round(p2_xy[1], 2))
        hit = self._path_cache.get(key)
        if hit is not None:
            return hit
        paths: List[Tuple[str, Tuple[Tuple[float, float], ...]]] = [
            ("direct", (p1_xy, p2_xy))
        ]
        if math.hypot(p2_xy[0] - p1_xy[0], p2_xy[1] - p1_xy[1]) > 1e-9:
            blocked, _bl = self.oracle.check_los_obstruction(p1, p2)
            if not blocked:
                # The straight segment is globally laterally clear (or
                # roof-clear along its linear altitude): no detour candidate
                # can shorten it.
                self._path_cache[key] = paths
                return paths
            local = self._local_buildings(p1_xy[0], p1_xy[1],
                                          p2_xy[0], p2_xy[1])
            # Very dense/long corridors make an exact all-vertices visibility
            # graph expensive; direct overtop remains a feasible online
            # candidate and geometry paths are skipped above this threshold.
            dense_skip = len(local) > self.max_visibility_buildings
            if not dense_skip:
                # Full bypass geodesic (existing tangent-visibility A*).
                L_bp, bp_path = self.oracle.compute_bypass_tangent(
                    p1, p2, return_path=True)
                if math.isfinite(L_bp) and bp_path and len(bp_path) >= 2:
                    bp = tuple((float(q[0]), float(q[1])) for q in bp_path)
                    if _polyline_length(bp) > math.hypot(
                            p2_xy[0] - p1_xy[0], p2_xy[1] - p1_xy[1]) + 1e-6:
                        paths.append(("bypass", bp))
            else:
                gp = self._grid_visibility_path(p1_xy, p2_xy, local)
                if gp is not None and len(gp) >= 2:
                    if _polyline_length(gp) > math.hypot(
                            p2_xy[0] - p1_xy[0], p2_xy[1] - p1_xy[1]) + 1e-6:
                        paths.append(("bypass_grid", gp))
            if self.use_layered and self.max_layers > 0 and not dense_skip:
                if local:
                    # Critical clearance thresholds; layered candidates avoid
                    # only buildings taller than a threshold, allowing lower
                    # obstacles to be overflown by the height LP.
                    th = sorted({round(float(self.oracle.b[idx]["h"])
                                       + float(self.oracle.h_safe), 6)
                                 for idx in local})
                    # Choose up to max_layers interior quantile thresholds
                    # (lowest level means "avoid all" = bypass; highest means
                    # "avoid none" = direct).
                    cand_th: List[float] = []
                    if len(th) >= 2:
                        if len(th) == 2:
                            cand_th.append(0.5 * (th[0] + th[1]))
                        else:
                            for frac in np.linspace(0.35, 0.75, self.max_layers):
                                j = int(round(frac * (len(th) - 1)))
                                if 0 < j < len(th) - 1 and th[j] not in cand_th:
                                    cand_th.append(th[j])
                    for ti, z_cut in enumerate(cand_th[:self.max_layers]):
                        active = [idx for idx in local
                                  if float(self.oracle.b[idx]["h"])
                                  + float(self.oracle.h_safe) > z_cut + 1e-9]
                        if not active:
                            continue
                        lay = self._visibility_path(p1_xy, p2_xy, active)
                        if lay is None or len(lay) < 2:
                            continue
                        # Skip near-duplicates of existing candidates.
                        dl = _polyline_length(lay)
                        dup = False
                        for _, ex in paths:
                            if abs(_polyline_length(ex) - dl) <= 1.0 and len(ex) == len(lay):
                                if all(abs(a[0] - b[0]) <= 1.0
                                       and abs(a[1] - b[1]) <= 1.0
                                       for a, b in zip(ex, lay)):
                                    dup = True
                                    break
                        if not dup:
                            paths.append((f"layered_{ti}", lay))
        self._path_cache[key] = paths
        return paths

    # ------------------------------------------------------------------
    def _layered_candidates(self, p1: Sequence[float], p2: Sequence[float],
                            cache_key: Optional[Tuple] = None
                            ) -> List[Dict[str, Any]]:
        """Cached height-layer candidate metadata for the height-layer planner mode."""
        key = cache_key if cache_key is not None else (
            round(float(p1[0]), 3), round(float(p1[1]), 3),
            round(float(p2[0]), 3), round(float(p2[1]), 3))
        hit = self._layer_path_cache.get(key)
        if hit is not None:
            return hit
        from .layered_paths import layered_path_candidates
        raw = layered_path_candidates(
            self.oracle, (float(p1[0]), float(p1[1])),
            (float(p2[0]), float(p2[1])),
            pad=self.layer_pad, res_max=self.layer_res_max,
            max_layers=self.layer_max_layers,
            tangent=self.tangent_candidates,
            tangent_max_caps=self.tangent_max_caps)
        out: List[Dict[str, Any]] = []
        used_names: Dict[str, int] = {}
        for cand in raw:
            cap = cand.get("cap")
            if cand.get("host_detour"):
                base_name = "host_detour"
                branch = "bypass"
            elif cap is None:
                base_name = "direct"
                branch = "direct"
            elif float(cap) <= 0.0:
                base_name = "layer_bypass"
                branch = "bypass"
            else:
                base_name = f"layer_cap_{float(cap):g}"
                branch = "bypass"
            cnt = used_names.get(base_name, 0)
            used_names[base_name] = cnt + 1
            name = base_name if cnt == 0 else f"{base_name}_t{cnt}"
            out.append({"name": name,
                        "path": tuple((float(x), float(y))
                                      for x, y in cand["path"]),
                        "cap": cap, "branch_hint": branch,
                        "active": tuple(cand.get("active", ()))})
        self._layer_path_cache[key] = out
        return out

    # ------------------------------------------------------------------
    def plan(self, p1: Sequence[float], p2: Sequence[float],
             payload_kg: float, *,
             cache_key: Optional[Tuple] = None,
             n_segments: Optional[int] = None,
             use_layered: Optional[bool] = None
             ) -> TrajectoryResult:
        """Plan one arc trajectory and return explicit feasible result."""
        self._stats["queries"] += 1
        W = float(ENV_CONSTANTS["W_min"]) + max(0.0, float(payload_kg)) * float(ENV_CONSTANTS["g"])
        W = min(W, float(ENV_CONSTANTS["W_max"]))
        d_xy = math.hypot(float(p2[0]) - float(p1[0]),
                          float(p2[1]) - float(p1[1]))
        dz = float(p2[2]) - float(p1[2])
        try:
            lb = float(M._planes_arc_lb(d_xy, dz, W))
        except Exception:
            lb = 0.0

        if d_xy < 1e-9 and abs(dz) < 1e-9:
            res = TrajectoryResult(
                branch="direct", cost_ub=0.0, cost_lb=0.0,
                path_xy=((float(p1[0]), float(p1[1])),),
                profile=None, polyline_3d=(), clearance_margin=0.0,
                feasible=True, stats={"zero_length": True})
            return res

        nseg = self.n_segments if n_segments is None else int(n_segments)
        env = self._envelope(W) if self.profile_mode == "lp" else None
        failures: List[str] = []
        pending: List[Dict[str, Any]] = []

        def _finish(name: str, path: Sequence[Sequence[float]],
                    cap: Optional[float], clearance: HP.ClearanceProfile,
                    realized: HP.RealizedHeightProfile) -> None:
            if not realized.feasible:
                failures.append(f"{name}:clearance_margin={realized.margin:.3g}")
                return
            ub = float(realized.energy)
            margin = float(realized.margin)
            if ub < lb - 1e-3 * max(1.0, ub):
                # Numerical safety canary: a feasible trajectory cannot be
                # below the certified affine lower bound.
                failures.append(f"{name}:lb_canary lb={lb:.3f} ub={ub:.3f}")
                return
            raw_branch = name
            if name == "direct":
                has_windows = any(max(ha, hb) > 1e-9
                                  for _a, _b, ha, hb in clearance.segments)
                branch_label = "overtop" if has_windows else "direct"
            elif name == "bypass" or name == "bypass_grid" \
                    or name.startswith("layered_") or name.startswith("layer_"):
                # All horizontal detour classes belong to the bypass
                # geometry channel; preserve the raw candidate name.
                branch_label = "bypass"
            else:
                branch_label = name
            pending.append({"name": name, "path": path, "cap": cap,
                            "realized": realized, "ub": ub,
                            "margin": margin, "raw_branch": raw_branch,
                            "branch_label": branch_label})

        def _clearance(path: Sequence[Sequence[float]], name: str
                       ) -> Tuple[float, HP.ClearanceProfile]:
            Lloc = _polyline_length(path)
            # Exact path coordinates in the key avoid any cache collision
            # between candidates with the same name/length.
            ckey = (tuple((float(x), float(y)) for x, y in path), name)
            clearance = self._clear_cache.get(ckey)
            if clearance is None:
                clearance = HP.clearance_from_oracle_path(self.oracle, path)
                self._clear_cache[ckey] = clearance
            return Lloc, clearance

        if self.candidate_mode == "height_layers":
            cands = self._layered_candidates(p1, p2, cache_key=cache_key)
            if use_layered is False:
                cands = [c for c in cands if c["name"] == "direct"]
            records: List[Dict[str, Any]] = []
            for cmeta in cands:
                self._stats["candidate_paths"] += 1
                name = cmeta["name"]
                path = cmeta["path"]
                cap = cmeta.get("cap")
                try:
                    Lloc, clearance = _clearance(path, name)
                    rfast = _fast_realized_profile(
                        path, clearance, float(p1[2]), float(p2[2]), W)
                    records.append({"name": name, "path": path, "cap": cap,
                                    "L": Lloc, "clearance": clearance,
                                    "fast": rfast,
                                    "fast_ok": bool(rfast.feasible)})
                    _finish(name, path, cap, clearance, rfast)
                except Exception as exc:
                    self._stats["lp_failures"] += 1
                    failures.append(f"{name}:{type(exc).__name__}:{exc}")
            if self.profile_mode == "lp":
                ranked = sorted(
                    records,
                    key=lambda r: (0 if r["fast_ok"] else 1,
                                   float(r["fast"].energy) if r["fast_ok"]
                                   else math.inf))
                sel_records = (ranked if self.lp_top_k <= 0
                               else ranked[:self.lp_top_k])
                for rec in sel_records:
                    name = rec["name"]
                    try:
                        self._stats["lp_solves"] += 1
                        prof = self._lp_profile(
                            rec["L"], float(p1[2]), float(p2[2]),
                            rec["clearance"], W, nseg, env)
                        realized = HP.realize_height_profile(
                            prof, clearance=rec["clearance"],
                            clearance_tol=1e-5)
                        _finish(name, rec["path"], rec["cap"],
                                rec["clearance"], realized)
                    except Exception as exc:
                        self._stats["lp_failures"] += 1
                        failures.append(f"{name}:lp:{type(exc).__name__}:{exc}")
        else:
            # Temporarily respect per-call layered flag via candidate filtering.
            paths = self._candidate_paths(p1, p2, cache_key=cache_key)
            if use_layered is False:
                paths = [(nm, pa) for nm, pa in paths
                         if not nm.startswith("layered_")]
            for name, path in paths:
                self._stats["candidate_paths"] += 1
                try:
                    Lloc, clearance = _clearance(path, name)
                    if self.profile_mode == "lp":
                        self._stats["lp_solves"] += 1
                        prof = self._lp_profile(
                            Lloc, float(p1[2]), float(p2[2]), clearance, W,
                            nseg, env)
                        realized = HP.realize_height_profile(
                            prof, clearance=clearance, clearance_tol=1e-5)
                    else:
                        realized = _fast_realized_profile(
                            path, clearance, float(p1[2]), float(p2[2]), W)
                    _finish(name, path, None, clearance, realized)
                except Exception as exc:
                    self._stats["lp_failures"] += 1
                    failures.append(f"{name}:{type(exc).__name__}:{exc}")
                    continue
        best: Optional[TrajectoryResult] = None
        # Exact solid-prism validation is performed in ascending energy order
        # and stops at the first valid candidate.  Geometry/profile feasibility
        # has already been checked for every candidate above; the model's
        # inflated-footprint clearance implies solid clearance on horizontal
        # transit, so this deferred check is a safety net rather than a filter
        # that changes the returned optimum.
        for item in sorted(pending, key=lambda d: d["ub"]):
            path = item["path"]
            realized = item["realized"]
            polyline = _build_polyline_3d(path, realized)
            if self.validate_solid:
                solid_ok, solid_margin = validate_polyline_3d_solid(
                    polyline, self.oracle, horizontal_certified=True)
                if not solid_ok:
                    failures.append(
                        f"{item['name']}:solid_margin={solid_margin:.3g}")
                    continue
            best = TrajectoryResult(
                branch=item["branch_label"], cost_ub=item["ub"], cost_lb=lb,
                path_xy=tuple((float(x), float(y)) for x, y in path),
                profile=realized,
                polyline_3d=polyline,
                clearance_margin=item["margin"], feasible=True,
                stats={"raw_branch": item["raw_branch"],
                       "L_horizontal": float(_polyline_length(path)),
                       "profile_mode": self.profile_mode,
                       "candidate_mode": self.candidate_mode,
                       "layer_cap": (None if item["cap"] is None
                                     else float(item["cap"])),
                       "n_lp_segments": int(realized.metadata.get(
                           "n_lp_segments", 0)),
                       "n_realized_segments": len(realized.segments),
                       "lp_energy": (float(realized.lp_energy)
                                     if math.isfinite(realized.lp_energy)
                                     else None)})
            break
        if best is None:
            # Fallback to the legacy branch evaluator so the oracle remains
            # total; mark the result infeasible and retain explicit metadata.
            self._stats["fallbacks"] = self._stats.get("fallbacks", 0) + 1
            br, lb2, ub2 = self.oracle.evaluate_3d_arc_branches(
                p1, p2, float(payload_kg), use_optimal_speed=True)
            return TrajectoryResult(
                branch=f"legacy_fallback_{br}",
                cost_ub=float(ub2), cost_lb=float(max(lb, lb2)),
                path_xy=((float(p1[0]), float(p1[1])),
                         (float(p2[0]), float(p2[1]))),
                profile=None, polyline_3d=(), clearance_margin=float("nan"),
                feasible=False,
                stats={"failures": failures[:8]})
        best.stats["failures"] = failures[:8]
        return best


__all__ = ["TrajectoryResult", "VisibilityHeightPlanner",
           "_polyline_length", "_point_at_s", "_build_polyline_3d"]
