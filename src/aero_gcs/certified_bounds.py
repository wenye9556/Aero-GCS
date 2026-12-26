# -*- coding: utf-8 -*-
"""Certified lower bounds for continuous 3D arc trajectories.

Two mathematically validated strengthenings of the earlier height-threshold
cut are implemented:

1. **All-local height-threshold disjunction** over a chosen building set
   ``B`` (any subset is sound).  The inner lateral footprints are inward
   bevel offsets of radius ``d_safe - margin``, strictly contained in the
   true forbidden lateral set ``{x: dist(x, raw) < d_safe}``; the horizontal
   geodesic outside their union is computed by a conservative vectorized
   visibility graph (missing a crossing can only shorten the path, hence
   preserves the lower-bound property).
2. **Pitch-aware branch decomposition.**  The time set of any kinematically
   admissible trajectory is split into pure-vertical sets (``v_h = 0``,
   priced with ``L = 0``) and horizontal-moving sets (``v_h > 0``).  On the
   latter the model's climb/descent pitch limits imply
   ``Z_+^tr <= tan(25 deg) L_+^tr`` and ``-Z_-^tr <= tan(20 deg) L_-^tr``.
   Pure-vertical sets also carry mandatory terminal climb/descent lower
   bounds when an endpoint lies inside a building's true ``d_safe`` offset.
3. **Endpoint clearance-window cuts.**  If a destination endpoint lies in the
   interior of an inner-bevel footprint ``P_b`` while the origin is outside
   it, every horizontal transit path ends with a subpath of length at least
   ``delta_b = dist(p_b, boundary(P_b))`` inside ``P_b``, where ``z >= H_b``.
   Hence ``Z_s + tan(25 deg) (L - delta_b) >= H_b - z_a``.  Symmetrically, if
   the origin lies in ``int(P_b)`` while the destination is outside, the
   departure-window cut is ``-Z_d + tan(20 deg) (L - delta_b) >= H_b - z_b``.
   When both endpoints lie in the same component the uncapped cut is not used;
   mandatory terminal vertical maneuvers remain represented by ``V_start`` /
   ``V_end``.

The returned value is valid for every continuous trajectory allowed by the
model (terminal vertical segments exempt from lateral/roof margins, VRS-free
vertical speed branches, certified interval-envelope planes).  It is used by
the validation scripts and as a per-arc certificate; the fast planning oracle
is independent.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union

from . import physics as M
from .constants import MAX_CLIMB_ANGLE_DEG, MAX_DESC_ANGLE_DEG
from .layered_paths import local_building_indices


# ---------------------------------------------------------------------------
# Conservative fast geodesic lower bound (visible iff no proper edge crossing
# and no interior sample point inside the union)
# ---------------------------------------------------------------------------
def _union_parts(U: Any) -> List[Any]:
    if U.geom_type == "Polygon":
        return [U]
    if U.geom_type == "MultiPolygon":
        return list(U.geoms)
    return [g for g in getattr(U, "geoms", ()) if g.geom_type == "Polygon"]


def _rings_of(comps: Sequence[Any]) -> List[Any]:
    rings = []
    for c in comps:
        rings.append(c.exterior)
        rings.extend(c.interiors)
    return rings


def _proper_cross_any(nodes: np.ndarray, ii: np.ndarray, jj: np.ndarray,
                      edge_xy: np.ndarray, chunk: int = 1500) -> np.ndarray:
    m = len(ii)
    out = np.zeros(m, dtype=bool)
    if len(edge_xy) == 0:
        return out
    cx = edge_xy[:, 0]
    cy = edge_xy[:, 1]
    dx = edge_xy[:, 2]
    dy = edge_xy[:, 3]
    ex = dx - cx
    ey = dy - cy
    eps = 1e-9
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        ax = nodes[ii[s:e], 0][:, None]
        ay = nodes[ii[s:e], 1][:, None]
        bx = nodes[jj[s:e], 0][:, None]
        by = nodes[jj[s:e], 1][:, None]
        rx = bx - ax
        ry = by - ay
        o1 = rx * (cy[None, :] - ay) - ry * (cx[None, :] - ax)
        o2 = rx * (dy[None, :] - ay) - ry * (dx[None, :] - ax)
        o3 = ex[None, :] * (ay - cy[None, :]) - ey[None, :] * (ax - cx[None, :])
        o4 = ex[None, :] * (by - cy[None, :]) - ey[None, :] * (bx - cx[None, :])
        cross = (((o1 > eps) & (o2 < -eps)) | ((o1 < -eps) & (o2 > eps))) & \
                (((o3 > eps) & (o4 < -eps)) | ((o3 < -eps) & (o4 > eps)))
        out[s:e] = cross.any(axis=1)
    return out


def _ring_edges(U: Any) -> np.ndarray:
    comps = _union_parts(U)
    ex = []
    for r in _rings_of(comps):
        co = list(r.coords)
        if len(co) >= 2 and co[0] == co[-1]:
            co = co[:-1]
        n = len(co)
        for k in range(n):
            x1, y1 = co[k]
            x2, y2 = co[(k + 1) % n]
            ex.append((x1, y1, x2, y2))
    return np.asarray(ex, dtype=float) if ex else np.zeros((0, 4))


def _parity_inside(edges: np.ndarray, x: np.ndarray, y: np.ndarray,
                   chunk: int = 2500) -> np.ndarray:
    n = len(x)
    out = np.zeros(n, dtype=bool)
    if len(edges) == 0 or n == 0:
        return out
    x1 = edges[:, 0][None, :]
    y1 = edges[:, 1][None, :]
    x2 = edges[:, 2][None, :]
    y2 = edges[:, 3][None, :]
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        X = x[s:e][:, None]
        Y = y[s:e][:, None]
        den = np.where((y2 - y1) == 0.0, 1.0, (y2 - y1))
        cond = ((y1 > Y) != (y2 > Y)) & (X < x1 + (Y - y1) * (x2 - x1) / den)
        out[s:e] = (cond.sum(axis=1) & 1) == 1
    return out


def fast_geodesic_lb(p1: Sequence[float], p2: Sequence[float],
                     inner_polys: Sequence[Any],
                     ts: Sequence[float] = (0.25, 0.5, 0.75)
                     ) -> Tuple[float, Dict[str, Any]]:
    """Conservative lower bound on the geodesic outside interiors of polygons."""
    a = (float(p1[0]), float(p1[1]))
    b = (float(p2[0]), float(p2[1]))
    direct = math.hypot(b[0] - a[0], b[1] - a[1])
    if not inner_polys:
        return direct, {"nv": 0}
    U = unary_union(list(inner_polys))
    comps = _union_parts(U)
    if not comps:
        return direct, {"nv": 0}
    Uin = U.buffer(-1e-6)
    if Uin.is_empty:
        Uin = U
    if shapely.contains_xy(Uin, a[0], a[1]) or shapely.contains_xy(Uin, b[0], b[1]):
        return math.inf, {"nv": 0}
    rings = _rings_of(comps)
    edge_list = []
    node_list = [a, b]
    for r in rings:
        coords = list(r.coords)
        if len(coords) >= 2 and coords[0] == coords[-1]:
            coords = coords[:-1]
        for k in range(len(coords)):
            x1, y1 = coords[k]
            x2, y2 = coords[(k + 1) % len(coords)]
            edge_list.append((x1, y1, x2, y2))
        for x, y in coords:
            node_list.append((float(x), float(y)))
    seen = {(round(a[0], 9), round(a[1], 9)),
            (round(b[0], 9), round(b[1], 9))}
    rest = []
    for q in node_list[2:]:
        key = (round(q[0], 9), round(q[1], 9))
        if key in seen:
            continue
        seen.add(key)
        rest.append(q)
    nodes = np.asarray([a, b] + rest, dtype=float)
    n = len(nodes)
    edges = np.asarray(edge_list, dtype=float)
    ii0 = np.array([0], dtype=int)
    jj0 = np.array([1], dtype=int)
    dc = _proper_cross_any(nodes, ii0, jj0, edges)[0]
    prep_edges = _ring_edges(Uin)
    dm = bool(_parity_inside(
        prep_edges,
        np.array([a[0] + 0.5 * (b[0] - a[0])]),
        np.array([a[1] + 0.5 * (b[1] - a[1])]))[0])
    if (not dc) and (not dm):
        return direct, {"nv": n}
    ii, jj = np.triu_indices(n, 1)
    cross = _proper_cross_any(nodes, ii, jj, edges)
    blocked = cross.copy()
    idx = np.where(~cross)[0]
    if len(idx) > 0:
        xs_l = []
        ys_l = []
        for t in ts:
            xs_l.append((1.0 - t) * nodes[ii[idx], 0] + t * nodes[jj[idx], 0])
            ys_l.append((1.0 - t) * nodes[ii[idx], 1] + t * nodes[jj[idx], 1])
        X = np.concatenate(xs_l)
        Y = np.concatenate(ys_l)
        ins = _parity_inside(prep_edges, X, Y).reshape(len(ts), len(idx))
        blocked[idx] = ins.any(axis=0)
    dxy = np.hypot(nodes[ii, 0] - nodes[jj, 0],
                   nodes[ii, 1] - nodes[jj, 1])
    W = np.full((n, n), np.inf, dtype=float)
    W[ii[~blocked], jj[~blocked]] = dxy[~blocked]
    W[jj[~blocked], ii[~blocked]] = dxy[~blocked]
    dist = np.full(n, np.inf)
    dist[0] = 0.0
    vis = np.zeros(n, dtype=bool)
    for _ in range(n):
        tmp = np.where(vis, np.inf, dist)
        u = int(np.argmin(tmp))
        if not math.isfinite(tmp[u]):
            break
        if u == 1:
            break
        vis[u] = True
        dist = np.minimum(dist, dist[u] + W[u])
    d = float(dist[1])
    if not math.isfinite(d):
        return math.inf, {"nv": n}
    return max(0.0, d - 1e-8 * max(1.0, d)), {"nv": n}


# ---------------------------------------------------------------------------
# Split branch LP with mandatory terminal vertical maneuvers
# ---------------------------------------------------------------------------
_SPLIT_LP_CACHE: Dict[Tuple[float, ...], float] = {}


_TAN_CLIMB = math.nextafter(math.tan(math.radians(float(MAX_CLIMB_ANGLE_DEG))),
                            math.inf)
_TAN_DESC = math.nextafter(math.tan(math.radians(float(MAX_DESC_ANGLE_DEG))),
                           math.inf)


def split_branch_lp(d_min: float, dz: float, W: float,
                    climb_req: float = 0.0, descent_req: float = 0.0,
                    v_start: float = 0.0, v_end: float = 0.0,
                    cuts: Sequence[Tuple[float, float, float]] = (),
                    desc_cuts: Sequence[Tuple[float, float, float]] = (),
                    pitch: bool = True) -> float:
    """Certified pitch-aware branch LP with terminal vertical decomposition.

    ``cuts`` is a sequence of ``(H_b, delta_b, z_a)`` destination-window
    triples: any trajectory ending inside ``P_b`` with origin outside has
    ``Z_s + tan(25 deg) (L - delta_b) >= H_b - z_a``.  ``desc_cuts`` is the
    symmetric departure-window family ``(H_b, delta_b, z_b)`` yielding
    ``-Z_d + tan(20 deg) (L - delta_b) >= H_b - z_b``.
    """
    from scipy.optimize import linprog
    d_min = float(d_min)
    dz = float(dz)
    W = float(W)
    cr = max(0.0, float(climb_req))
    dr = max(0.0, float(descent_req))
    vs = max(0.0, float(v_start))
    ve = max(0.0, float(v_end))
    cut_key = tuple(sorted((float(c[0]), float(c[1]), float(c[2]))
                           for c in cuts))
    desc_key = tuple(sorted((float(c[0]), float(c[1]), float(c[2]))
                            for c in desc_cuts))
    if (not pitch) and not cut_key and not desc_key and vs < 1e-12 and ve < 1e-12:
        return float(M._branch_lp_certified(d_min, dz, W, cr, dr))
    key = (round(d_min, 9), round(dz, 9), round(W, 9), round(cr, 9),
           round(dr, 9), round(vs, 9), round(ve, 9), bool(pitch),
           cut_key, desc_key)
    hit = _SPLIT_LP_CACHE.get(key)
    if hit is not None:
        return hit
    if not (20.0 - 1e-6 <= W <= 30.0 + 1e-6):
        raise RuntimeError(f"split_branch_lp: W={W} out of domain")
    nv = 17
    # 0 Lp,1 Lz,2 Lm,3 Tp,4 Tz,5 Tm,6 Zm,7 Zp,8 Ep,9 Ez,10 Em,
    # 11 Zs,12 Ts,13 Es,14 Zd,15 Td,16 Ed
    obj = np.zeros(nv)
    obj[8] = obj[9] = obj[10] = 1.0
    obj[13] = obj[16] = 1.0
    A_ub: List[np.ndarray] = []
    b_ub: List[float] = []

    def add(entries, rhs):
        r = np.zeros(nv)
        for i, v in entries:
            r[i] += v
        A_ub.append(r)
        b_ub.append(float(rhs))

    for L, T in ((0, 3), (1, 4), (2, 5)):
        add([(L, 1.0), (T, -15.0)], 0.0)
    add([(7, 1.0), (3, -6.0)], 0.0)
    add([(7, -1.0), (3, 0.5)], 0.0)
    add([(6, 1.0), (5, 0.5)], 0.0)
    add([(6, -1.0), (5, -3.0)], 0.0)
    add([(0, -1.0), (1, -1.0), (2, -1.0)], -d_min)
    if cr > 0.0:
        add([(7, -1.0), (11, -1.0)], -cr)
    if dr > 0.0:
        add([(6, 1.0), (14, 1.0)], -dr)
    if vs > 0.0:
        add([(11, -1.0)], -vs)
    add([(11, 1.0), (12, -6.0)], 0.0)
    add([(11, -1.0), (12, 0.5)], 0.0)
    if ve > 0.0:
        add([(14, 1.0)], -ve)
    add([(14, 1.0), (15, 0.5)], 0.0)
    add([(14, -1.0), (15, -3.0)], 0.0)
    if pitch:
        # Horizontal-moving climb/descent portions obey the pitch limits.
        # Pure-vertical sets (variables 11/14) have v_h = 0 and are exempt.
        add([(7, 1.0), (0, -_TAN_CLIMB)], 0.0)
        add([(6, -1.0), (2, -_TAN_DESC)], 0.0)
    for (Hb, delta, za) in cut_key:
        # Zs + tan(25 deg) * (Lp + Lz + Lm - delta) >= Hb - za
        add([(11, -1.0), (0, -_TAN_CLIMB), (1, -_TAN_CLIMB),
             (2, -_TAN_CLIMB)],
            -(float(Hb) - float(za) + _TAN_CLIMB * float(delta)))
    for (Hb, delta, zb) in desc_key:
        # Reverse-path depth cut: -Zd + tan(20 deg) * (L - delta) >= Hb - zb
        add([(14, 1.0), (0, -_TAN_DESC), (1, -_TAN_DESC),
             (2, -_TAN_DESC)],
            -(float(Hb) - float(zb) + _TAN_DESC * float(delta)))
    planes = M._BRANCH_ENVELOPE.get_branch_planes(W)
    for (a, c, b) in planes[M.BRANCH_PLUS]:
        add([(0, a), (7, c), (3, b), (8, -1.0)], 0.0)
        add([(11, c), (12, b), (13, -1.0)], 0.0)
    for (a, c, b) in planes[M.BRANCH_ZERO]:
        add([(1, a), (4, b), (9, -1.0)], 0.0)
    for (a, c, b) in planes[M.BRANCH_MINUS]:
        add([(2, a), (6, c), (5, b), (10, -1.0)], 0.0)
        add([(14, c), (15, b), (16, -1.0)], 0.0)
    A_eq = np.zeros((1, nv))
    A_eq[0, 7] = 1.0
    A_eq[0, 11] = 1.0
    A_eq[0, 6] = 1.0
    A_eq[0, 14] = 1.0
    b_eq = np.asarray([dz], dtype=float)
    bounds = []
    for i in range(nv):
        bounds.append((None, 0.0) if i in (6, 14) else (0.0, None))
    res = linprog(obj, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub),
                  A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        val = float(M._branch_lp_certified(d_min, dz, W, cr, dr))
    else:
        fun = float(res.fun)
        guard = 1e-7 * max(1.0, abs(fun)) + 1e-4
        val = max(0.0, fun - guard) if fun > guard else 0.0
    _SPLIT_LP_CACHE[key] = val
    return val


# ---------------------------------------------------------------------------
# Geometry preparation and certified arc bound
# ---------------------------------------------------------------------------
def _bevel_polys(oracle: Any, ids: Sequence[int], margin: float = 0.01
                 ) -> Dict[int, Any]:
    oracle._ensure_raw_geom()
    cache = getattr(oracle, "_cert_bevel_cache", None)
    if cache is None:
        cache = {}
        oracle._cert_bevel_cache = cache
    d_safe = float(oracle.safety_margin_2d)
    r = max(0.0, d_safe - float(margin))
    out: Dict[int, Any] = {}
    for idx in ids:
        key = (int(idx), round(r, 6))
        poly = cache.get(key)
        if poly is None:
            raw = oracle._raw_polys[int(idx)]
            poly = raw.buffer(r, join_style="bevel") if r > 0.0 else raw
            cache[key] = poly
        out[int(idx)] = poly
    return out


def _endpoint_forced_all(oracle: Any, p1: Sequence[float], p2: Sequence[float],
                         margin: float = 1e-4) -> List[int]:
    d_safe = float(oracle.safety_margin_2d)
    if d_safe <= 0.0:
        return []
    oracle._ensure_raw_geom()
    pa = Point(float(p1[0]), float(p1[1]))
    pb = Point(float(p2[0]), float(p2[1]))
    out = []
    for idx, raw in enumerate(oracle._raw_polys):
        if (raw.distance(pa) < d_safe - margin or
                raw.distance(pb) < d_safe - margin):
            out.append(int(idx))
    return out


def _arc_plan(oracle: Any, p1: Sequence[float], p2: Sequence[float],
              *, max_buildings: int = 24, corridor_pad: float = 140.0,
              pad: float = 80.0, margin: float = 0.01
              ) -> Dict[str, Any]:
    """Payload-independent geodesic/threshold geometry for one arc."""
    oracle._ensure_raw_geom()
    cache = getattr(oracle, "_cert_plan_cache", None)
    if cache is None:
        cache = {}
        oracle._cert_plan_cache = cache
    key = (float(p1[0]), float(p1[1]), float(p1[2]),
           float(p2[0]), float(p2[1]), float(p2[2]),
           int(max_buildings), float(corridor_pad), float(pad),
           float(margin))
    hit = cache.get(key)
    if hit is not None:
        return hit
    d_xy = math.hypot(float(p2[0]) - float(p1[0]),
                      float(p2[1]) - float(p1[1]))
    local = local_building_indices(oracle, p1, p2, pad=pad)
    forced_all = _endpoint_forced_all(oracle, p1, p2)
    forced_set = set(forced_all)
    # Corridor-filter and cap the building set B (any subset is sound).
    from shapely.geometry import LineString
    seg = LineString([(float(p1[0]), float(p1[1])),
                      (float(p2[0]), float(p2[1]))])
    cand = []
    for idx in local:
        if idx in forced_set:
            continue
        try:
            dist = float(oracle._raw_polys[int(idx)].distance(seg))
        except Exception:
            dist = 0.0
        if dist <= float(corridor_pad) + 1e-9:
            cand.append((dist, int(idx)))
    cand.sort(key=lambda t: (t[0], t[1]))
    nonforced = [idx for _, idx in cand[:max(1, int(max_buildings))]]
    ids = sorted(set(nonforced) | forced_set)
    polys = _bevel_polys(oracle, ids, margin=margin)
    H = {idx: float(oracle.b[idx]["h"]) + float(oracle.h_safe)
         for idx in ids}
    h_forced = max((H[idx] for idx in forced_all), default=None)
    # Mandatory terminal vertical maneuvers (true Euclidean offset).
    d_safe = float(oracle.safety_margin_2d)
    v_start = 0.0
    v_end = 0.0
    if d_safe > 0.0:
        pa_xy = (float(p1[0]), float(p1[1]))
        pb_xy = (float(p2[0]), float(p2[1]))
        pa = Point(*pa_xy)
        pb = Point(*pb_xy)
        for idx in forced_all:
            raw = oracle._raw_polys[idx]
            Hh = H[idx]
            if raw.distance(pa) < d_safe - 1e-4:
                v_start = max(v_start, max(0.0, Hh - float(p1[2])))
            if raw.distance(pb) < d_safe - 1e-4:
                v_end = max(v_end, max(0.0, Hh - float(p2[2])))
    # Endpoint clearance-window cuts (destination side).  If p_b lies in the
    # interior of the inner bevel P_b and p_a lies outside P_b, the final
    # horizontal subpath inside P_b has length at least
    # delta_b = dist(p_b, boundary(P_b)); the cut is valid for every path
    # (including non-simple paths and paths with terminal vertical legs).
    cuts: List[Tuple[float, float, float]] = []
    desc_cuts: List[Tuple[float, float, float]] = []
    if d_safe > 0.0:
        pa = Point(float(p1[0]), float(p1[1]))
        pb = Point(float(p2[0]), float(p2[1]))
        for idx in forced_all:
            P = polys[int(idx)]
            try:
                inside_b = bool(P.contains(pb))
                inside_a = bool(P.contains(pa))
            except Exception:
                continue
            Hh = float(H[idx])
            # Destination window: p_b in int(P_b), p_a outside int(P_b).
            if inside_b and not inside_a:
                dep = float(P.boundary.distance(pb))
                if dep > 1e-6 and Hh > float(p1[2]) + 1e-9:
                    # Outward-safe rounding: delta down, H down, z_a up.
                    delta_r = max(0.0, math.nextafter(dep, -math.inf))
                    cuts.append((math.nextafter(Hh, -math.inf), delta_r,
                                 math.nextafter(float(p1[2]), math.inf)))
            # Departure window (reverse-path cut): p_a in int(P_b),
            # p_b outside int(P_b); uses the descent pitch limit.
            if inside_a and not inside_b:
                dep = float(P.boundary.distance(pa))
                if dep > 1e-6 and Hh > float(p2[2]) + 1e-9:
                    delta_r = max(0.0, math.nextafter(dep, -math.inf))
                    desc_cuts.append((math.nextafter(Hh, -math.inf), delta_r,
                                      math.nextafter(float(p2[2]), math.inf)))
    # Threshold rows: avoid all non-forced B (h=-inf) and each critical h.
    geo_cache: Dict[Tuple[int, ...], float] = {}

    def geo(active: Sequence[int]) -> float:
        key_a = tuple(sorted(int(i) for i in active))
        if key_a in geo_cache:
            return geo_cache[key_a]
        if not key_a:
            geo_cache[key_a] = d_xy
            return d_xy
        d, _info = fast_geodesic_lb(p1, p2, [polys[i] for i in key_a])
        geo_cache[key_a] = d
        return d

    rows: List[Tuple[Optional[float], float, Optional[float]]] = []
    d_all = geo(nonforced)
    rows.append((None, d_all, h_forced))
    crit = sorted({H[idx] for idx in nonforced} |
                  ({h_forced} if h_forced is not None else set()))
    for h in crit:
        active = [idx for idx in nonforced if H[idx] > h + 1e-12]
        over = [H[idx] for idx in nonforced if H[idx] <= h + 1e-12]
        if h_forced is not None:
            over.append(h_forced)
        peak = max(over) if over else None
        d_u = geo(active)
        rows.append((float(h), d_u, peak))
    plan = {"rows": rows, "v_start": v_start, "v_end": v_end,
            "d_xy": d_xy, "nB": len(nonforced), "nF": len(forced_all),
            "h_forced": h_forced, "cuts": cuts, "desc_cuts": desc_cuts}
    cache[key] = plan
    return plan


def certified_arc_lb(oracle: Any, p1: Sequence[float], p2: Sequence[float],
                     W: float, *, max_buildings: int = 24,
                     corridor_pad: float = 140.0, pad: float = 80.0,
                     margin: float = 0.01,
                     detail: bool = False,
                     use_old: bool = True) -> Any:
    """Certified continuous-path lower bound for one arc and weight ``W``."""
    d_xy = math.hypot(float(p2[0]) - float(p1[0]),
                      float(p2[1]) - float(p1[1]))
    dz = float(p2[2]) - float(p1[2])
    base = float(M.universal_arc_lb_base(d_xy, dz, W))
    if d_xy < 1e-9 or float(oracle.safety_margin_2d) <= 0.0:
        # Pure vertical arc or no lateral clearance requirement: obstacle
        # cuts are vacuous and terminal vertical legs are exempt from margins.
        if detail:
            return {"lb": base, "base": base, "old": base,
                    "threshold": base, "best_row": None,
                    "v_start": 0.0, "v_end": 0.0, "rows": [],
                    "nB": 0, "nF": 0, "h_forced": None,
                    "cuts": [], "desc_cuts": []}
        return base
    old = (float(oracle.obstacle_branch_lb(p1, p2, W))
           if use_old else 0.0)
    plan = _arc_plan(oracle, p1, p2, max_buildings=max_buildings,
                     corridor_pad=corridor_pad, pad=pad, margin=margin)
    z0, z1 = float(p1[2]), float(p2[2])
    best = math.inf
    best_row = None
    rows_out = []
    for h, d_u, peak in plan["rows"]:
        if not math.isfinite(d_u):
            continue
        cr = max(0.0, peak - z0) if peak is not None else 0.0
        dr = max(0.0, peak - z1) if peak is not None else 0.0
        val = split_branch_lp(d_u, dz, W, cr, dr,
                              plan["v_start"], plan["v_end"],
                              plan.get("cuts", ()),
                              plan.get("desc_cuts", ()))
        if detail:
            rows_out.append({"h": h, "d": d_u, "peak": peak, "Q": val})
        if val < best:
            best = val
            best_row = (h, d_u, peak)
    if not math.isfinite(best):
        best = 0.0
    lb = max(base, old, best)
    if detail:
        return {"lb": lb, "base": base, "old": old, "threshold": best,
                "best_row": best_row, "v_start": plan["v_start"],
                "v_end": plan["v_end"], "rows": rows_out,
                "nB": plan["nB"], "nF": plan["nF"],
                "h_forced": plan["h_forced"],
                "cuts": list(plan.get("cuts", ())),
                "desc_cuts": list(plan.get("desc_cuts", ()))}
    return lb


__all__ = ["fast_geodesic_lb", "split_branch_lp", "certified_arc_lb"]
