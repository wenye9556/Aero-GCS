# -*- coding: utf-8 -*-
"""Height-layered horizontal path candidates for continuous 3D trajectories.

The legacy visibility planner builds at most a tangent bypass and one or two
quantile layers, and rejects every detour candidate whose endpoint lies inside
an inflated footprint.  This module implements a height-aware layer search:

* endpoint-covering ("host") footprints are excluded from the lateral blocking
  raster because the terminal vertical climb/descent at a vertiport is exempt
  from the lateral and roof margins, while the continuous-height profile still
  prices the required roof clearance at the endpoint;
* for every critical roof-clearance height ``cap`` in the local neighbourhood,
  a shortest horizontal path is searched on a clearance raster in which cells
  covered by buildings with ``H_b > cap`` are blocked and cells with
  ``H_b <= cap`` are passable (the trajectory may overfly those lower roofs);
* grid paths are string-pulled against the exact inflated footprints of the
  blocked buildings, so each returned polyline is laterally clear of every
  building taller than the selected layer (except endpoint-covering hosts,
  whose roof windows are then enforced exactly by ``height_profile``).

The candidate paths are geometry only (independent of payload and altitude);
``VisibilityHeightPlanner`` attaches exact clearance profiles and optimized
height profiles to each candidate.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

_DIRS = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
         (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
         (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)))

try:
    from numba import njit as _njit
except Exception:  # pragma: no cover - numba is optional for the fallback
    _njit = None

if _njit is not None:
    @_njit(cache=False)
    def _heap_push(hf, hn, size, fval, node):
        i = size
        hf[i] = fval
        hn[i] = node
        size += 1
        while i > 0:
            p = (i - 1) // 2
            if hf[p] < hf[i] or (hf[p] == hf[i] and hn[p] <= hn[i]):
                break
            tf = hf[p]
            hf[p] = hf[i]
            hf[i] = tf
            tn = hn[p]
            hn[p] = hn[i]
            hn[i] = tn
            i = p
        return size

    @_njit(cache=False)
    def _heap_pop(hf, hn, size):
        f0 = hf[0]
        n0 = hn[0]
        size -= 1
        if size > 0:
            hf[0] = hf[size]
            hn[0] = hn[size]
            i = 0
            while True:
                l = 2 * i + 1
                r = l + 1
                m = i
                if l < size and (hf[l] < hf[m] or
                                 (hf[l] == hf[m] and hn[l] < hn[m])):
                    m = l
                if r < size and (hf[r] < hf[m] or
                                 (hf[r] == hf[m] and hn[r] < hn[m])):
                    m = r
                if m == i:
                    break
                tf = hf[m]
                hf[m] = hf[i]
                hf[i] = tf
                tn = hn[m]
                hn[m] = hn[i]
                hn[i] = tn
                i = m
        return f0, n0, size

    @_njit(cache=False)
    def _astar_kernel(xs0, ys0, res, nx, ny, allowed_flat,
                      sx, sy, gx, gy):
        N = nx * ny
        start = sy * nx + sx
        goal = gy * nx + gx
        if start == goal:
            out = np.empty(1, dtype=np.int64)
            out[0] = start
            return True, out
        # Conservative capacity: each node can be relaxed at most once per
        # incoming direction; a generous bound avoids overflow checks.
        cap = 16 * N + 64
        hf = np.empty(cap, dtype=np.float64)
        hn = np.empty(cap, dtype=np.int64)
        gbest = np.full(N, np.inf, dtype=np.float64)
        prev = np.full(N, -1, dtype=np.int64)
        closed = np.zeros(N, dtype=np.uint8)
        gbest[start] = 0.0
        size = 0
        size = _heap_push(hf, hn, size,
                          math.hypot(gx - sx, gy - sy), start)
        found = False
        while size > 0:
            _f, node, size = _heap_pop(hf, hn, size)
            if closed[node] != 0:
                continue
            closed[node] = 1
            if node == goal:
                found = True
                break
            cx = node % nx
            cy = node // nx
            gu = gbest[node]
            for k in range(8):
                if k == 0:
                    dx = 1; dy = 0; step = 1.0
                elif k == 1:
                    dx = -1; dy = 0; step = 1.0
                elif k == 2:
                    dx = 0; dy = 1; step = 1.0
                elif k == 3:
                    dx = 0; dy = -1; step = 1.0
                elif k == 4:
                    dx = 1; dy = 1; step = 1.4142135623730951
                elif k == 5:
                    dx = 1; dy = -1; step = 1.4142135623730951
                elif k == 6:
                    dx = -1; dy = 1; step = 1.4142135623730951
                else:
                    dx = -1; dy = -1; step = 1.4142135623730951
                nx_ = cx + dx
                ny_ = cy + dy
                if nx_ < 0 or nx_ >= nx or ny_ < 0 or ny_ >= ny:
                    continue
                nid = ny_ * nx + nx_
                if allowed_flat[nid] == 0 or closed[nid] != 0:
                    continue
                if dx != 0 and dy != 0:
                    if (allowed_flat[cy * nx + nx_] == 0 or
                            allowed_flat[ny_ * nx + cx] == 0):
                        continue
                ng = gu + step
                if ng < gbest[nid] - 1e-12:
                    gbest[nid] = ng
                    prev[nid] = node
                    h = math.hypot(gx - nx_, gy - ny_)
                    size = _heap_push(hf, hn, size, ng + h, nid)
        if not found:
            return False, np.empty(0, dtype=np.int64)
        tmp = np.empty(N, dtype=np.int64)
        cnt = 0
        cur = goal
        while cur != -1 and cnt < N:
            tmp[cnt] = cur
            cnt += 1
            cur = prev[cur]
        out = np.empty(cnt, dtype=np.int64)
        for i in range(cnt):
            out[i] = tmp[cnt - 1 - i]
        return True, out


def _poly_edges(poly: Any) -> Tuple[np.ndarray, np.ndarray]:
    cs = np.asarray(poly.exterior.coords, dtype=float)
    if cs.shape[0] >= 2 and np.allclose(cs[0], cs[-1]):
        cs = cs[:-1]
    x1, y1 = cs[:, 0], cs[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    bounds = np.asarray([cs[:, 0].min(), cs[:, 0].max(),
                         cs[:, 1].min(), cs[:, 1].max()], dtype=float)
    return np.column_stack([x1, y1, x2, y2]), bounds


def _segment_hits_poly(edges: np.ndarray, bounds: np.ndarray,
                       ax: float, ay: float, bx: float, by: float) -> bool:
    """True iff segment (a,b) enters the strict interior of a polygon.

    This mirrors ``VisibilityHeightPlanner._segment_enters_poly`` with
    vectorized edge arrays; boundary tangency and grazing are allowed.
    """
    if (max(ax, bx) < bounds[0] or min(ax, bx) > bounds[1]
            or max(ay, by) < bounds[2] or min(ay, by) > bounds[3]):
        return False
    x1, y1, x2, y2 = edges[:, 0], edges[:, 1], edges[:, 2], edges[:, 3]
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
    l2 = dx * dx + dy * dy
    for frac in (0.2, 0.4, 0.5, 0.6, 0.8):
        px = ax + frac * vx
        py = ay + frac * vy
        qx, qy = px - x1, py - y1
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = np.clip((qx * dx + qy * dy) / l2, 0.0, 1.0)
        cx, cy = qx - tt * dx, qy - tt * dy
        if np.min(cx * cx + cy * cy) <= 1e-12:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (py - y1) / (y2 - y1) + x1
        cond = (((y1 > py) != (y2 > py)) & (px < xint))
        if int(np.count_nonzero(cond)) % 2 == 1:
            return True
    return False


if _njit is not None:
    @_njit(cache=False)
    def _seg_hits_edges_nb(edges, ax, ay, bx, by):
        """Scalar Numba twin of ``_segment_hits_poly`` on one polygon."""
        nb = edges.shape[0]
        dx = bx - ax
        dy = by - ay
        vx = dx
        vy = dy
        # Proper edge crossings.
        for k in range(nb):
            x1 = edges[k, 0]
            y1 = edges[k, 1]
            x2 = edges[k, 2]
            y2 = edges[k, 3]
            dxe = x2 - x1
            dye = y2 - y1
            e1ux = x1 - ax
            e1uy = y1 - ay
            e2ux = x2 - ax
            e2uy = y2 - ay
            d1 = vx * e1uy - vy * e1ux
            d2 = vx * e2uy - vy * e2ux
            d3 = -dxe * e1uy + dye * e1ux
            d4 = dxe * (by - y1) - dye * (bx - x1)
            if (d1 * d2 < -1e-12) and (d3 * d4 < -1e-12):
                return True
        # Interior samples: distance-to-boundary guard then ray-casting parity.
        for fi in range(5):
            frac = 0.2 + 0.15 * fi
            px = ax + frac * vx
            py = ay + frac * vy
            mind = 1e300
            for k in range(nb):
                x1 = edges[k, 0]
                y1 = edges[k, 1]
                x2 = edges[k, 2]
                y2 = edges[k, 3]
                dxe = x2 - x1
                dye = y2 - y1
                l2 = dxe * dxe + dye * dye
                if l2 <= 0.0:
                    continue
                qx = px - x1
                qy = py - y1
                tt = (qx * dxe + qy * dye) / l2
                if tt < 0.0:
                    tt = 0.0
                elif tt > 1.0:
                    tt = 1.0
                cx = qx - tt * dxe
                cy = qy - tt * dye
                d = cx * cx + cy * cy
                if d < mind:
                    mind = d
            if mind <= 1e-12:
                continue
            cnt = 0
            for k in range(nb):
                x1 = edges[k, 0]
                y1 = edges[k, 1]
                x2 = edges[k, 2]
                y2 = edges[k, 3]
                if (y1 > py) != (y2 > py):
                    xint = (x2 - x1) * (py - y1) / (y2 - y1) + x1
                    if px < xint:
                        cnt += 1
            if cnt % 2 == 1:
                return True
        return False

    @_njit(cache=False)
    def _visible_active_nb(all_edges, bounds, starts, ends,
                           ax, ay, bx, by):
        """True iff segment (a,b) enters no active polygon interior."""
        for p in range(bounds.shape[0]):
            if (max(ax, bx) < bounds[p, 0]
                    or min(ax, bx) > bounds[p, 1]
                    or max(ay, by) < bounds[p, 2]
                    or min(ay, by) > bounds[p, 3]):
                continue
            st = starts[p]
            en = ends[p]
            if _seg_hits_edges_nb(all_edges[st:en], ax, ay, bx, by):
                return False
        return True
else:  # pragma: no cover
    _seg_hits_edges_nb = None
    _visible_active_nb = None


def _make_visible_checker(active_edges):
    """Return ``visible(a, b)`` with the exact same predicate as before.

    All active polygon edges are packed once so Numba evaluates a visibility
    query in one compiled call instead of one Python call per polygon.
    """
    if not active_edges:
        return lambda a, b: True
    if _visible_active_nb is None:
        def visible_py(a, b):
            for edges, bounds in active_edges:
                if _segment_hits_poly(edges, bounds, a[0], a[1],
                                      b[0], b[1]):
                    return False
            return True
        return visible_py
    parts = []
    bounds_list = []
    starts = []
    ends = []
    off = 0
    for edges, bounds in active_edges:
        n = int(edges.shape[0])
        if n <= 0:
            continue
        parts.append(edges)
        bounds_list.append(bounds)
        starts.append(off)
        ends.append(off + n)
        off += n
    if not parts:
        return lambda a, b: True
    all_edges = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)
    b_arr = np.ascontiguousarray(np.asarray(bounds_list, dtype=np.float64))
    s_arr = np.asarray(starts, dtype=np.int64)
    e_arr = np.asarray(ends, dtype=np.int64)

    def visible(a, b):
        return bool(_visible_active_nb(all_edges, b_arr, s_arr, e_arr,
                                       float(a[0]), float(a[1]),
                                       float(b[0]), float(b[1])))
    return visible


def local_building_indices(oracle: Any, p1: Sequence[float], p2: Sequence[float],
                           pad: float = 80.0) -> List[int]:
    """Building indices whose raw footprint bbox intersects the padded corridor."""
    min_x = min(float(p1[0]), float(p2[0])) - pad
    max_x = max(float(p1[0]), float(p2[0])) + pad
    min_y = min(float(p1[1]), float(p2[1])) - pad
    max_y = max(float(p1[1]), float(p2[1])) + pad
    out: List[int] = []
    for idx, bd in enumerate(oracle.b):
        poly = bd["poly"]
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        if (max(xs) >= min_x and min(xs) <= max_x
                and max(ys) >= min_y and min(ys) <= max_y):
            out.append(idx)
    return out


def _endpoint_hosts(oracle: Any, p1: Sequence[float], p2: Sequence[float],
                    local: Sequence[int]) -> Set[int]:
    from shapely.geometry import Point
    pts = [Point(float(p1[0]), float(p1[1])), Point(float(p2[0]), float(p2[1]))]
    out: Set[int] = set()
    for idx in local:
        poly = oracle._infl_poly(int(idx))
        if any(poly.covers(q) for q in pts):
            out.add(int(idx))
    return out


def clearance_raster(oracle: Any, local: Sequence[int], bbox: Tuple[float, float, float, float],
                     res: float, exclude: Optional[Set[int]] = None,
                     buffer_pad: float = 0.0
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize max roof-clearance height ``H_b`` over inflated footprints.

    Returns ``(xs, ys, H)`` where ``H[j, i]`` is the maximum ``z_b + h_safe``
    of non-excluded buildings whose inflated footprint covers cell centre
    ``(xs[i], ys[j])`` (0 where none).  ``buffer_pad`` conservatively blocks
    every cell whose centre lies within that distance of a footprint, so a
    straight edge between two adjacent allowed cell centres cannot clip a
    blocked polygon (0.75 * res suffices for 8-neighbour edges).
    """
    from matplotlib.path import Path as MplPath
    minx, maxx, miny, maxy = (float(v) for v in bbox)
    nx = int(math.ceil((maxx - minx) / res)) + 1
    ny = int(math.ceil((maxy - miny) / res)) + 1
    xs = minx + np.arange(nx, dtype=float) * res
    ys = miny + np.arange(ny, dtype=float) * res
    xx, yy = np.meshgrid(xs, ys)
    H = np.zeros((ny, nx), dtype=float)
    ex = exclude or set()
    for idx in local:
        if int(idx) in ex:
            continue
        poly = oracle._infl_poly(int(idx))
        if buffer_pad > 0.0:
            poly = poly.buffer(float(buffer_pad))
        b = poly.bounds
        ix0 = max(0, int(math.floor((b[0] - minx) / res)))
        ix1 = min(nx - 1, int(math.ceil((b[2] - minx) / res)))
        iy0 = max(0, int(math.floor((b[1] - miny) / res)))
        iy1 = min(ny - 1, int(math.ceil((b[3] - miny) / res)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        pts = np.column_stack([xx[iy0:iy1 + 1, ix0:ix1 + 1].ravel(),
                               yy[iy0:iy1 + 1, ix0:ix1 + 1].ravel()])
        inside = MplPath(np.asarray(poly.exterior.coords)).contains_points(pts)
        inside = inside.reshape(iy1 - iy0 + 1, ix1 - ix0 + 1)
        hv = float(oracle.b[int(idx)]["h"]) + float(oracle.h_safe)
        sub = H[iy0:iy1 + 1, ix0:ix1 + 1]
        sub[inside] = np.maximum(sub[inside], hv)
    return xs, ys, H


def _grid_astar(xs: np.ndarray, ys: np.ndarray, allowed: np.ndarray,
                p1xy: Tuple[float, float], p2xy: Tuple[float, float], res: float,
                active_edges: Sequence[Tuple[np.ndarray, np.ndarray]] = ()
                ) -> Optional[List[Tuple[float, float]]]:
    nx = len(xs)
    ny = len(ys)
    allowed = np.array(allowed, dtype=bool, copy=True)

    def cell(q: Tuple[float, float]) -> Tuple[int, int]:
        ix = int(round((q[0] - float(xs[0])) / res))
        iy = int(round((q[1] - float(ys[0])) / res))
        return max(0, min(nx - 1, ix)), max(0, min(ny - 1, iy))

    visible = _make_visible_checker(active_edges)

    def attach(q: Tuple[float, float]) -> Optional[Tuple[int, int]]:
        """Nearest allowed cell centre visible from exact endpoint ``q``."""
        cx0, cy0 = cell(q)
        best = None
        bestd = math.inf
        max_rad = max(nx, ny)
        for rad in range(max_rad + 1):
            if best is not None and rad * res > bestd:
                break
            # Iterate only the perimeter of the Chebyshev ring; the previous
            # square scan evaluated (and skipped) the interior O(rad^2) cells
            # again at every radius, which made distant attachments cubic.
            for dy in range(-rad, rad + 1):
                if dy == -rad or dy == rad:
                    dx_iter = range(-rad, rad + 1)
                else:
                    dx_iter = (-rad, rad) if rad > 0 else (0,)
                for dx in dx_iter:
                    ix, iy = cx0 + dx, cy0 + dy
                    if not (0 <= ix < nx and 0 <= iy < ny):
                        continue
                    if not allowed[iy, ix]:
                        continue
                    qc = (float(xs[ix]), float(ys[iy]))
                    if not visible(q, qc):
                        continue
                    d = math.hypot(qc[0] - q[0], qc[1] - q[1])
                    if (best is None or d < bestd - 1e-12 or
                            (abs(d - bestd) <= 1e-12 and
                             (iy, ix) < (best[1], best[0]))):
                        best = (ix, iy)
                        bestd = d
        return best

    s_att = attach(p1xy)
    g_att = attach(p2xy)
    if s_att is None or g_att is None:
        return None
    sx, sy = s_att
    gx, gy = g_att
    if (sx, sy) == (gx, gy):
        if visible(p1xy, p2xy):
            return []
        return [(float(xs[sx]), float(ys[sy]))]
    if _njit is not None:
        flat = np.ascontiguousarray(allowed.ravel(), dtype=np.bool_)
        found, nodes = _astar_kernel(float(xs[0]), float(ys[0]), float(res),
                                     nx, ny, flat, sx, sy, gx, gy)
        if not found:
            return None
        return [(float(xs[int(n) % nx]), float(ys[int(n) // nx]))
                for n in nodes]
    gbest = np.full((ny, nx), math.inf, dtype=float)
    prev = np.full((ny, nx, 2), -1, dtype=np.int32)
    closed = np.zeros((ny, nx), dtype=bool)
    gbest[sy, sx] = 0.0
    heap: List[Tuple[float, float, int, int]] = [
        (math.hypot(gx - sx, gy - sy), 0.0, sx, sy)]
    found = False
    while heap:
        _f, gu, cx, cy = heapq.heappop(heap)
        if closed[cy, cx]:
            continue
        closed[cy, cx] = True
        if cx == gx and cy == gy:
            found = True
            break
        for dx, dy, step in _DIRS:
            nx_, ny_ = cx + dx, cy + dy
            if not (0 <= nx_ < nx and 0 <= ny_ < ny):
                continue
            if not allowed[ny_, nx_] or closed[ny_, nx_]:
                continue
            if dx != 0 and dy != 0:
                if not allowed[cy, nx_] or not allowed[ny_, cx]:
                    continue
            ng = gu + step
            if ng < gbest[ny_, nx_] - 1e-12:
                gbest[ny_, nx_] = ng
                prev[ny_, nx_, 0] = cx
                prev[ny_, nx_, 1] = cy
                h = math.hypot(gx - nx_, gy - ny_)
                heapq.heappush(heap, (ng + h, ng, nx_, ny_))
    if not found:
        return None
    cells: List[Tuple[float, float]] = []
    cx, cy = gx, gy
    for _ in range(nx * ny + 5):
        cells.append((float(xs[cx]), float(ys[cy])))
        if cx == sx and cy == sy:
            break
        px = int(prev[cy, cx, 0])
        py = int(prev[cy, cx, 1])
        if px < 0:
            return None
        cx, cy = px, py
    cells.reverse()
    return cells


def _simplify_and_pull(cells: Sequence[Tuple[float, float]],
                       p1xy: Tuple[float, float], p2xy: Tuple[float, float],
                       active_edges: Sequence[Tuple[np.ndarray, np.ndarray]]
                       ) -> Optional[Tuple[Tuple[float, float], ...]]:
    pts: List[Tuple[float, float]] = [p1xy]
    for q in cells:
        if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > 1e-6:
            pts.append(q)
    if math.hypot(p2xy[0] - pts[-1][0], p2xy[1] - pts[-1][1]) > 1e-6:
        pts.append(p2xy)
    if len(pts) == 1:
        return (p1xy,)

    visible = _make_visible_checker(active_edges)

    # Remove collinear intermediate grid points.
    out: List[Tuple[float, float]] = [pts[0]]
    for q in pts[1:-1]:
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            ab = (b[0] - a[0], b[1] - a[1])
            bq = (q[0] - b[0], q[1] - b[1])
            if abs(ab[0] * bq[1] - ab[1] * bq[0]) <= 1e-6 * max(
                    1.0, math.hypot(*ab) * math.hypot(*bq)):
                out[-1] = q
                continue
        out.append(q)
    if math.hypot(pts[-1][0] - out[-1][0], pts[-1][1] - out[-1][1]) > 1e-6:
        out.append(pts[-1])

    pulled: List[Tuple[float, float]] = [out[0]]
    i0 = 0
    while i0 < len(out) - 1:
        j0 = len(out) - 1
        while j0 > i0 + 1 and not visible(out[i0], out[j0]):
            j0 -= 1
        pulled.append(out[j0])
        i0 = j0

    # Strictly enforce visibility of every output edge against the exact
    # inflated footprints of the active buildings.  The buffered raster makes
    # the raw grid path visible; string pulling only replaces edges by visible
    # shortcuts.
    for candidate in (pulled, out):
        if all(visible(a, b) for a, b in zip(candidate[:-1], candidate[1:])):
            return tuple(candidate)
    return None


def layered_path_candidates(oracle: Any, p1xy: Tuple[float, float],
                            p2xy: Tuple[float, float], *,
                            pad: float = 80.0,
                            res_max: float = 10.0,
                            max_layers: Optional[int] = None,
                            use_raster: bool = True,
                            tangent: bool = False,
                            tangent_max_caps: Optional[int] = None,
                            ) -> List[Dict[str, Any]]:
    """Build height-layered horizontal candidate paths for an arc.

    Returns a list of ``{"cap": float|None, "path": tuple[(x,y),...],
    "active": tuple[int,...]}`` dictionaries.  ``cap=None`` is the direct
    segment.  Caps are critical roof-clearance heights of local buildings;
    buildings covering either endpoint are excluded from the blocking raster
    (lifted-endpoint convention) while remaining in the exact clearance
    profile.
    """
    p1xy = (float(p1xy[0]), float(p1xy[1]))
    p2xy = (float(p2xy[0]), float(p2xy[1]))
    direct = (p1xy, p2xy)
    d_xy = math.hypot(p2xy[0] - p1xy[0], p2xy[1] - p1xy[1])
    out: List[Dict[str, Any]] = [{"cap": None, "path": direct, "active": ()}]
    if d_xy <= 1e-9 or not use_raster:
        return out
    local = local_building_indices(oracle, p1xy, p2xy, pad=pad)
    if not local:
        return out
    host = _endpoint_hosts(oracle, p1xy, p2xy, local)
    nonhost = [idx for idx in local if idx not in host]
    seen: Set[Tuple[Tuple[float, float], ...]] = set()
    # Host-exit detour candidates (only in the tangent-augmented HLCO-TG
    # mode): a path that leaves an endpoint-covering inflated footprint at a
    # boundary vertex and proceeds to the other endpoint can descend earlier
    # than the straight overflight.  Every candidate is priced and validated
    # by the exact clearance profile and solid-prism checks in the planner.
    if tangent and host:
        npts_tot = 0
        for idx in sorted(host):
            poly = oracle._infl_poly(int(idx))
            coords = list(poly.exterior.coords)
            if len(coords) >= 2 and coords[0] == coords[-1]:
                coords = coords[:-1]
            if not coords:
                continue
            stride = max(1, len(coords) // 64)
            for qx, qy in coords[::stride]:
                qpt = (float(qx), float(qy))
                if (abs(qpt[0] - p1xy[0]) < 1e-6 and
                        abs(qpt[1] - p1xy[1]) < 1e-6) or \
                   (abs(qpt[0] - p2xy[0]) < 1e-6 and
                        abs(qpt[1] - p2xy[1]) < 1e-6):
                    continue
                path = (p1xy, qpt, p2xy)
                key = tuple((round(x, 3), round(y, 3)) for x, y in path)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"cap": None, "path": path, "active": (),
                            "host_detour": True})
                npts_tot += 1
    if not nonhost:
        return out
    # If the straight segment enters no non-host inflated footprint at all,
    # the direct horizontal path is shortest and no layer search is needed.
    from . import physics as _M
    crosses = False
    for idx in nonhost:
        wins = _M._seg_poly_t_windows(p1xy, p2xy, oracle._infl_poly(int(idx)))
        if wins:
            crosses = True
            break
    if not crosses:
        return out
    # Grid bounding box: endpoints and local inflated footprints plus margin.
    xsb = [p1xy[0], p2xy[0]]
    ysb = [p1xy[1], p2xy[1]]
    for idx in local:
        b = oracle._infl_poly(int(idx)).bounds
        xsb.extend((float(b[0]), float(b[2])))
        ysb.extend((float(b[1]), float(b[3])))
    m = 20.0
    minx, maxx = min(xsb) - m, max(xsb) + m
    miny, maxy = min(ysb) - m, max(ysb) + m
    span = max(maxx - minx, maxy - miny)
    res = max(5.0, min(float(res_max), span / 150.0))
    xs, ys, H = clearance_raster(oracle, local, (minx, maxx, miny, maxy),
                                 res, exclude=host, buffer_pad=0.75 * res)
    # ``cap=0`` is the full lateral-bypass layer (all non-host buildings are
    # blocked); the remaining caps are critical roof-clearance heights.
    caps = [0.0] + sorted({round(float(oracle.b[idx]["h"]) + float(oracle.h_safe), 6)
                          for idx in nonhost})
    if max_layers is not None and max_layers >= 0:
        # Optional explicit cap count: keep all levels when within budget,
        # otherwise retain the lowest and evenly spaced critical levels.
        k = int(max_layers)
        if k == 0:
            return out
        if len(caps) > k + 1:
            idxs = sorted({0, len(caps) - 1}
                          | {int(round(j * (len(caps) - 1) / max(1, k)))
                             for j in range(k + 1)})
            caps = [caps[i] for i in idxs]
    edges_cache = {idx: _poly_edges(oracle._infl_poly(int(idx))) for idx in nonhost}
    tan_used = 0
    for cap in caps:
        active = tuple(idx for idx in nonhost
                       if float(oracle.b[idx]["h"]) + float(oracle.h_safe)
                       > cap + 1e-9)
        allowed = H <= cap + 1e-9
        active_edges = [edges_cache[idx] for idx in active]
        cells = _grid_astar(xs, ys, allowed, p1xy, p2xy, res,
                            active_edges=active_edges)
        raster_ok = False
        if cells is not None:
            path = _simplify_and_pull(cells, p1xy, p2xy, active_edges)
            if path is not None:
                raster_ok = True
                key = tuple((round(x, 3), round(y, 3)) for x, y in path)
                if key not in seen:
                    seen.add(key)
                    out.append({"cap": float(cap), "path": path,
                                "active": active})
        can_tan = tangent and active and (
            tangent_max_caps is None or tan_used < int(tangent_max_caps))
        # Only call the continuous visibility graph when the raster found a
        # layer path (so the layer is geometrically passable) or when the
        # active union is small enough to be cheap; otherwise a failed raster
        # layer would trigger an expensive full-union visibility graph.
        if can_tan and (raster_ok or len(active) <= 40):
            tan_used += 1
            # Continuous visibility-graph geodesic outside the active inflated
            # footprints; captures narrow passages the buffered raster closes.
            td, tpath = oracle.compute_bypass_tangent(
                p1xy, p2xy, return_path=True, active_ids=active)
            if math.isfinite(td) and tpath and len(tpath) >= 2:
                tp = tuple((float(x), float(y)) for x, y in tpath)
                key = tuple((round(x, 3), round(y, 3)) for x, y in tp)
                if key not in seen:
                    seen.add(key)
                    out.append({"cap": float(cap), "path": tp,
                                "active": active})
    return out


__all__ = ["clearance_raster", "layered_path_candidates",
           "local_building_indices"]
