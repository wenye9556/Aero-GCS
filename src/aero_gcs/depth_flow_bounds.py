# -*- coding: utf-8 -*-
"""Certified depth-flow lower bounds for large continuous-path instances.

The module combines three ingredients that are all valid for arbitrary
continuous three-dimensional trajectories in the model class:

1. A certified arc lower-bound tensor ``T[i, j, k]`` at payload anchors
   ``anchors_g[k]`` (grams).  Each entry is a certified CVB+ lower bound on
   the arc energy including destination pre-release hover service.
2. An affine floor underestimator of the nondecreasing payload-floor table.
   For an arc interval ``[q_lo, q_hi]`` the line ``a + b f`` satisfies
   ``a, b >= 0`` and ``a + b f <= floor_T(i, j, f)`` throughout the interval,
   so it is a valid lower bound on the certified arc energy for every
   integer-route payload.
3. A depth-indexed arc-flow relaxation with ordered payload flow and an exact
   rounded-capacity cut closure.  Every feasible route-set dispatch maps to a
   feasible integer point with cost no larger than the certified route cost;
   therefore the LP optimum, including the valid cuts, is a valid global
   lower bound on the continuous-path optimum.  No heuristic or planner cost
   is used in the lower bound.

The production entry point is :class:`OnlineDepthFlowCertificate`.  It uses
the same ordered-payload depth-flow LP and affine-floor construction, but
every anchor value is generated on demand from the closed-form W-adaptive
analytic branch envelope (physics only; no trajectory or obstacle table is
precomputed).  Only queried ``(i, j, payload-anchor)`` entries are memoized;
optional CVB+ support refinement uses the lazy geometry oracle.  The legacy
``solve_depth_flow_bound`` helper is retained for compatibility with archived
research scripts.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .constants import ENV_CONSTANTS
from . import physics as M
from .certified_bounds import certified_arc_lb, split_branch_lp
from dataclasses import dataclass, field

Q_MAX_G = float(round(float(ENV_CONSTANTS["Q_max"]) * 1000.0))
Q_G = Q_MAX_G
Q_STEPS = 41

# Certified payload-slope constants (J per N of gross weight per second).
# A3(a) proves dP/dW >= (3/2) k_bl sqrt(20) > 10.04 W/N for every admissible
# (v_h, v_z) and W >= 20 N, so 10.0 is a conservative certified lower bound
# on the flight-power slope.  Hover power is k_sum W^{3/2} with
# k_sum = 2.2829406, whose derivative at W >= 20 N is at least
# 1.5*k_sum*sqrt(20) > 15.31 W/N; 15.0 is a conservative certified bound.
LAM_FL = 10.0
LAM_HOV = 15.0


def floor_index(q: float, anchors: np.ndarray) -> int:
    """Index of the largest anchor not exceeding ``q`` (clamped to the top)."""
    q = float(q)
    anchors = np.asarray(anchors, dtype=float)
    m = len(anchors) - 1
    if q >= float(anchors[-1]) - 1e-9:
        return m
    k = int(np.searchsorted(anchors, q, side="right") - 1)
    return min(max(k, 0), m)


def best_affine_floor(Trow: np.ndarray, qlo: float, qhi: float,
                      anchors: np.ndarray, mode: str = "area"
                      ) -> Tuple[float, float]:
    """Best affine ``a + b f <= floor_T(f)`` on ``[qlo, qhi]`` with a,b >= 0.

    ``floor_T`` is the lower-anchor fill of the certified tensor row.  The
    returned coefficients satisfy ``a >= 0`` and ``b >= 0``; the maximum-area
    choice is used by default so that the LP objective is a tight affine
    underestimator over the admissible load interval.
    """
    anchors = np.asarray(anchors, dtype=float)
    Trow = np.asarray(Trow, dtype=float)
    m = len(anchors) - 1
    if len(Trow) != len(anchors):
        raise ValueError("Trow/anchor length mismatch")
    if len(anchors) < 2 or np.any(np.diff(anchors) <= 0.0):
        raise ValueError("anchors must be strictly increasing")
    qlo = float(qlo)
    qhi = float(qhi)
    if qlo < float(anchors[0]) - 1e-9:
        raise ValueError("qlo lies below the first certified anchor")
    if qhi <= qlo + 1e-9:
        k = floor_index(qlo, anchors)
        return float(max(0.0, Trow[k])), 0.0
    k_lo = floor_index(qlo, anchors)
    k_hi = floor_index(qhi, anchors)
    pts: List[Tuple[float, float]] = []
    for k in range(k_lo, min(k_hi, m - 1) + 1):
        right = min(float(anchors[k + 1]), qhi)
        if right > qlo + 1e-12:
            pts.append((right, float(max(0.0, Trow[k]))))
    # If qhi extends beyond the top anchor (tolerance/truncated grid), extend
    # the floor table constantly at the top certified value; monotonicity of
    # the true arc charge makes this a valid lower bound for all higher loads.
    if qhi > float(anchors[-1]) + 1e-12:
        pts.append((qhi, float(max(0.0, Trow[m]))))
    if not pts:
        k = floor_index(qhi, anchors)
        return float(max(0.0, Trow[k])), 0.0
    pts.sort()
    uniq: List[Tuple[float, float]] = []
    for e, v in pts:
        if uniq and abs(e - uniq[-1][0]) <= 1e-12:
            if v < uniq[-1][1]:
                uniq[-1] = (e, v)
        else:
            uniq.append((e, v))
    hull: List[Tuple[float, float]] = []
    for p in uniq:
        while len(hull) >= 2:
            e1, v1 = hull[-2]
            e2, v2 = hull[-1]
            if (v2 - v1) * (p[0] - e2) >= (p[1] - v2) * (e2 - e1):
                hull.pop()
            else:
                break
        hull.append(p)
    cands = {0.0}
    for i in range(len(hull) - 1):
        e1, v1 = hull[i]
        e2, v2 = hull[i + 1]
        if e2 - e1 > 1e-12 and v2 > v1:
            cands.add((v2 - v1) / (e2 - e1))
    pos = [e for e, _ in hull if e > 1e-12]
    bmax = min(v / e for e, v in hull if e > 1e-12) if pos else 0.0
    cands.add(bmax)
    best: Optional[Tuple[float, float, float]] = None
    w = qhi - qlo
    c2 = 0.5 * (qhi * qhi - qlo * qlo)
    for b in cands:
        if b < -1e-12 or b > bmax + 1e-12:
            continue
        b = max(0.0, b)
        a = min(v - b * e for e, v in hull)
        if a < -1e-9:
            continue
        a = max(0.0, a)
        if mode == "high":
            val = a + b * qhi
        else:
            val = a * w + b * c2
        if best is None or val > best[0] + 1e-12:
            best = (val, a, b)
    if best is None:
        return float(min(v for _, v in hull)), 0.0
    return float(best[1]), float(best[2])


def _prepare(customers: Sequence[Dict[str, Any]], K: int):
    n = len(customers)
    for i, c in enumerate(customers):
        if int(c.get("id", i)) != i:
            raise ValueError("customers must be ordered by id with depot id 0")
    dem = [int(round(float(c.get("demand_kg", 0.0)) * 1000.0))
           for c in customers]
    total_g = float(sum(dem[1:]))
    K_min = max(1, int(math.ceil(total_g / Q_MAX_G - 1e-9)))
    acc = 0
    Lmax = 0
    for x in sorted(dem[1:]):
        if acc + x <= Q_MAX_G:
            acc += x
            Lmax += 1
        else:
            break
    others = []
    for j in range(1, n):
        o = sorted(dem[i] for i in range(1, n) if i != j)
        pre = [0]
        for x in o:
            pre.append(pre[-1] + x)
        others.append(pre)

    def qlow(j: int, t: int) -> int:
        pre = others[j - 1]
        return dem[j] + pre[min(t - 1, len(pre) - 1)]

    def qhigh(j: int, t: int) -> float:
        pre = others[j - 1]
        m = len(pre) - 1
        r = min(t - 1, m)
        val = dem[j] + (pre[m] - pre[m - r] if r > 0 else 0)
        return min(Q_MAX_G, float(val))

    return n, dem, total_g, K_min, Lmax, qlow, qhigh


def _gurobi_model(T: np.ndarray, customers: Sequence[Dict[str, Any]], K: int,
                  anchors: np.ndarray, threads: int, verbose: bool):
    import gurobipy as gp
    from gurobipy import GRB
    n, dem, total_g, K_min, Lmax, qlow, qhigh = _prepare(customers, K)
    if T.shape[0] != n or T.shape[1] != n or T.shape[2] != len(anchors):
        raise ValueError("T shape does not match customers/anchors")
    if len(anchors) < 2 or np.any(np.diff(anchors) <= 0.0):
        raise ValueError("anchors must be strictly increasing")
    if float(anchors[0]) > 1e-9 or float(anchors[-1]) < Q_MAX_G - 1e-6:
        raise ValueError("anchors must span [0, Q_max] in grams")
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = int(threads)
    m.Params.Method = 2          # barrier, with cuts
    m.Params.Crossover = 0
    m.Params.BarConvTol = 1e-9
    m.Params.FeasibilityTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    x: Dict[Tuple[int, int, int], Any] = {}
    f: Dict[Tuple[int, int, int], Any] = {}
    line_cache: Dict[Tuple[int, int, int, float], Tuple[float, float]] = {}
    for i in range(n):
        for j in range(1, n):
            if i == j:
                continue
            for t in range(1, Lmax + 1):
                q = qlow(j, t)
                if q > Q_MAX_G + 1e-9:
                    continue
                qh = qhigh(j, t)
                key = (i, j, q, qh)
                if key not in line_cache:
                    line_cache[key] = best_affine_floor(
                        T[i, j, :], float(q), float(qh), anchors, mode="area")
                a, b = line_cache[key]
                if a < -1e-12 or b < -1e-12:
                    raise RuntimeError("negative affine floor coefficient")
                c = float(a) + (float(T[j, 0, 0]) if t == 1 else 0.0)
                xv = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0,
                              obj=float(c), name=f"x_{i}_{j}_{t}")
                fv = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=float(qh),
                              obj=float(b), name=f"f_{i}_{j}_{t}")
                x[i, j, t] = xv
                f[i, j, t] = fv
                m.addConstr(fv <= float(qh) * xv)
                m.addConstr(fv >= float(q) * xv)
    m.update()
    for j in range(1, n):
        terms = [x[i, j, t] for i in range(n) if i != j
                 for t in range(1, Lmax + 1) if (i, j, t) in x]
        if not terms:
            raise RuntimeError(f"customer {j} has no feasible incoming arc")
        m.addConstr(gp.quicksum(terms) == 1.0)
    for i in range(1, n):
        for t in range(1, Lmax):
            left = [x[i, j, t] for j in range(1, n) if j != i and (i, j, t) in x]
            right = [x[k, i, t + 1] for k in range(n) if k != i
                     and (k, i, t + 1) in x]
            if left or right:
                m.addConstr(gp.quicksum(left) == gp.quicksum(right))
        left = [x[i, j, Lmax] for j in range(1, n) if j != i
                and (i, j, Lmax) in x]
        if left:
            m.addConstr(gp.quicksum(left) == 0.0)
    R = gp.quicksum(x[0, j, t] for j in range(1, n)
                    for t in range(1, Lmax + 1) if (0, j, t) in x)
    m.addConstr(R >= float(K_min))
    m.addConstr(R <= float(K))
    nlev = []
    for t in range(1, Lmax + 1):
        terms = [x[i, j, t] for j in range(1, n) for i in range(n)
                 if i != j and (i, j, t) in x]
        nlev.append(gp.quicksum(terms) if terms else 0.0)
    for t in range(1, Lmax):
        m.addConstr(nlev[t] <= nlev[t - 1])
    m.addConstr(nlev[0] == R)
    for t in range(2, Lmax + 1):
        m.addConstr(nlev[t - 1] <= R)
    depot_terms = [f[0, j, t] for j in range(1, n)
                   for t in range(1, Lmax + 1) if (0, j, t) in f]
    m.addConstr(gp.quicksum(depot_terms) == float(total_g))
    for j in range(1, n):
        for t in range(1, Lmax + 1):
            y = gp.quicksum(x[i, j, t] for i in range(n) if i != j
                            and (i, j, t) in x)
            fin = gp.quicksum(f[i, j, t] for i in range(n) if i != j
                              and (i, j, t) in f)
            if t > 1:
                fout = gp.quicksum(f[j, k, t - 1] for k in range(1, n)
                                   if k != j and (j, k, t - 1) in f)
                m.addConstr(fin - fout == float(dem[j]) * y)
            else:
                m.addConstr(fin == float(dem[j]) * y)
    m.update()
    return {"model": m, "x": x, "f": f, "n": n, "dem": dem, "Lmax": Lmax,
            "K_min": K_min, "K": K, "total_g": total_g}


def _x_values(mod: Dict[str, Any]) -> Dict[Tuple[int, int, int], float]:
    return {k: float(v.X) for k, v in mod["x"].items() if v.X > 1e-9}


def _z_matrix(xvals: Dict[Tuple[int, int, int], float], n: int) -> np.ndarray:
    W = np.zeros((n, n), dtype=float)
    for (i, j, t), v in xvals.items():
        W[i, j] += v
    return W


def _separate_rounded_cuts(z: Dict[Tuple[int, int], float],
                           dem: Sequence[int], n: int, *,
                           max_per_level: int = 3,
                           time_limit: float = 20.0,
                           threads: int = 4) -> Dict[Tuple[int, ...], int]:
    """Binary MILP separation of rounded capacity cuts for a fixed LP point.

    Every returned cut is valid for all integer dispatches.  Time limits and
    the per-level cut cap can only omit violated cuts (weakening the bound).
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except Exception:
        return {}
    W = np.zeros((n, n), dtype=float)
    for (i, j), v in z.items():
        W[i, j] += v
    Kmin = int(math.ceil(sum(dem[1:]) / Q_MAX_G - 1e-9))
    cuts: Dict[Tuple[int, ...], int] = {}
    t0 = time.time()
    for mi in range(1, Kmin + 1):
        if time.time() - t0 > time_limit:
            break
        gm = gp.Model()
        gm.Params.OutputFlag = 0
        gm.Params.Threads = int(max(1, min(threads, 8)))
        gm.Params.TimeLimit = max(1.0, time_limit - (time.time() - t0))
        gm.Params.MIPGap = 0.0
        s = {j: gm.addVar(vtype=GRB.BINARY) for j in range(1, n)}
        obj = gp.quicksum(float(W[0, j]) * s[j] for j in range(1, n))
        for j in range(1, n):
            for i in range(1, n):
                if i != j and W[i, j] != 0.0:
                    obj += float(W[i, j]) * s[j]
        for i in range(1, n):
            for j in range(i + 1, n):
                wij = float(W[i, j] + W[j, i])
                if abs(wij) < 1e-12:
                    continue
                v = gm.addVar(lb=0.0, ub=1.0)
                gm.addConstr(v <= s[i])
                gm.addConstr(v <= s[j])
                gm.addConstr(v >= s[i] + s[j] - 1)
                obj -= wij * v
        gm.setObjective(obj, GRB.MINIMIZE)
        gm.addConstr(gp.quicksum(float(dem[j]) * s[j] for j in range(1, n))
                     >= (mi - 1) * Q_MAX_G + 0.1)
        for _ in range(int(max_per_level)):
            if time.time() - t0 > time_limit:
                break
            gm.optimize()
            if gm.SolCount <= 0:
                break
            S = [j for j in range(1, n) if s[j].X > 0.5]
            if not S:
                break
            Sset = set(S)
            dS = sum(dem[j] for j in S)
            rhs = int(math.ceil(dS / Q_MAX_G - 1e-12))
            zin = sum(v for (i, j), v in z.items()
                      if j in Sset and i not in Sset)
            added = False
            if rhs >= 1 and zin < rhs - 1e-6:
                key = tuple(sorted(S))
                cuts[key] = max(cuts.get(key, 0), rhs)
                added = True
            if not added:
                # Min-z_in solution at this demand level is not violated; no
                # violated cut with this rounding level remains (higher RHS
                # levels are examined in subsequent iterations).
                break
            if len(S) == n - 1:
                break
            # Exclude this exact subset and search for another violation.
            notS = [j for j in range(1, n) if j not in Sset]
            gm.addConstr(gp.quicksum(s[j] for j in S)
                         - gp.quicksum(s[j] for j in notS) <= len(S) - 1)
    return cuts


def _add_cut(mod: Dict[str, Any], S: Sequence[int], rhs: int) -> None:
    import gurobipy as gp
    Sset = set(int(v) for v in S)
    xs = mod["x"]
    n = mod["n"]
    Lmax = mod["Lmax"]
    ent = [xs[i, j, t] for i in range(n) if i not in Sset
           for j in Sset for t in range(1, Lmax + 1) if (i, j, t) in xs]
    if not ent:
        raise RuntimeError("empty rounded cut")
    mod["model"].addConstr(gp.quicksum(ent) >= float(rhs))
    mod["model"].update()


def _solve_scipy_lp(T: np.ndarray, customers: Sequence[Dict[str, Any]], K: int,
                    anchors: np.ndarray, time_limit: float = 600.0):
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    n, dem, total_g, K_min, Lmax, qlow, qhigh = _prepare(customers, K)
    c: List[float] = []
    bounds: List[Tuple[float, float]] = []
    xidx: Dict[Tuple[int, int, int], int] = {}
    fidx: Dict[Tuple[int, int, int], int] = {}
    line_cache: Dict[Tuple[int, int, int, float], Tuple[float, float]] = {}

    def add_var(obj: float, lo: float, hi: float) -> int:
        idx = len(c)
        c.append(float(obj))
        bounds.append((float(lo), float(hi)))
        return idx

    for i in range(n):
        for j in range(1, n):
            if i == j:
                continue
            for t in range(1, Lmax + 1):
                q = qlow(j, t)
                if q > Q_MAX_G + 1e-9:
                    continue
                qh = qhigh(j, t)
                key = (i, j, q, qh)
                if key not in line_cache:
                    line_cache[key] = best_affine_floor(
                        T[i, j, :], float(q), float(qh), anchors, mode="area")
                a, b = line_cache[key]
                c0 = float(a) + (float(T[j, 0, 0]) if t == 1 else 0.0)
                xidx[(i, j, t)] = add_var(c0, 0.0, 1.0)
                fidx[(i, j, t)] = add_var(float(b), 0.0, float(qh))
    nv = len(c)
    re: List[int] = []
    ce: List[int] = []
    ve: List[float] = []
    beq: List[float] = []
    ru: List[int] = []
    cu: List[int] = []
    vu: List[float] = []
    bub: List[float] = []

    def add_row(entries: Sequence[Tuple[int, float]], rhs: float,
                eq: bool = True) -> None:
        if eq:
            r = len(beq)
            for col, val in entries:
                if val != 0.0:
                    re.append(r)
                    ce.append(col)
                    ve.append(float(val))
            beq.append(float(rhs))
        else:
            r = len(bub)
            for col, val in entries:
                if val != 0.0:
                    ru.append(r)
                    cu.append(col)
                    vu.append(float(val))
            bub.append(float(rhs))

    for j in range(1, n):
        ents = [(xidx[(i, j, t)], 1.0) for i in range(n) if i != j
                for t in range(1, Lmax + 1) if (i, j, t) in xidx]
        add_row(ents, 1.0, eq=True)
    for i in range(1, n):
        for t in range(1, Lmax):
            ents = [(xidx[(i, j, t)], 1.0) for j in range(1, n)
                    if j != i and (i, j, t) in xidx]
            ents += [(xidx[(k, i, t + 1)], -1.0) for k in range(n)
                     if k != i and (k, i, t + 1) in xidx]
            if ents:
                add_row(ents, 0.0, eq=True)
        ents = [(xidx[(i, j, Lmax)], 1.0) for j in range(1, n)
                if j != i and (i, j, Lmax) in xidx]
        if ents:
            add_row(ents, 0.0, eq=True)
    ents = [(xidx[(0, j, t)], 1.0) for j in range(1, n)
            for t in range(1, Lmax + 1) if (0, j, t) in xidx]
    add_row([(col, -v) for col, v in ents], -float(K_min), eq=False)
    add_row(ents, float(K), eq=False)
    nlev_entries = []
    for t in range(1, Lmax + 1):
        e = [(xidx[(i, j, t)], 1.0) for j in range(1, n)
             for i in range(n) if i != j and (i, j, t) in xidx]
        nlev_entries.append(e)
    for t in range(1, Lmax):
        add_row(nlev_entries[t] + [(col, -v) for col, v in nlev_entries[t - 1]],
                0.0, eq=False)
    add_row(nlev_entries[0] + [(col, -v) for col, v in ents], 0.0, eq=True)
    for t in range(2, Lmax + 1):
        add_row(nlev_entries[t - 1] + [(col, -v) for col, v in ents],
                0.0, eq=False)
    ents_f = [(fidx[(0, j, t)], 1.0) for j in range(1, n)
              for t in range(1, Lmax + 1) if (0, j, t) in fidx]
    add_row(ents_f, float(total_g), eq=True)
    for (i, j, t), xv in xidx.items():
        fv = fidx[(i, j, t)]
        q = qlow(j, t)
        qh = qhigh(j, t)
        add_row([(fv, 1.0), (xv, -qh)], 0.0, eq=False)
        add_row([(xv, float(q)), (fv, -1.0)], 0.0, eq=False)
    for j in range(1, n):
        for t in range(1, Lmax + 1):
            ents = [(fidx[(i, j, t)], 1.0) for i in range(n) if i != j
                    and (i, j, t) in fidx]
            if t > 1:
                ents += [(fidx[(j, k, t - 1)], -1.0) for k in range(1, n)
                         if k != j and (j, k, t - 1) in fidx]
            ents += [(xidx[(i, j, t)], -float(dem[j])) for i in range(n)
                     if i != j and (i, j, t) in xidx]
            add_row(ents, 0.0, eq=True)
    A_eq = coo_matrix((ve, (re, ce)), shape=(len(beq), nv)).tocsr()
    A_ub = coo_matrix((vu, (ru, cu)), shape=(len(bub), nv)).tocsr()
    res = linprog(np.asarray(c), A_ub=A_ub, b_ub=np.asarray(bub),
                  A_eq=A_eq, b_eq=np.asarray(beq), bounds=bounds,
                  method="highs",
                  options={"time_limit": float(time_limit)})
    return res


def solve_depth_flow_bound(T: np.ndarray,
                           customers: Sequence[Dict[str, Any]],
                           K: int,
                           anchors_g: Optional[Sequence[float]] = None,
                           *,
                           max_rounds: int = 25,
                           max_per_level: int = 3,
                           max_cuts: int = 160,
                           separation_time: float = 30.0,
                           threads: int = 8,
                           time_limit: float = 1200.0,
                           verbose: bool = False,
                           use_cuts: bool = True,
                           return_x: bool = False) -> Dict[str, Any]:
    """Solve the certified depth-flow LP with rounded-capacity cut closure.

    Returns a dictionary containing ``bound_J`` (valid lower bound in Joules),
    cut statistics, solver status and runtimes.  The value is a valid lower
    bound for the unrestricted continuous-path problem under the model's
    pre-release hover convention.
    """
    t_start = time.time()
    n = len(customers)
    if anchors_g is None:
        anchors = np.linspace(0.0, Q_MAX_G, T.shape[2])
    else:
        anchors = np.asarray(anchors_g, dtype=float)
    if T.shape[0] != n or T.shape[1] != n or T.shape[2] != len(anchors):
        raise ValueError("T shape does not match customers/anchors")
    if len(anchors) < 2 or np.any(np.diff(anchors) <= 0.0):
        raise ValueError("anchors must be strictly increasing")
    if float(anchors[0]) > 1e-9 or float(anchors[-1]) < Q_MAX_G - 1e-6:
        raise ValueError("anchors must span [0, Q_max] in grams")
    try:
        import gurobipy as gp  # noqa: F401
        from gurobipy import GRB  # noqa: F401
        has_gurobi = True
    except Exception:
        has_gurobi = False
    if not has_gurobi:
        res = _solve_scipy_lp(T, customers, K, anchors, time_limit=time_limit)
        if res.status != 0 or res.fun is None:
            raise RuntimeError(f"SciPy depth-flow LP failed: {res.message}")
        raw = float(res.fun)
        guard = 1e-7 * max(1.0, abs(raw)) + 1e-5
        n_, dem_, total_g_, K_min_, Lmax_, _ql, _qh = _prepare(customers, K)
        return {"bound_J": raw - guard, "objective_J": raw,
                "base_objective_J": raw - guard,
                "numerical_guard_J": guard,
                "status": int(res.status), "backend": "scipy-highs",
                "cuts": 0, "rounds": 0, "cut_time_s": 0.0,
                "lp_time_s": round(time.time() - t_start, 2),
                "total_s": round(time.time() - t_start, 2),
                "K": int(K), "K_min": int(K_min_), "Lmax": int(Lmax_),
                "Nvars": int(len(res.x)) if res.x is not None else 0,
                "Nconstrs": (int(len(res.eqlin.marginals)) +
                             int(len(res.ineqlin.marginals))
                             if hasattr(res, "eqlin") and hasattr(res, "ineqlin")
                             else None),
                "rounds_log": []}
    mod = _gurobi_model(T, customers, K, anchors, threads=threads,
                        verbose=verbose)
    m = mod["model"]
    cuts: Dict[Tuple[int, ...], int] = {}
    rounds_log = []
    t_lp = 0.0
    t_cut = 0.0
    last_obj = None
    base_obj = None
    last_x = None
    for rd in range(int(max_rounds) + 1):
        if time.time() - t_start > time_limit:
            break
        t0 = time.time()
        m.Params.TimeLimit = max(1.0, time_limit - (time.time() - t_start))
        m.optimize()
        t_lp += time.time() - t0
        if m.Status != 2:
            raise RuntimeError(f"depth-flow LP not optimal: status {m.Status}")
        last_obj = float(m.ObjVal)
        if rd == 0:
            base_obj = float(last_obj)
        xvals = _x_values(mod)
        last_x = xvals
        if not use_cuts or rd >= int(max_rounds) or len(cuts) >= int(max_cuts):
            break
        z: Dict[Tuple[int, int], float] = {}
        for (i, j, t), v in xvals.items():
            z[(i, j)] = z.get((i, j), 0.0) + float(v)
        t1 = time.time()
        candidate = _separate_rounded_cuts(
            z, mod["dem"], mod["n"], max_per_level=max_per_level,
            time_limit=min(separation_time,
                           max(1.0, time_limit - (time.time() - t_start))),
            threads=threads)
        t_cut += time.time() - t1
        newcuts = {s: v for s, v in candidate.items()
                   if s not in cuts or cuts[s] < v}
        added = 0
        for s, v in newcuts.items():
            if len(cuts) >= int(max_cuts):
                break
            cuts[s] = int(v)
            _add_cut(mod, s, int(v))
            added += 1
        rounds_log.append({"round": rd, "objective_J": last_obj,
                           "cuts_total": len(cuts), "cuts_added": added,
                           "lp_s": round(time.time() - t0 - (time.time() - t1), 2),
                           "sep_s": round(time.time() - t1, 2)})
        if verbose:
            print(f"  depth-flow round {rd}: obj={last_obj/1e3:.3f} kJ "
                  f"cuts={len(cuts)} (+{added})", flush=True)
        if added == 0:
            break
    raw_obj = float(last_obj)
    guard = 1e-7 * max(1.0, abs(raw_obj)) + 1e-5
    out = {"bound_J": raw_obj - guard, "objective_J": raw_obj,
           "base_objective_J": (float(base_obj) - guard
                                if base_obj is not None else None),
           "numerical_guard_J": guard,
           "status": 2, "backend": "gurobi-barrier",
           "cuts": int(len(cuts)), "rounds": len(rounds_log),
           "cut_time_s": round(t_cut, 2), "lp_time_s": round(t_lp, 2),
           "total_s": round(time.time() - t_start, 2),
           "K": int(K), "K_min": int(mod["K_min"]), "Lmax": int(mod["Lmax"]),
           "Nvars": int(m.NumVars), "Nconstrs": int(m.NumConstrs),
           "rounds_log": rounds_log,
           "cut_sets": [[list(s), int(v)] for s, v in cuts.items()]}
    if return_x:
        out["x_vals"] = {f"{i},{j},{t}": float(v)
                         for (i, j, t), v in last_x.items()}
    return out





# ===========================================================================
# Strict-online ordered depth-flow certificate
# ===========================================================================
class LazyArcLowerBounds:
    """On-demand admissible arc lower-bound oracle (physics-only base).

    ``get(i,j,k)`` evaluates the W-adaptive certified branch envelope at the
    payload anchor ``q_k``; for ``j != 0`` it adds the certified destination
    hover lower bound.  Values are cached only for keys actually requested.
    ``refine_cvb_key`` optionally raises an entry with the lazy CVB+ bound.
    """

    def __init__(self, customers: Sequence[dict], q_steps: int = Q_STEPS,
                 cvb_max_buildings: int = 2, cvb_corridor_pad: float = 40.0,
                 cvb_pad: float = 60.0):
        self.customers = list(customers)
        self.n = len(customers)
        self.pos = [tuple(float(v) for v in c["pos"]) for c in customers]
        self.dem_g = [int(round(float(c.get("demand_kg", 0.0)) * 1000.0))
                      for c in customers]
        self.svc = [float(c.get("service_time_s", 0.0)) for c in customers]
        self.q_steps = int(q_steps)
        self.Q = Q_MAX_G
        self.anchors = np.linspace(0.0, self.Q, self.q_steps)
        self.anchors[-1] = self.Q
        self.cvb_max_buildings = int(cvb_max_buildings)
        self.cvb_corridor_pad = float(cvb_corridor_pad)
        self.cvb_pad = float(cvb_pad)
        self._cache = {}
        self.queries = 0
        self.cache_hits = 0
        self.refine_universal = 0
        self.refine_cvb = 0
        self.refine_attempts = 0
        self.refine_time_s = 0.0
        self._buildings = []
        self._endpoint_v = None
        self._geom_oracle = None

    def attach_buildings(self, buildings) -> None:
        self._buildings = list(buildings)
        self._endpoint_v = None
        self._geom_oracle = None

    def _get_oracle(self):
        if self._geom_oracle is None:
            from .physics import TangentOracle3D
            self._geom_oracle = TangentOracle3D(list(self._buildings))
            self._geom_oracle._ensure_raw_geom()
        return self._geom_oracle

    def _endpoint_offsets(self):
        """Lazy mandatory terminal vertical offsets at queried endpoints.

        Only point-to-raw-footprint clearance-window queries are performed for
        the n customer endpoints (no obstacle grid or all-pairs table).  The
        offset is the conservative A4/C2 quantity V_i = max(0, H_b - z_i) over
        buildings whose raw footprint lies within d_safe - 1e-4 of the point.
        """
        if self._endpoint_v is not None:
            return self._endpoint_v
        if not self._buildings:
            self._endpoint_v = [0.0] * self.n
            return self._endpoint_v
        from shapely.geometry import Point
        oracle = self._get_oracle()
        d_safe = float(oracle.safety_margin_2d)
        h_safe = float(oracle.h_safe)
        out = []
        for c in self.customers:
            p = c["pos"]
            pt = Point(float(p[0]), float(p[1]))
            v = 0.0
            for idx, raw in enumerate(oracle._raw_polys):
                if raw.distance(pt) < d_safe - 1e-4:
                    H = float(oracle.b[idx]["h"]) + h_safe
                    if H - float(p[2]) > v:
                        v = max(0.0, H - float(p[2]))
            out.append(float(v))
        self._endpoint_v = out
        return out

    def _w(self, k: int) -> float:
        q = float(self.anchors[int(k)]) / 1000.0
        return min(float(ENV_CONSTANTS["W_max"]),
                   float(ENV_CONSTANTS["W_min"])
                   + q * float(ENV_CONSTANTS["g"]))

    def payload_tilt(self, i: int, j: int) -> float:
        """Certified lower slope (J per gram of payload) of an arc charge.

        For any admissible trajectory, total flight time is at least
        max(d_xy/15, max(dz,0)/6, max(-dz,0)/3), and dE/dW is at least
        LAM_FL (watts per newton) plus LAM_HOV times the destination service
        dwell.  Multiplying by dW/dq = g/1000 gives the slope used to tilt the
        floor anchor on each cell [q_k, q_{k+1}].
        """
        p1, p2 = self.pos[int(i)], self.pos[int(j)]
        dxy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        dz = p2[2] - p1[2]
        t_min = max(dxy / 15.0,
                    (dz / 6.0 if dz > 0.0 else 0.0) +
                    (-dz / 3.0 if dz < 0.0 else 0.0))
        slope = LAM_FL * t_min
        if int(j) != 0:
            slope += LAM_HOV * self.svc[int(j)]
        return float(ENV_CONSTANTS["g"]) * slope / 1000.0

    def _static_value(self, i: int, j: int, k: int) -> float:
        p1, p2 = self.pos[i], self.pos[j]
        d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        dz = p2[2] - p1[2]
        W = self._w(k)
        Wq = M._BRANCH_ENVELOPE.quantize_down(W)
        val = float(M.universal_arc_lb_base(d, dz, Wq))
        V = self._endpoint_offsets()
        # Mandatory terminal verticals from endpoint clearance windows (A4/C2).
        if V[i] > 0.0 or V[j] > 0.0:
            sval = float(split_branch_lp(d, dz, Wq, 0.0, 0.0, V[i], V[j]))
            if math.isfinite(sval) and sval > val:
                val = sval
        if j != 0:
            val += float(M.hover_slice_lower_bound(W)) * self.svc[j]
        return max(0.0, val)

    def get(self, i: int, j: int, k: int) -> float:
        key = (int(i), int(j), int(k))
        hit = self._cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        val = self._static_value(*key)
        self._cache[key] = val
        self.queries += 1
        return val

    def _set(self, key, val: float) -> bool:
        old = self._cache.get(key)
        if old is None:
            self._cache[key] = float(val)
        elif float(val) > old + 1e-12:
            self._cache[key] = float(val)
        else:
            return False
        return True

    def enforce_prefix(self, i: int, j: int) -> bool:
        """Raise floor anchors to be nondecreasing in k (valid by
        monotonicity in payload: a bound at q_k is valid for all q >= q_k)."""
        i = int(i); j = int(j)
        vals = [float(self.get(i, j, k)) for k in range(self.q_steps)]
        changed = False
        for k in range(1, self.q_steps):
            if vals[k] < vals[k - 1]:
                vals[k] = vals[k - 1]
                changed = True
        if changed:
            for k, v in enumerate(vals):
                self._cache[(i, j, k)] = float(v)
        return changed

    def refine_universal_key(self, i: int, j: int, k: int) -> bool:
        key = (int(i), int(j), int(k))
        val = self._static_value(*key)
        changed = self._set(key, val)
        if changed:
            self.refine_universal += 1
        return changed

    def refine_cvb_key(self, oracle, i: int, j: int, k: int) -> bool:
        i, j, k = int(i), int(j), int(k)
        W = self._w(k)
        Wq = M._BRANCH_ENVELOPE.quantize_down(W)
        self.refine_attempts += 1
        t0 = time.time()
        val = float(certified_arc_lb(
            oracle, self.pos[i], self.pos[j], Wq,
            max_buildings=self.cvb_max_buildings,
            corridor_pad=self.cvb_corridor_pad,
            pad=self.cvb_pad, use_old=False))
        if j != 0:
            val += float(M.hover_slice_lower_bound(W)) * self.svc[j]
        val = max(0.0, val)
        self.refine_time_s += time.time() - t0
        changed = self._set((i, j, k), val)
        if changed:
            self.refine_cvb += 1
        return changed


def best_affine_floor_lazy(bounds: LazyArcLowerBounds, i: int, j: int,
                           qlo: float, qhi: float,
                           mode: str = "area"):
    anchors = np.asarray(bounds.anchors, dtype=float)
    m = len(anchors) - 1
    qlo = float(qlo); qhi = float(qhi)
    if qlo < -1e-9:
        raise ValueError("qlo below zero")
    tilt = float(bounds.payload_tilt(int(i), int(j)))

    def cell_value(k: int, q: float) -> float:
        base = float(max(0.0, bounds.get(int(i), int(j), int(k))))
        return max(0.0, base + tilt * max(0.0, float(q) - float(anchors[int(k)])))

    if qhi <= qlo + 1e-9:
        k = floor_index(qlo, anchors)
        return float(cell_value(k, qlo)), 0.0
    k_lo = floor_index(qlo, anchors)
    k_hi = floor_index(min(qhi, float(anchors[-1])), anchors)
    pts = []
    for k in range(k_lo, min(k_hi, m - 1) + 1):
        left = max(qlo, float(anchors[k]))
        right = min(qhi, float(anchors[k + 1]))
        if right > left + 1e-12:
            pts.append((left, cell_value(k, left)))
            pts.append((right, cell_value(k, right)))
        elif right > qlo + 1e-12:
            pts.append((right, cell_value(k, right)))
    if qhi >= float(anchors[-1]) - 1e-12:
        pts.append((float(anchors[-1]),
                    float(max(0.0, bounds.get(int(i), int(j), m)))))
    if qhi > float(anchors[-1]) + 1e-12:
        pts.append((qhi, cell_value(m, qhi)))
    if not pts:
        k = floor_index(qhi, anchors)
        return float(cell_value(k, qhi)), 0.0
    pts.sort()
    uniq = []
    for e, v in pts:
        if uniq and abs(e - uniq[-1][0]) <= 1e-12:
            if v < uniq[-1][1]:
                uniq[-1] = (e, v)
        else:
            uniq.append((e, v))
    hull = []
    for p in uniq:
        while len(hull) >= 2:
            e1, v1 = hull[-2]; e2, v2 = hull[-1]
            if (v2 - v1) * (p[0] - e2) >= (p[1] - v2) * (e2 - e1):
                hull.pop()
            else:
                break
        hull.append(p)
    cands = {0.0}
    for ii in range(len(hull) - 1):
        e1, v1 = hull[ii]; e2, v2 = hull[ii + 1]
        if e2 - e1 > 1e-12 and v2 > v1:
            cands.add((v2 - v1) / (e2 - e1))
    pos = [e for e, _ in hull if e > 1e-12]
    bmax = min(v / e for e, v in hull if e > 1e-12) if pos else 0.0
    cands.add(bmax)
    best = None
    w = qhi - qlo
    c2 = 0.5 * (qhi * qhi - qlo * qlo)
    for b in cands:
        if b < -1e-12 or b > bmax + 1e-12:
            continue
        b = max(0.0, b)
        a = min(v - b * e for e, v in hull)
        if a < -1e-9:
            continue
        a = max(0.0, a)
        val = (a + b * qhi) if mode == "high" else (a * w + b * c2)
        if best is None or val > best[0] + 1e-12:
            best = (val, a, b)
    if best is None:
        return float(min(v for _, v in hull)), 0.0
    return float(best[1]), float(best[2])


@dataclass
class DepthFlowResult:
    lb_J: float
    lb_safe_J: float
    status: int
    message: str
    num_vars: int
    num_x: int
    num_eq: int
    K: int
    q_steps: int
    lb_rounds: List[float] = field(default_factory=list)
    cuts: List[Tuple[int, int]] = field(default_factory=list)
    support_arcs: int = 0
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def lb_kJ(self) -> float:
        return self.lb_safe_J / 1e3


class OnlineDepthFlowCertificate:
    """Ordered-payload depth-flow certificate with lazy analytic floors."""

    def __init__(self, customers: Sequence[dict], K: int,
                 q_steps: int = 41, max_cuts: int = 120,
                 cut_rounds: int = 12, refine_rounds: int = 1,
                 cvb_budget: int = 0, threads: int = 8,
                 use_cuts: bool = True, max_per_level: int = 3,
                 separation_time: float = 20.0, lp_time_limit: float = 1200.0,
                 w_quant: Optional[float] = None):
        self.customers = list(customers)
        self.K = int(K)
        self.n = len(self.customers)
        self.L = int(q_steps)
        self.max_cuts = int(max_cuts)
        self.cut_rounds = int(cut_rounds)
        self.refine_rounds = int(refine_rounds)
        self.cvb_budget = int(cvb_budget)
        self.threads = int(threads)
        self.use_cuts = bool(use_cuts)
        self.max_per_level = int(max_per_level)
        self.separation_time = float(separation_time)
        self.lp_time_limit = float(lp_time_limit)
        self.w_quant = w_quant
        self.bounds = LazyArcLowerBounds(self.customers, q_steps=self.L)
        self._buildings = []

    def attach_buildings(self, buildings) -> None:
        self._buildings = list(buildings)
        self.bounds.attach_buildings(buildings)

    def _build_model(self):
        import gurobipy as gp
        from gurobipy import GRB
        n, dem, total_g, K_min, Lmax, qlow, qhigh = _prepare(
            self.customers, self.K)
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.Threads = max(1, int(self.threads))
        m.Params.Method = 2
        m.Params.Crossover = 0
        m.Params.BarConvTol = 1e-9
        m.Params.FeasibilityTol = 1e-9
        m.Params.OptimalityTol = 1e-9
        x = {}; f = {}
        line_cache = {}
        for i in range(n):
            for j in range(1, n):
                if i == j:
                    continue
                for t in range(1, Lmax + 1):
                    q = qlow(j, t)
                    if q > Q_MAX_G + 1e-9:
                        continue
                    qh = qhigh(j, t)
                    key = (i, j, t, float(q), float(qh))
                    if key not in line_cache:
                        line_cache[key] = best_affine_floor_lazy(
                            self.bounds, i, j, float(q), float(qh))
                    a, b = line_cache[key]
                    if a < -1e-12 or b < -1e-12:
                        raise RuntimeError("negative affine floor coefficient")
                    c = float(a) + (float(self.bounds.get(j, 0, 0))
                                    if t == 1 else 0.0)
                    xv = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0,
                                  obj=float(c), name=f"x_{i}_{j}_{t}")
                    fv = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0,
                                  ub=float(qh), obj=float(b),
                                  name=f"f_{i}_{j}_{t}")
                    x[i, j, t] = xv
                    f[i, j, t] = fv
                    m.addConstr(fv <= float(qh) * xv)
                    m.addConstr(fv >= float(q) * xv)
        m.update()
        for j in range(1, n):
            terms = [x[i, j, t] for i in range(n) if i != j
                     for t in range(1, Lmax + 1) if (i, j, t) in x]
            if not terms:
                raise RuntimeError(f"customer {j} has no feasible incoming arc")
            m.addConstr(gp.quicksum(terms) == 1.0)
        for i in range(1, n):
            for t in range(1, Lmax):
                left = [x[i, j, t] for j in range(1, n)
                        if j != i and (i, j, t) in x]
                right = [x[k, i, t + 1] for k in range(n) if k != i
                         and (k, i, t + 1) in x]
                if left or right:
                    m.addConstr(gp.quicksum(left) == gp.quicksum(right))
            left = [x[i, j, Lmax] for j in range(1, n)
                    if j != i and (i, j, Lmax) in x]
            if left:
                m.addConstr(gp.quicksum(left) == 0.0)
        R = gp.quicksum(x[0, j, t] for j in range(1, n)
                        for t in range(1, Lmax + 1) if (0, j, t) in x)
        m.addConstr(R >= float(K_min))
        m.addConstr(R <= float(self.K))
        nlev = []
        for t in range(1, Lmax + 1):
            terms = [x[i, j, t] for j in range(1, n) for i in range(n)
                     if i != j and (i, j, t) in x]
            nlev.append(gp.quicksum(terms) if terms else 0.0)
        for t in range(1, Lmax):
            m.addConstr(nlev[t] <= nlev[t - 1])
        m.addConstr(nlev[0] == R)
        for t in range(2, Lmax + 1):
            m.addConstr(nlev[t - 1] <= R)
        depot_terms = [f[0, j, t] for j in range(1, n)
                       for t in range(1, Lmax + 1) if (0, j, t) in f]
        m.addConstr(gp.quicksum(depot_terms) == float(total_g))
        for j in range(1, n):
            for t in range(1, Lmax + 1):
                y = gp.quicksum(x[i, j, t] for i in range(n) if i != j
                                and (i, j, t) in x)
                fin = gp.quicksum(f[i, j, t] for i in range(n) if i != j
                                  and (i, j, t) in f)
                if t > 1:
                    fout = gp.quicksum(f[j, k, t - 1] for k in range(1, n)
                                       if k != j and (j, k, t - 1) in f)
                    m.addConstr(fin - fout == float(dem[j]) * y)
                else:
                    m.addConstr(fin == float(dem[j]) * y)
        m.update()
        return {"model": m, "x": x, "f": f, "n": n, "dem": dem,
                "Lmax": Lmax, "K_min": K_min, "K": self.K,
                "total_g": total_g, "base_constrs": int(m.NumConstrs),
                "base_vars": int(m.NumVars)}

    def solve(self, oracle=None) -> DepthFlowResult:
        t_all = time.time()
        try:
            import gurobipy as gp  # noqa: F401
            from gurobipy import GRB  # noqa: F401
        except Exception as exc:
            return DepthFlowResult(0.0, 0.0, -1,
                                   f"gurobipy unavailable: {exc}",
                                   0, 0, 0, self.K, self.L, [], [], 0,
                                   {"time_s": round(time.time() - t_all, 2)})
        target_wq = float(self.w_quant) if self.w_quant is not None else 0.5
        env = M._BRANCH_ENVELOPE
        if abs(float(env.W_QUANT) - target_wq) > 1e-12:
            env.W_QUANT = target_wq
            env._GLOBAL_CACHE.clear()
            M._LP_CACHE.clear()
            from . import certified_bounds as _CB
            _CB._SPLIT_LP_CACHE.clear()
        n, dem, total_g, K_min, Lmax, qlow, qhigh = _prepare(
            self.customers, self.K)
        anchors = self.bounds.anchors
        q_steps = len(anchors)
        cuts = {}
        rounds = []
        rounds_log = []
        sep_attempts = 0
        refine_log = []
        refined_arcs = set()
        refined_returns = set()
        last_x = {}
        t_lp = 0.0; t_cut = 0.0
        raw_obj = 0.0
        max_outer = max(1, int(self.refine_rounds) + 1)
        for rr in range(max_outer):
            mod = self._build_model()
            m = mod["model"]
            for S, rhs in cuts.items():
                _add_cut(mod, S, int(rhs))
            for rd in range(int(self.cut_rounds) + 1):
                if time.time() - t_all > self.lp_time_limit:
                    break
                t0 = time.time()
                rem = max(1.0, self.lp_time_limit - (time.time() - t_all))
                m.Params.TimeLimit = rem
                m.optimize()
                if m.Status != 2 and m.Status in (12, 13):
                    m.Params.Crossover = 1
                    m.Params.BarConvTol = 1e-8
                    m.Params.Method = 2
                    m.Params.TimeLimit = max(1.0, self.lp_time_limit - (time.time() - t_all))
                    m.optimize()
                    if m.Status != 2:
                        m.Params.Method = 1
                        m.Params.TimeLimit = max(1.0, self.lp_time_limit - (time.time() - t_all))
                        m.optimize()
                t_lp += time.time() - t0
                if m.Status != 2:
                    msg = f"depth-flow LP not optimal: status {m.Status}"
                    return DepthFlowResult(0.0, 0.0, int(m.Status), msg,
                                           int(m.NumVars), len(mod["x"]),
                                           int(mod["base_constrs"]), self.K,
                                           self.L, rounds, list(cuts.items()), 0,
                                           {"time_s": round(time.time() - t_all, 2)})
                obj = float(m.ObjVal)
                raw_obj = obj
                rounds.append(obj)
                xvals = _x_values(mod)
                last_x = xvals
                if (not self.use_cuts or rd >= int(self.cut_rounds)
                        or len(cuts) >= int(self.max_cuts)):
                    rounds_log.append({"round": rd, "phase": rr, "objective_J": obj,
                                       "cuts_total": len(cuts), "cuts_added": 0,
                                       "lp_s": round(time.time() - t0, 2),
                                       "sep_s": 0.0})
                    break
                z = {}
                for (i, j, t), v in xvals.items():
                    z[(i, j)] = z.get((i, j), 0.0) + float(v)
                t1 = time.time()
                sep_attempts += 1
                candidate = _separate_rounded_cuts(
                    z, mod["dem"], mod["n"],
                    max_per_level=self.max_per_level,
                    time_limit=min(self.separation_time,
                                   max(1.0, self.lp_time_limit - (time.time() - t_all))),
                    threads=self.threads)
                t_cut += time.time() - t1
                newcuts = {s: v for s, v in candidate.items()
                           if s not in cuts or cuts[s] < v}
                added = 0
                for s, v in newcuts.items():
                    if len(cuts) >= int(self.max_cuts):
                        break
                    cuts[s] = int(v)
                    _add_cut(mod, s, int(v))
                    added += 1
                rounds_log.append({"round": rd, "phase": rr, "objective_J": obj,
                                   "cuts_total": len(cuts), "cuts_added": added,
                                   "lp_s": round(time.time() - t0 - (time.time() - t1), 2),
                                   "sep_s": round(time.time() - t1, 2)})
                if added == 0:
                    break
            if rr >= int(self.refine_rounds) or self.cvb_budget <= 0:
                break
            geom = self.bounds._get_oracle()
            changed_any = False
            if not refined_returns:
                for j in range(1, n):
                    if self.bounds.refine_cvb_key(geom, j, 0, 0):
                        changed_any = True
                    refined_returns.add(j)
            budget_left = max(0, int(self.cvb_budget) - len(refined_arcs))
            arc_w = {}
            for (i, j, t), xv in last_x.items():
                if xv <= 1e-9:
                    continue
                arc_w[(i, j)] = arc_w.get((i, j), 0.0) + float(xv)
            cands = sorted((a for a in arc_w if a not in refined_arcs),
                           key=lambda a: (-arc_w[a], a))
            chosen = cands[:budget_left] if budget_left > 0 else []
            if not chosen and not changed_any:
                break
            for (i, j) in chosen:
                for k in range(q_steps):
                    if self.bounds.refine_cvb_key(geom, i, j, int(k)):
                        changed_any = True
                if self.bounds.enforce_prefix(i, j):
                    changed_any = True
                refined_arcs.add((i, j))
            refine_log.append({
                "round": rr,
                "n_return_arcs": len(refined_returns),
                "n_arcs": len(chosen),
                "arcs_refined": [[int(i), int(j)] for (i, j) in chosen],
                "cvb_queries_cumulative": self.bounds.refine_cvb,
                "cvb_time_s_cumulative": round(self.bounds.refine_time_s, 2),
            })
            if not changed_any:
                break
        guard = 1e-6 * max(1.0, abs(raw_obj)) + 1.0
        safe = max(0.0, raw_obj - guard)
        support = {(i, j) for (i, j, t), v in last_x.items() if v > 1e-9}
        stats = {
            "time_s": round(time.time() - t_all, 2),
            "lp_solves": len(rounds),
            "arc_queries": self.bounds.queries,
            "cache_hits": self.bounds.cache_hits,
            "universal_refinements": self.bounds.refine_universal,
            "cvb_queries": self.bounds.refine_cvb,
            "cvb_attempts": self.bounds.refine_attempts,
            "cvb_time_s": round(self.bounds.refine_time_s, 2),
            "cvb_arcs_refined": len(refined_arcs),
            "cvb_return_arcs_refined": len(refined_returns),
            "cvb_budget": self.cvb_budget,
            "cut_separation_rounds": sep_attempts,
            "cut_round_cap": self.cut_rounds,
            "refine_rounds": self.refine_rounds,
            "refine_rounds_run": len(refine_log),
            "outward_guard_J": guard,
            "total_support_reads": len(last_x),
            "support_arcs": len(support),
            "lp_time_s": round(t_lp, 2),
            "cut_time_s": round(t_cut, 2),
            "rounds_log": rounds_log,
            "refinement_log": refine_log,
        }
        return DepthFlowResult(safe, safe, 0,
                               "Optimization terminated successfully",
                               int(m.NumVars), len(mod["x"]),
                               int(mod["base_constrs"]), self.K, self.L,
                               rounds, sorted(cuts.items()), len(support), stats)


__all__ = ["LazyArcLowerBounds", "OnlineDepthFlowCertificate", "DepthFlowResult",
           "best_affine_floor_lazy", "best_affine_floor", "floor_index",
           "solve_depth_flow_bound"]
