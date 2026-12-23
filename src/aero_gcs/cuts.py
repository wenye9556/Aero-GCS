# -*- coding: utf-8 -*-
"""Obstacle-aware entry-arc rounded capacity cuts for Aero-GCS.

The master problem is a set-partitioning formulation over energy-feasible
routes.  For a non-empty customer subset ``S`` and a route ``r``, let
``entry_S(r)`` be the number of arcs of ``r`` that enter ``S`` from outside
``S`` (the depot is outside ``S``).  Since a feasible route starts and ends at
the depot outside ``S``, ``entry_S(r) >= 1`` whenever ``r`` visits ``S``, and
the total payload delivered by ``r`` inside ``S`` is at most ``Q_max``.
Summing the route coverage equalities over ``i in S`` gives the integer-valid
rounded capacity inequality

    sum_r entry_S(r) * lambda_r >= ceil(d(S) / Q_max),    d(S) = sum_{i in S} q_i.

The inequality is arc-additive: its coefficient for a route is the sum of
0/1 arc indicators over arcs entering ``S``.  Therefore a dual multiplier
alpha_S >= 0 enters pricing as a load-independent arc adjustment on arcs
entering ``S``, preserving load monotonicity, floor-anchor admissibility, and
the energy-resource semantics of all pricing kernels.

An optional obstacle-aware energy capacity bound uses the same structure:
for every customer ``j`` define a certified lower bound ``w_j`` (in Joules)
on the energy contribution of any route arc entering ``j`` at the minimum
pre-release load ``q_j``.  Monotonicity of the online-planner arc cost in
payload implies that any feasible route ``r`` satisfies
sum_{j in r} w_j <= energy(r) <= E_usable.  Hence

    sum_r entry_S(r) * lambda_r >= ceil(sum_{j in S} w_j / E_usable)

is also integer-valid.  Taking the maximum of the payload and energy right
hand sides yields the obstacle-aware strengthened entry-arc inequality.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class EntryCut:
    """An entry-arc rounded capacity inequality over a customer subset."""

    mask: int
    beta: int
    coeff_cache: Dict[Tuple[int, ...], int] = field(
        default_factory=dict, repr=False, compare=False)

    def coeff(self, route: Sequence[int]) -> int:
        key = tuple(int(x) for x in route)
        val = self.coeff_cache.get(key)
        if val is None:
            val = entry_count(key, self.mask)
            self.coeff_cache[key] = val
        return val


def entry_count(route: Sequence[int], mask: int) -> int:
    """Number of arcs entering ``S(mask)`` from outside, depot included."""
    cnt = 0
    prev = 0
    prev_in = False
    for v in route[1:]:
        v_in = v != 0 and ((mask >> (int(v) - 1)) & 1) != 0
        if v_in and not prev_in:
            cnt += 1
        prev_in = v_in
        prev = v
    return cnt


def mask_members(mask: int, N: int) -> List[int]:
    return [h for h in range(1, N + 1) if (mask >> (h - 1)) & 1]


def _mask_bool(mask: int, N: int) -> np.ndarray:
    arr = np.zeros(N + 1, dtype=bool)
    for h in mask_members(mask, N):
        arr[h] = True
    return arr


def route_penalty(route: Sequence[int], adj: Optional[np.ndarray]) -> float:
    """Sum of arc-level cut penalties along a route (Joules)."""
    if adj is None:
        return 0.0
    tot = 0.0
    for u, v in zip(route[:-1], route[1:]):
        tot += float(adj[int(u), int(v)])
    return tot


def build_entry_adj(cuts: Sequence[EntryCut], alphas: Sequence[float],
                    N: int) -> Optional[np.ndarray]:
    """Build the source-first (N+1, N+1) arc-penalty matrix."""
    if not cuts or alphas is None or len(alphas) == 0:
        return None
    adj = np.zeros((N + 1, N + 1), dtype=np.float64)
    any_pos = False
    for cut, a in zip(cuts, alphas):
        a = float(a)
        if a <= 0.0:
            continue
        any_pos = True
        in_s = _mask_bool(cut.mask, N)
        out = ~in_s
        adj[np.ix_(out, in_s)] += a
    return adj if any_pos else None


def add_sri_surrogate_adj(adj: Optional[np.ndarray], sris: Sequence[int],
                          sri_pen: Sequence[float], N: int
                          ) -> Tuple[Optional[np.ndarray], float]:
    """Conservative robust surrogate for SRI-3 rows (<= 1).

    For each triple S with marginal y_S <= 0 let p_S = -y_S >= 0.  For a
    route with k = |r cap S| in {0,1,2,3}:
        floor(k/2) >= k/2 - 1/2.
    Hence the exact cut-augmented reduced cost satisfies
        rc_exact = rc_free + p_S * floor(k/2)
                 >= rc_free + p_S * (k/2 - 1/2).
    Encode +p_S/2 per visit to S as a negative arc adjustment on arcs entering
    members of S and return the total additive constant shift Sigma p_S/2
    (to be added to sigma).  The resulting pricing objective is a guaranteed
    lower bound on the exact cut-augmented reduced cost.
    """
    shift = 0.0
    if not sris or sri_pen is None or len(sri_pen) == 0:
        return adj, shift
    out = None if adj is None else adj.copy()
    for S_bits, pen in zip(sris, sri_pen):
        pen = float(pen)
        if pen >= -1e-12:
            continue
        half = -0.5 * pen
        if out is None:
            out = np.zeros((N + 1, N + 1), dtype=np.float64)
        for h in range(1, N + 1):
            if (int(S_bits) >> (h - 1)) & 1:
                out[:, h] -= half
        shift += half
    return out, shift


def compute_energy_weights(costs) -> Tuple[np.ndarray, float]:
    """Per-customer energy lower bounds and the empty return-arc bound.

    For each customer ``j``, ``w_j`` is the minimum over all possible
    predecessors ``u`` of the generated folded arc charge at the minimum
    pre-release load ``q_j`` (flight plus arrival hover at ``j``).  ``delta``
    is the minimum generated charge of an empty return arc ``v -> 0`` over all
    customers ``v``.  The generated cost table is monotone in payload and, in
    lazy mode, is an admissible lower-bound table; therefore every route arc
    entering ``j`` at any feasible pre-release load has true model energy at
    least ``w_j``, and the return arc has energy at least ``delta``.
    """
    N = costs.N
    dem = costs.demands_g
    w = np.zeros(N + 1, dtype=np.float64)
    for j in range(1, N + 1):
        qj = int(dem[j])
        best = math.inf
        for u in range(0, N + 1):
            if u == j:
                continue
            val = float(costs.cost(u, j, qj))
            if val < best:
                best = val
        w[j] = max(0.0, best) if math.isfinite(best) else 0.0
    delta = min(float(costs.cost(v, 0, 0)) for v in range(1, N + 1))         if N >= 1 else 0.0
    return w, max(0.0, delta)


def cut_beta(mask: int, demands_g: np.ndarray, q_cap_g: int,
             weights: Optional[np.ndarray] = None,
             e_usable_j: Optional[float] = None,
             delta_j: float = 0.0) -> int:
    """Integer right-hand side ``max(payload, energy)`` for subset ``mask``."""
    N = len(demands_g) - 1
    members = mask_members(mask, N)
    if not members:
        return 0
    d_g = int(sum(int(demands_g[j]) for j in members))
    b_pay = (d_g + int(q_cap_g) - 1) // int(q_cap_g) if d_g > 0 else 0
    b_en = 0
    if weights is not None and e_usable_j is not None:
        denom = float(e_usable_j) - float(delta_j)
        if denom > 0.0:
            w_sum = float(sum(float(weights[j]) for j in members))
            # Conservative floating-point margin: weights are deterministic
            # table lookups; subtract a tiny per-customer margin before ceil.
            w_sum = max(0.0, w_sum - 1.0e-3 * len(members))
            b_en = int(math.ceil(w_sum / denom)) if w_sum > 0 else 0
    return max(b_pay, b_en)


class _Dinic:
    """Small directed max-flow (float capacities) for parametric cut seeding."""

    def __init__(self, n: int):
        self.n = n
        self.g: List[List[List[float]]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: float) -> None:
        if cap <= 0.0:
            return
        self.g[u].append([v, len(self.g[v]), float(cap)])
        self.g[v].append([u, len(self.g[u]) - 1, 0.0])

    def max_flow(self, s: int, t: int) -> float:
        flow = 0.0
        n = self.n
        while True:
            level = [-1] * n
            level[s] = 0
            q = [s]
            for u in q:
                for v, rev, cap in self.g[u]:
                    if cap > 1e-12 and level[v] < 0:
                        level[v] = level[u] + 1
                        q.append(v)
            if level[t] < 0:
                break
            it = [0] * n
            def dfs(u: int, f: float) -> float:
                if u == t:
                    return f
                while it[u] < len(self.g[u]):
                    edge = self.g[u][it[u]]
                    v, rev, cap = edge
                    if cap > 1e-12 and level[v] == level[u] + 1:
                        ret = dfs(v, min(f, cap))
                        if ret > 1e-12:
                            edge[2] -= ret
                            self.g[v][rev][2] += ret
                            return ret
                    it[u] += 1
                return 0.0
            while True:
                pushed = dfs(s, float("inf"))
                if pushed <= 1e-12:
                    break
                flow += pushed
        return flow

    def reachable(self, s: int) -> List[bool]:
        seen = [False] * self.n
        seen[s] = True
        q = [s]
        for u in q:
            for v, rev, cap in self.g[u]:
                if cap > 1e-12 and not seen[v]:
                    seen[v] = True
                    q.append(v)
        return seen


def _param_mincut_masks(X: np.ndarray, weights: np.ndarray, N: int,
                        active_count: int, n_mu: int = 28) -> List[int]:
    """Parametric s-t min-cut seeds for cuts x^+(S) - mu*w(S)."""
    w = np.asarray(weights, dtype=float)
    tot = float(w[1:].sum())
    if tot <= 1e-9:
        return []
    # source = N+1, sink = 0 (depot); customer i corresponds to node i.
    src = N + 1
    mu_max = 4.0 * (float(active_count) + 2.0) / tot
    mus = list(np.linspace(0.0, mu_max, int(n_mu)))
    mus += list(np.geomspace(max(1e-9, mu_max * 1e-4), mu_max, int(n_mu // 2)))
    out: List[int] = []
    seen = set()
    for mu in mus:
        if mu <= 0.0:
            continue
        din = _Dinic(N + 2)
        for i in range(1, N + 1):
            din.add_edge(src, i, float(mu) * float(w[i]))
        for i in range(1, N + 1):
            for j in range(0, N + 1):
                if i != j and X[i, j] > 1e-10:
                    din.add_edge(i, j, float(X[i, j]))
        din.max_flow(src, 0)
        reach = din.reachable(src)
        mask = 0
        for i in range(1, N + 1):
            if reach[i]:
                mask |= 1 << (i - 1)
        if mask and mask not in seen:
            seen.add(mask)
            out.append(mask)
    return out


def separate_entry_cuts(
    costs,
    cols: Sequence[dict],
    lam: np.ndarray,
    q_cap_g: int,
    e_usable_j: float,
    weights: Optional[np.ndarray],
    existing_masks: Iterable[int],
    max_cuts: int = 4,
    min_violation: float = 1.0e-5,
    max_size: int = 40,
    delta_j: float = 0.0,
) -> List[EntryCut]:
    """Deterministic heuristic separation of violated entry-arc cuts.

    Candidate subsets are seeded by (i) obstacle-aware nearest-neighbour
    prefixes under the planner's mid-load arc-cost matrix and (ii) unions of
    active route masks.  A small local add/remove search then improves the
    most violated candidates.  Every returned cut is globally valid by the
    proof in the module docstring regardless of how its subset was found.
    """
    N = costs.N
    if N <= 1:
        return []
    existing = set(int(x) for x in existing_masks)
    candidates: Dict[int, Tuple[float, int]] = {}

    # Fractional arc flow x[u,v] = sum_r lambda_r * 1[(u,v) in r].
    X = np.zeros((N + 1, N + 1), dtype=np.float64)
    active_routes: List[Tuple[Tuple[int, ...], float]] = []
    for j, col in enumerate(cols):
        w = float(lam[j]) if j < len(lam) else 0.0
        if w <= 1.0e-7:
            continue
        route = tuple(int(x) for x in col["route"])
        active_routes.append((route, w))
        for u, v in zip(route[:-1], route[1:]):
            X[u, v] += w

    dem = costs.demands_g
    # Evaluate a candidate mask incrementally from its member list.
    def eval_mask(mask: int) -> Tuple[float, int]:
        idx = mask_members(mask, N)
        if not idx:
            return -math.inf, 0
        inside = np.zeros(N + 1, dtype=bool)
        inside[idx] = True
        lhs = float(X[np.ix_(~inside, inside)].sum())
        beta = cut_beta(mask, dem, q_cap_g, weights, e_usable_j, delta_j)
        return beta - lhs, beta

    def register(mask: int) -> None:
        if mask in existing:
            return
        viol, beta = eval_mask(mask)
        if beta >= 2 and viol > min_violation:
            prev = candidates.get(mask)
            if prev is None or viol > prev[0]:
                candidates[mask] = (viol, beta)

    # 1) Obstacle-aware nearest-neighbour prefixes (mid-load symmetric cost).
    mid = costs.M[:, :, costs.M.shape[2] // 2]
    sym = mid + mid.T
    max_k = min(N, int(max_size))
    for i in range(1, N + 1):
        order = [j for j in np.argsort(sym[i, 1:]) + 1
                 if j != i and j <= N]
        mask = 0
        idx_old: List[int] = []
        lhs = 0.0
        for k, j in enumerate(order[:max_k], start=1):
            # Incremental entry-flow update when adding j to the subset.
            if idx_old:
                col_out = float(X[:, j].sum() - X[idx_old, j].sum())
                row_old = float(X[j, idx_old].sum())
            else:
                col_out = float(X[:, j].sum())
                row_old = 0.0
            lhs += col_out - row_old
            mask |= 1 << (j - 1)
            idx_old.append(j)
            if k >= 2 and mask not in existing:
                beta = cut_beta(mask, dem, q_cap_g, weights, e_usable_j, delta_j)
                if beta >= 2 and beta - lhs > min_violation:
                    prev = candidates.get(mask)
                    if prev is None or beta - lhs > prev[0]:
                        candidates[mask] = (beta - lhs, beta)

    # 2) Parametric min-cut seeds for additive payload and energy weights.
    if active_routes:
        n_act = len(active_routes)
        for wt in [dem.astype(float)] + (
                [weights] if weights is not None else []):
            for mask in _param_mincut_masks(X, wt, N, n_act):
                register(mask)

    # 3) Unions of pairs of active routes.
    n_act = len(active_routes)
    for a in range(n_act):
        ma = 0
        for u in active_routes[a][0][1:-1]:
            ma |= 1 << (u - 1)
        for b in range(a + 1, n_act):
            mb = ma
            for u in active_routes[b][0][1:-1]:
                mb |= 1 << (u - 1)
            register(mb)

    # 3) Local add/remove improvement of the best few candidates.
    def improve(mask: int) -> int:
        idx = set(mask_members(mask, N))
        cur_mask = mask
        inside = np.zeros(N + 1, dtype=bool)
        inside[list(idx)] = True
        lhs = float(X[np.ix_(~inside, inside)].sum())
        beta = cut_beta(cur_mask, dem, q_cap_g, weights, e_usable_j, delta_j)
        best_score = beta - lhs
        for _ in range(12):
            best_move = None
            # add one customer
            for j in range(1, N + 1):
                if j in idx:
                    continue
                d_mask = cur_mask | (1 << (j - 1))
                idx_list = sorted(idx)
                if idx_list:
                    col_out = float(X[:, j].sum() - X[idx_list, j].sum())
                    row_old = float(X[j, idx_list].sum())
                else:
                    col_out = float(X[:, j].sum())
                    row_old = 0.0
                lhs2 = lhs + col_out - row_old
                beta2 = cut_beta(d_mask, dem, q_cap_g, weights, e_usable_j, delta_j)
                sc = beta2 - lhs2
                if sc > best_score + 1.0e-9:
                    best_score, best_move = sc, ("add", j, lhs2, beta2)
            # remove one customer
            idx_list = sorted(idx)
            for j in idx_list:
                if len(idx_list) <= 1:
                    break
                rest = [x for x in idx_list if x != j]
                d_mask = cur_mask & ~(1 << (j - 1))
                # Entries into S\{j}: old entries minus entries into j from
                # outside old S plus X[j] -> (S\{j}) now entering from outside.
                col_out = float(X[:, j].sum() - X[rest, j].sum())
                row_rest = float(X[j, rest].sum())
                # Since j moves outside, arcs j->v (v in rest) become entries.
                # Arc u->j (u outside old S) also become entries into rest?
                # Use direct evaluation to avoid sign mistakes.
                inside2 = np.zeros(N + 1, dtype=bool)
                inside2[rest] = True
                lhs2 = float(X[np.ix_(~inside2, inside2)].sum())
                beta2 = cut_beta(d_mask, dem, q_cap_g, weights, e_usable_j, delta_j)
                sc = beta2 - lhs2
                if sc > best_score + 1.0e-9:
                    best_score, best_move = sc, ("remove", j, lhs2, beta2)
            if best_move is None:
                break
            kind, j, lhs, beta = best_move
            if kind == "add":
                idx.add(j)
            else:
                idx.remove(j)
            cur_mask = 0
            for x in idx:
                cur_mask |= 1 << (x - 1)
        return cur_mask

    seeds = sorted(candidates.items(), key=lambda kv: -kv[1][0])[:6]
    for mask, _ in seeds:
        register(improve(mask))

    ranked = sorted(candidates.items(), key=lambda kv: (-kv[1][0], kv[1][1], kv[0]))
    out: List[EntryCut] = []
    for mask, (_viol, beta) in ranked:
        if any(c.mask == mask for c in out):
            continue
        out.append(EntryCut(mask=int(mask), beta=int(beta)))
        if len(out) >= int(max_cuts):
            break
    return out


__all__ = [
    "EntryCut",
    "entry_count",
    "mask_members",
    "route_penalty",
    "build_entry_adj",
    "add_sri_surrogate_adj",
    "compute_energy_weights",
    "cut_beta",
    "separate_entry_cuts",
]
