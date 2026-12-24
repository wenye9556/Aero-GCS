# -*- coding: utf-8 -*-
"""Online arc-energy oracle (no offline precomputed trajectory tensor).

The oracle computes obstacle-clearance trajectories, branch selection and
payload-dependent BEMT energy at query time from the static city geometry and
physics model.  Static obstacle geometry caches inside TangentOracle3D are used
only to avoid repeating polygon operations; no arc energy/trajectory table is
persisted or loaded.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import physics as M
from .constants import ENV_CONSTANTS

Q_MAX_KG = float(ENV_CONSTANTS["Q_max"])

Q_STEPS = 21


def _clean_buildings(data: dict) -> List[dict]:
    blds = list(data.get("buildings", []))
    for b in data.get("skybridges", []):
        blds.append({"id": b.get("id"), "polygon": b.get("polygon"),
                     "z_max": b.get("z_max")})
    return blds


class OnlineArcOracle:
    """On-demand 3D obstacle-aware arc energy evaluator.

    Parameters
    ----------
    customers : list of dicts, index 0 = depot
    buildings : list of building dicts (polygon/z_max or vertices/height)
    use_optimal_speed : use variational energy-optimal speed profile
    """

    def __init__(self, customers: Sequence[dict], buildings: Sequence[dict],
                 use_optimal_speed: bool = True, h_safe: float = 5.0,
                 safety_margin_2d: float = 1.0,
                 planner_mode: str = "height_layers",
                 planner_kwargs: Optional[dict] = None):
        self.customers = list(customers)
        self.n = len(self.customers)
        self.pos = [tuple(c["pos"]) for c in self.customers]
        self.svc = [float(c.get("service_time_s", 0.0)) for c in self.customers]
        self.dem = np.zeros(self.n, dtype=np.int64)
        for c in self.customers:
            self.dem[int(c["id"])] = int(round(c.get("demand_kg", 0.0) * 1000.0))
        self.use_optimal_speed = bool(use_optimal_speed)
        self.planner_mode = str(planner_mode)
        if self.planner_mode not in ("legacy", "visibility_height",
                                     "height_layers"):
            raise ValueError(f"unknown planner_mode={planner_mode!r}")
        self.oracle = M.TangentOracle3D(list(buildings), h_safe=h_safe,
                                        safety_margin_2d=safety_margin_2d)
        self._energy_cache: Dict[Tuple[int, int, float], float] = {}
        self._branch_cache: Dict[Tuple[int, int, float], Tuple[str, float, float]] = {}
        self._traj_cache: Dict[Tuple[int, int, float], object] = {}
        self._arc_calls = 0
        self._geom_calls = 0
        self._planner = None
        if self.planner_mode in ("visibility_height", "height_layers"):
            from .trajectory import VisibilityHeightPlanner
            if planner_kwargs is None:
                kw = (dict(profile_mode="lp", candidate_mode="height_layers",
                           lp_top_k=0, n_segments=60)
                      if self.planner_mode == "height_layers"
                      else dict(profile_mode="fast", max_layers=1,
                                n_segments=40))
            else:
                kw = dict(planner_kwargs)
            self._planner = VisibilityHeightPlanner(self.oracle, **kw)
            self.planner_kwargs = kw
        else:
            self.planner_kwargs = None

    def evaluate_trajectory(self, i: int, j: int, qkg: float):
        """Return an explicit :class:`TrajectoryResult` for ``(i, j, qkg)``.

        In ``legacy`` mode a lightweight wrapper around the three-branch
        evaluator is returned (no continuous-height profile).  In
        ``visibility_height`` mode the online visibility/height-layer planner
        synthesizes and validates an explicit 3D trajectory.
        """
        from .trajectory import TrajectoryResult
        key = (int(i), int(j), self._qkey(qkg))
        hit = self._traj_cache.get(key)
        if hit is not None:
            return hit
        if i == j:
            res = TrajectoryResult(
                branch="direct", cost_ub=0.0, cost_lb=0.0,
                path_xy=(tuple(self.pos[i][:2]),), profile=None,
                polyline_3d=(), clearance_margin=0.0, feasible=True,
                stats={"zero_length": True})
            self._traj_cache[key] = res
            return res
        if self.planner_mode in ("visibility_height", "height_layers") and self._planner is not None:
            res = self._planner.plan(self.pos[i], self.pos[j], float(qkg),
                                     cache_key=(int(i), int(j)))
        else:
            branch, lb, ub = self.oracle.evaluate_3d_arc_branches(
                self.pos[i], self.pos[j], float(qkg),
                use_optimal_speed=self.use_optimal_speed)
            res = TrajectoryResult(
                branch=branch, cost_ub=float(ub), cost_lb=float(lb),
                path_xy=(tuple(self.pos[i][:2]), tuple(self.pos[j][:2])),
                profile=None, polyline_3d=(), clearance_margin=float("nan"),
                feasible=True, stats={"legacy_scalar": True})
        self._traj_cache[key] = res
        return res

    # ------------------------------------------------------------------
    def _qkey(self, qkg: float):
        # cache by continuous payload (rounded to 0.001 g for stable keys)
        return round(float(qkg), 9)

    def evaluate_flight(self, i: int, j: int, qkg: float) -> Tuple[str, float, float]:
        """Return (branch, certified_lb, flight_ub) for payload qkg (kg)."""
        key = (int(i), int(j), self._qkey(qkg))
        hit = self._branch_cache.get(key)
        if hit is not None:
            return hit
        if i == j:
            res = ("direct", 0.0, 0.0)
        else:
            traj = self.evaluate_trajectory(i, j, qkg)
            res = (traj.branch, float(traj.cost_lb), float(traj.cost_ub))
        self._branch_cache[key] = res
        self._arc_calls += 1
        return res

    def arc_energy_q(self, i: int, j: int, qkg: float) -> float:
        """Arc energy (J) at continuous payload qkg, including pre-release hover."""
        if i == j:
            return 0.0
        key = (int(i), int(j), self._qkey(qkg))
        hit = self._energy_cache.get(key)
        if hit is not None:
            return hit
        qkg = max(0.0, min(float(Q_MAX_KG), float(qkg)))
        _, _, ub = self.evaluate_flight(i, j, qkg)
        if j != 0:
            W = ENV_CONSTANTS["W_min"] + qkg * ENV_CONSTANTS["g"]
            ub += M.compute_bemt_power(0.0, 0.0, W) * self.svc[j]
        self._energy_cache[key] = float(ub)
        return float(ub)

    def arc_energy(self, i: int, j: int, load_g: int) -> float:
        """Arc energy (J) for an integer gram load."""
        return self.arc_energy_q(i, j, float(load_g) / 1000.0)

    def arc_lower_bound(self, i: int, j: int, load_g: int) -> float:
        """Certified arc-energy lower bound (flight + hover lower bound)."""
        if i == j:
            return 0.0
        qkg = max(0.0, min(float(Q_MAX_KG), float(load_g) / 1000.0))
        p1, p2 = self.pos[i], self.pos[j]
        d_xy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        dz = p2[2] - p1[2]
        W = ENV_CONSTANTS["W_min"] + qkg * ENV_CONSTANTS["g"]
        lb = M._planes_arc_lb(d_xy, dz, min(W, float(ENV_CONSTANTS["W_max"])))
        if j != 0:
            lb += M.hover_slice_lower_bound(W) * self.svc[j]
        return float(lb)

    # ------------------------------------------------------------------
    def route_cost(self, route: Sequence[int]) -> float:
        """Exact online cost of route [0, i1, ..., im, 0]."""
        load = 0
        for v in route[1:-1]:
            load += int(self.dem[int(v)])
        tot = 0.0
        for t in range(len(route) - 1):
            u, v = int(route[t]), int(route[t + 1])
            tot += self.arc_energy(u, v, load)
            if v != 0:
                load -= int(self.dem[v])
        return float(tot)

    def replay_route(self, route: Sequence[int],
                     include_trajectory: bool = False) -> dict:
        """Detailed online replay with branch and hover breakdown."""
        load = 0
        for v in route[1:-1]:
            load += int(self.dem[int(v)])
        legs = []
        flight = {"direct": 0.0, "overtop": 0.0, "bypass": 0.0}
        hover = 0.0
        for t in range(len(route) - 1):
            u, v = int(route[t]), int(route[t + 1])
            # 镜像 arc_energy 的容量钳制: 超容量载荷在成本通道被钳到 Q_max,
            # 回放通道保持一致 (超容量路由本就被分区断言拒绝, 此处仅保证
            # 诊断一致性并避免越出认证功率域 [20,30] N)。
            qkg = max(0.0, min(float(Q_MAX_KG), load / 1000.0))
            traj = self.evaluate_trajectory(u, v, qkg)
            branch, lb, ub = traj.branch, float(traj.cost_lb), float(traj.cost_ub)
            hov = 0.0
            if v != 0:
                W = ENV_CONSTANTS["W_min"] + qkg * ENV_CONSTANTS["g"]
                hov = M.compute_bemt_power(0.0, 0.0, W) * self.svc[v]
            flight[branch] = flight.get(branch, 0.0) + ub
            hover += hov
            leg = {"u": u, "v": v, "load_g": int(load), "branch": branch,
                   "flight_J": float(ub), "hover_J": float(hov),
                   "lb_J": float(lb),
                   "feasible": bool(traj.feasible),
                   "clearance_margin_m": float(traj.clearance_margin)
                   if math.isfinite(float(traj.clearance_margin)) else None,
                   "n_path_waypoints": len(traj.path_xy)}
            if include_trajectory:
                leg["raw_branch"] = traj.stats.get("raw_branch", branch)
                leg["polyline_3d"] = [[round(float(x), 3), round(float(y), 3),
                                       round(float(z), 3)]
                                      for x, y, z in traj.polyline_3d]
            legs.append(leg)
            if v != 0:
                load -= int(self.dem[v])
        total = sum(flight.values()) + hover
        return {"sequence": [int(x) for x in route], "legs": legs,
                "flight_J": {k: float(v) for k, v in flight.items()},
                "hover_J": float(hover), "total_J": float(total)}

    def route_lower_bound(self, route: Sequence[int]) -> float:
        load = 0
        for v in route[1:-1]:
            load += int(self.dem[int(v)])
        tot = 0.0
        for t in range(len(route) - 1):
            u, v = int(route[t]), int(route[t + 1])
            tot += self.arc_lower_bound(u, v, load)
            if v != 0:
                load -= int(self.dem[v])
        return float(tot)

    # ------------------------------------------------------------------
    def grid_row(self, i: int, q_grid: np.ndarray) -> np.ndarray:
        """One row of the cost grid: shape (n, len(q_grid))."""
        out = np.zeros((self.n, len(q_grid)), dtype=np.float64)
        for j in range(self.n):
            if j == i:
                continue
            for qi, qkg in enumerate(q_grid):
                out[j, qi] = self.arc_energy_q(i, j, float(qkg))
        return out

    def build_cost_grid(self, q_steps: int = Q_STEPS,
                        processes: Optional[int] = None,
                        planner_kwargs: Optional[dict] = None) -> np.ndarray:
        """Build an in-memory (n, n, q_steps) cost grid from the online oracle.

        This is *not* a persisted/precomputed tensor: every entry is evaluated
        from geometry + physics at solver start, optionally in parallel.
        """
        q_grid = np.linspace(0.0, float(Q_MAX_KG), int(q_steps))
        n = self.n
        if processes is None:
            envp = int(os.environ.get("AERO_GRID_PROCS", "0") or 0)
            processes = envp if envp > 0 else min(16, max(1, (os.cpu_count() or 1) - 2))
        if processes <= 1:
            T = np.zeros((n, n, len(q_grid)), dtype=np.float64)
            for i in range(n):
                T[i] = self.grid_row(i, q_grid)
            return T
        # parallel rows (each worker owns one TangentOracle3D geometry cache)
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        pkwargs = self.planner_kwargs if planner_kwargs is None else planner_kwargs
        payload = (self.customers, self._buildings_raw, self.use_optimal_speed,
                   self.oracle.h_safe, self.oracle.safety_margin_2d, q_grid,
                   self.planner_mode, pkwargs)
        with ctx.Pool(processes=min(processes, n),
                      initializer=_grid_worker_init, initargs=payload) as pool:
            # chunksize=1 balances heterogeneous row costs (dense central
            # corridors vs. short rows) without changing any computed row.
            rows = pool.map(_grid_worker_row, list(range(n)), chunksize=1)
        return np.stack(rows, axis=0)

    @property
    def _buildings_raw(self) -> List[dict]:
        # reconstruct building dicts expected by TangentOracle3D
        return [{"id": b["id"], "polygon": b["poly"], "z_max": b["h"]}
                for b in self.oracle.b]


# -------------------------- multiprocessing helpers ------------------------
_G_ORACLE: Optional[OnlineArcOracle] = None
_G_QGRID: Optional[np.ndarray] = None
_G_WARM_KNOTS: Optional[np.ndarray] = None


def _grid_worker_init(customers, buildings, use_optimal_speed, h_safe,
                      safety_margin_2d, q_grid, planner_mode="visibility_height",
                      planner_kwargs=None):
    global _G_ORACLE, _G_QGRID
    _G_ORACLE = OnlineArcOracle(customers, buildings, use_optimal_speed=use_optimal_speed,
                                h_safe=h_safe, safety_margin_2d=safety_margin_2d,
                                planner_mode=planner_mode,
                                planner_kwargs=planner_kwargs)
    _G_QGRID = q_grid


def _grid_worker_row(i):
    global _G_ORACLE, _G_QGRID
    assert _G_ORACLE is not None and _G_QGRID is not None
    return _G_ORACLE.grid_row(i, _G_QGRID)


def buildings_from_data(data: dict) -> List[dict]:
    return _clean_buildings(data)


def build_obstacle_lower_bound_grid(customers: Sequence[dict], data: dict,
                                    q_steps: int = Q_STEPS) -> np.ndarray:
    """Obstacle-cut certified lower-bound grid valid for all continuous trajectories.

    For every arc and payload anchor, the flight lower bound is the
    obstacle-disjunctive and height-threshold branch LP bound
    (``TangentOracle3D.obstacle_branch_lb``) using the W-adaptive
    interval-certified branch envelope and inner footprints contained in the
    true Euclidean d_safe offset; the arrival hover term is the same certified
    hover-slice lower bound as in the path-independent grid.  Values are
    guaranteed pointwise admissible; they are additionally made nondecreasing
    in payload by cumulative maximum for the engine grid.
    """
    n = len(customers)
    pos = [tuple(c["pos"]) for c in customers]
    svc = [float(c.get("service_time_s", 0.0)) for c in customers]
    q_grid = np.linspace(0.0, float(Q_MAX_KG), int(q_steps))
    T = np.zeros((n, n, len(q_grid)), dtype=np.float64)
    orc = M.TangentOracle3D(_clean_buildings(data))
    w_max = float(ENV_CONSTANTS["W_max"])
    g = float(ENV_CONSTANTS["g"])
    w_min = float(ENV_CONSTANTS["W_min"])
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p1, p2 = pos[i], pos[j]
            for qi, qkg in enumerate(q_grid):
                W = min(w_max, w_min + qkg * g)
                e = float(orc.obstacle_branch_lb(p1, p2, W))
                if j != 0:
                    e += float(M.hover_slice_lower_bound(W)) * svc[j]
                T[i, j, qi] = max(0.0, e)
            T[i, j, :] = np.maximum.accumulate(T[i, j, :])
    return T


def build_online_tensor(customers: Sequence[dict], data: dict,
                        q_steps: int = Q_STEPS,
                        processes: Optional[int] = None,
                        use_optimal_speed: bool = True,
                        planner_mode: str = "height_layers",
                        planner_kwargs: Optional[dict] = None) -> np.ndarray:
    """Convenience function: build in-memory cost grid from instance dict.

    ``'height_layers'`` (default) evaluates the critical-height layered
    planner with exact PAVA continuous-height profiles (all candidates);
    ``'visibility_height'`` retains the earlier fast/L1 visibility planner and
    ``planner_mode='legacy'`` reproduces the historical three-branch evaluator
    for ablation comparisons.
    """
    blds = _clean_buildings(data)
    orc = OnlineArcOracle(customers, blds, use_optimal_speed=use_optimal_speed,
                          planner_mode=planner_mode,
                          planner_kwargs=planner_kwargs)
    return orc.build_cost_grid(q_steps=q_steps, processes=processes,
                               planner_kwargs=planner_kwargs)


def _warm_lb_worker_init(customers, buildings, use_optimal_speed, h_safe,
                         safety_margin_2d, planner_mode, planner_kwargs,
                         q_knots):
    global _G_ORACLE, _G_WARM_KNOTS
    _G_ORACLE = OnlineArcOracle(customers, buildings,
                                use_optimal_speed=use_optimal_speed,
                                h_safe=h_safe,
                                safety_margin_2d=safety_margin_2d,
                                planner_mode=planner_mode,
                                planner_kwargs=planner_kwargs)
    _G_WARM_KNOTS = q_knots


def _warm_lb_worker_row(i):
    global _G_ORACLE, _G_WARM_KNOTS
    orc = _G_ORACLE
    knots = _G_WARM_KNOTS
    n = orc.n
    out = np.zeros((n, len(knots)), dtype=np.float64)
    paths_row = {}
    planner = getattr(orc, "_planner", None)
    for j in range(n):
        if j == i:
            continue
        if planner is not None:
            # Static geometry candidate cache (no energy values returned yet).
            if getattr(planner, "candidate_mode", "legacy") == "height_layers":
                paths_row[j] = planner._layered_candidates(
                    orc.pos[i], orc.pos[j], cache_key=(i, j))
            else:
                planner._candidate_paths(
                    orc.pos[i], orc.pos[j], cache_key=(i, j))
        for k, qkg in enumerate(knots):
            W = ENV_CONSTANTS["W_min"] + float(qkg) * ENV_CONSTANTS["g"]
            e = orc.arc_energy_q(i, j, float(qkg))
            if j != 0:
                e -= M.compute_bemt_power(0.0, 0.0, W) * orc.svc[j]
            out[j, k] = e
    return out, paths_row


def build_online_lower_bound_tensor(customers: Sequence[dict], data: dict,
                                    q_steps: int = Q_STEPS,
                                    q_knots: int = 5,
                                    processes: Optional[int] = None,
                                    planner_mode: str = "height_layers",
                                    planner_kwargs: Optional[dict] = None,
                                    return_path_cache: bool = False):
    """Build a valid 21-anchor lower-bound grid from a coarse online warm query.

    At solve start the online trajectory oracle is evaluated at a small number
    of payload knots (default 5) for each ordered pair.  The resulting flight
    energies at the lower knot plus the exact destination hover energy at each
    of the 21 grid anchors form an admissible lower-bound table: payload
    monotonicity of flight energy and the exact hover formula guarantee
    ``LB(u,v,q) <= c_model(u,v,q)`` at every anchor.  This is a coarse
    bound-channel cache, not a stored trajectory/energy tensor; exact arc
    costs for columns, incumbents and battery gates are still queried lazily
    by :class:`OracleArcCosts`.
    """
    if planner_kwargs is None and planner_mode == "height_layers":
        planner_kwargs = dict(profile_mode="lp", candidate_mode="height_layers",
                              lp_top_k=0, n_segments=60)
    elif planner_kwargs is None:
        planner_kwargs = dict(profile_mode="fast", max_layers=1,
                              n_segments=40)
    blds = _clean_buildings(data)
    n = len(customers)
    qmax = float(Q_MAX_KG)
    knots = np.linspace(0.0, qmax, int(q_knots))
    if processes is None:
        processes = min(16, max(1, (os.cpu_count() or 1) - 2))
    path_cache: Dict[Tuple[int, int], List] = {}
    if processes <= 1:
        orc = OnlineArcOracle(customers, blds, use_optimal_speed=True,
                              planner_mode=planner_mode,
                              planner_kwargs=planner_kwargs)
        rows = []
        planner = getattr(orc, "_planner", None)
        for i in range(n):
            row = np.zeros((n, len(knots)))
            for j in range(n):
                if j == i:
                    continue
                if planner is not None:
                    if getattr(planner, "candidate_mode", "legacy") == "height_layers":
                        path_cache[(i, j)] = planner._layered_candidates(
                            orc.pos[i], orc.pos[j], cache_key=(i, j))
                    else:
                        path_cache[(i, j)] = planner._candidate_paths(
                            orc.pos[i], orc.pos[j], cache_key=(i, j))
                for k, qkg in enumerate(knots):
                    W = ENV_CONSTANTS["W_min"] + float(qkg) * ENV_CONSTANTS["g"]
                    e = orc.arc_energy_q(i, j, float(qkg))
                    if j != 0:
                        e -= M.compute_bemt_power(0.0, 0.0, W) * orc.svc[j]
                    row[j, k] = e
            rows.append(row)
        F = np.stack(rows, axis=0)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        payload = (list(customers), blds, True, 5.0, 1.0,
                   planner_mode, dict(planner_kwargs), knots)
        with ctx.Pool(processes=min(processes, n),
                      initializer=_warm_lb_worker_init,
                      initargs=payload) as pool:
            results = pool.map(_warm_lb_worker_row, list(range(n)))
        rows = [r[0] for r in results]
        for i, (_row, paths_row) in enumerate(results):
            for j, paths in paths_row.items():
                path_cache[(i, j)] = paths
        F = np.stack(rows, axis=0)  # flight energy at knots, shape (n,n,K)
    # Convert to 21-anchor lower-bound grid with exact hover at each anchor.
    svc = [0.0] * n
    for c in customers:
        svc[int(c["id"])] = float(c.get("service_time_s", 0.0))
    anchors = np.linspace(0.0, qmax, int(q_steps))
    # Monotone envelope on knots (guard numerical noise).
    F = np.maximum.accumulate(F, axis=2)
    idx = np.floor(np.arange(int(q_steps)) * (len(knots) - 1)
                   / max(1, int(q_steps) - 1)).astype(int)
    idx = np.clip(idx, 0, len(knots) - 1)
    T = np.zeros((n, n, int(q_steps)), dtype=np.float64)
    for k, qkg in enumerate(anchors):
        W = ENV_CONSTANTS["W_min"] + float(qkg) * ENV_CONSTANTS["g"]
        hover = np.zeros(n)
        for j in range(1, n):
            hover[j] = M.compute_bemt_power(0.0, 0.0, W) * svc[j]
        T[:, :, k] = F[:, :, idx[k]] + hover[None, :]
    for i in range(n):
        T[i, i, :] = 0.0
    if return_path_cache:
        return T, path_cache
    return T


def build_planar_tensor(customers: Sequence[dict], q_steps: int = Q_STEPS) -> np.ndarray:
    """2D planar reference cost grid *with identical hover accounting*.

    c_ij(q) = optimal level-flight energy over horizontal Euclidean distance
              + pre-release hover at destination j (same as 3D tensor).

    The level-flight specific-energy rate is evaluated once vectorially on the
    same speed grid used by ``physics.optimal_profile_energy`` (4..15 m/s,
    step 0.05), avoiding O(N^2 * q * n_vh) Python loops.
    """
    n = len(customers)
    pos = [tuple(c["pos"]) for c in customers]
    svc = [float(c.get("service_time_s", 0.0)) for c in customers]
    q_grid = np.linspace(0.0, float(Q_MAX_KG), int(q_steps))
    vh = np.arange(4.0, 15.0 + 1e-9, 0.05)
    rate = np.zeros(len(q_grid), dtype=np.float64)
    hover_pow = np.zeros(len(q_grid), dtype=np.float64)
    for qi, qkg in enumerate(q_grid):
        W = ENV_CONSTANTS["W_min"] + qkg * ENV_CONSTANTS["g"]
        P = M.gong_power_vec(vh, np.zeros_like(vh), W)
        rate[qi] = float(np.min(P / vh))
        hover_pow[qi] = M.compute_bemt_power(0.0, 0.0, W)
    T = np.zeros((n, n, len(q_grid)), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = math.hypot(pos[j][0] - pos[i][0], pos[j][1] - pos[i][1])
            T[i, j, :] = d * rate
            if j != 0:
                T[i, j, :] += hover_pow * svc[j]
    return T


def build_lower_bound_grid(customers: Sequence[dict], q_steps: int = Q_STEPS) -> np.ndarray:
    """Path-independent certified lower-bound cost grid (J).

    Uses the W-adaptive interval-certified branch envelope lower bound
    depending only on (horizontal Euclidean distance, net altitude change, W)
    plus the certified hover-energy lower bound.  Valid for arbitrary
    continuous trajectories; provided as a separate guarantee layer.
    """
    n = len(customers)
    pos = [tuple(c["pos"]) for c in customers]
    svc = [float(c.get("service_time_s", 0.0)) for c in customers]
    q_grid = np.linspace(0.0, float(Q_MAX_KG), int(q_steps))
    T = np.zeros((n, n, len(q_grid)), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p1, p2 = pos[i], pos[j]
            d_xy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            dz = p2[2] - p1[2]
            for qi, qkg in enumerate(q_grid):
                W = ENV_CONSTANTS["W_min"] + qkg * ENV_CONSTANTS["g"]
                e = M.universal_arc_lb_base(
                    d_xy, dz, min(W, float(ENV_CONSTANTS["W_max"])))
                if j != 0:
                    e += M.hover_slice_lower_bound(W) * svc[j]
                T[i, j, qi] = e
    return T
