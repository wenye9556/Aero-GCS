# -*- coding: utf-8 -*-
"""bench_gurobi.py: 紧凑张量 MILP 基准（Gurobi），与 Aero-GCS B&P 对照。

模型（2-index 弧流 + MTZ 载重 + SOS2 分段弧成本 + 能量传播）：
  min  Σ_ij z_ij                                   (z_ij = 弧折叠能耗 ĉ_ij(离站载重))
  s.t. Σ_i x_ij = 1 ∀客户 j;  Σ_j x_ij = 1 ∀客户 i   (度约束)
       K_min ≤ Σ_j x_0j ≤ K                          (机队基数)
       u_j ≤ u_i − d_j + Q(1−x_ij)                   (MTZ 载重)
       u_j + d_j ≤ Q + Q(1−x_0j)                     (depot 出发容量)
       v_ij = x_ij·(离站载重)  (McCormick 精确, x 为 0/1)
       Σ_l λ_ij,l = x_ij; Σ_l g_l λ_ij,l = v_ij      (SOS2 插值, 21 档张量)
       z_ij = Σ_l ĉ_ij(g_l) λ_ij,l
       e_j ≥ e_i + z_ij − 360(1−x_ij); e_i + z_i0 ≤ 360  (电池传播)
成本与电池约束使用与 B&P 完全相同的 SSOT 张量（含到达悬停折叠），单位 kJ。

用法: python scripts/bench_gurobi.py --city sg --nodes 60 --timelimit 500
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from aero_gcs.online import build_online_tensor

GIS = str(ROOT / "data" / "instances")
LOGS = str(ROOT / "results" / "logs")
CITIES = {"sg": "singapore_marinabay", "sz": "shenzhen_futian", "sh": "shanghai_lujiazui"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=CITIES)
    ap.add_argument("--nodes", type=int, default=60)
    ap.add_argument("--timelimit", type=float, default=500.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--fleet", type=int, default=0, help="机队上限覆盖 (0=按公式)")
    ap.add_argument("--ours", default=None, help="我方 LB/UB 来源 json (默认 ablation4_post)")
    a = ap.parse_args()
    city = CITIES[a.city]

    data = json.loads(open(f"{GIS}/{city}_{a.nodes}nodes.json", encoding="utf-8").read())
    cust = data["customers"]
    N = len(cust)                      # 含 depot=0
    T = build_online_tensor(cust, data, q_steps=21) / 1e3   # kJ, online oracle
    dem = [0] + [int(round(c.get("demand_kg", 0.0) * 1000)) for c in cust[1:]]
    Q = 1019
    K = int(np.ceil(sum(dem) / 1000.0 - 1e-9))
    if a.nodes >= 90:
        K += int(np.ceil((a.nodes - 60) / 30.0))
    if a.fleet > 0:
        K = a.fleet
    Kmin = int(np.ceil(sum(dem) / Q - 1e-9))
    L = T.shape[2]
    g = [l * Q / (L - 1) for l in range(L)]   # 载重网格（克）

    m = gp.Model("aero_gcs_compact")
    x, z, v = {}, {}, {}
    lam = {}
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            x[i, j] = m.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}")
            z[i, j] = m.addVar(lb=0.0, ub=float(T[i, j].max()), name=f"z_{i}_{j}")
            v[i, j] = m.addVar(lb=0.0, ub=Q, name=f"v_{i}_{j}")
            lam[i, j] = m.addVars(L, lb=0.0, name=f"lam_{i}_{j}")
    u = m.addVars(N, lb=0,
                  ub=[Q if i else 0 for i in range(N)], name="u")
    e = m.addVars(N, lb=0.0, ub=360.0, name="e")

    for j in range(1, N):
        m.addConstr(gp.quicksum(x[i, j] for i in range(N) if i != j) == 1)
    for i in range(1, N):
        m.addConstr(gp.quicksum(x[i, j] for j in range(N) if j != i) == 1)
    m.addConstr(gp.quicksum(x[0, j] for j in range(1, N)) <= K)
    m.addConstr(gp.quicksum(x[0, j] for j in range(1, N)) >= Kmin)
    for i in range(1, N):
        for j in range(1, N):
            if i != j:
                m.addConstr(u[j] <= u[i] - dem[j] + Q * (1 - x[i, j]))
                # 双边 MTZ: 最小化驱使 u 压到真实离场载重 (服务 i 后剩余),
                # 单边 + u>=d_i 会高估末端弧载重 (小算例交叉验证发现)
                m.addConstr(u[j] >= u[i] - dem[j] - Q * (1 - x[i, j]))
    for j in range(1, N):                      # depot 出发容量: 路线总量 = u_j + d_j ≤ Q
        m.addConstr(u[j] + dem[j] <= Q + Q * (1 - x[0, j]))

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            lams = [lam[i, j][l] for l in range(L)]
            # v_ij = x_ij · (载重参数): x=1 时 v=u_i(客户弧)或 u_j+d_j(depot 弧)
            m.addConstr(v[i, j] <= Q * x[i, j])
            if i == 0:
                m.addConstr(v[i, j] <= u[j] + dem[j])
                m.addConstr(v[i, j] >= u[j] + dem[j] - Q * (1 - x[i, j]))
            else:
                m.addConstr(v[i, j] <= u[i])
                m.addConstr(v[i, j] >= u[i] - Q * (1 - x[i, j]))
            m.addConstr(gp.quicksum(lams) == x[i, j])
            m.addConstr(gp.quicksum(g[l] * lams[l] for l in range(L)) == v[i, j])
            m.addConstr(z[i, j] == gp.quicksum(float(T[i, j, l]) * lams[l] for l in range(L)))
            m.addSOS(GRB.SOS_TYPE2, lams)
            if i == 0:
                m.addConstr(e[j] >= z[i, j])
            else:
                m.addConstr(e[j] >= e[i] + z[i, j] - 360.0 * (1 - x[i, j]))
                if j == 0:
                    m.addConstr(e[i] + z[i, j] <= 360.0 + 400.0 * (1 - x[i, j]))

    m.setObjective(gp.quicksum(z[i, j] for (i, j) in z), GRB.MINIMIZE)
    m.Params.TimeLimit = a.timelimit
    m.Params.Threads = a.threads
    m.Params.MIPGap = 0.0
    t0 = time.time()
    m.optimize()
    dt = time.time() - t0

    ab = json.load(open(a.ours or (LOGS + "/ablation4_post.json"), encoding="utf-8"))
    cell = f"{a.city}_{a.nodes}"
    ourLB = ab[cell]["arms"]["M2"]["lb_kJ"]
    ourUB = ab[cell]["arms"]["M4"]["ub_kJ"]
    our_gap = ab[cell]["arms"]["M4"]["gap_pct"]
    inc = m.ObjVal if m.SolCount > 0 else float("inf")
    out = {
        "cell": cell, "timelimit_s": a.timelimit, "wall_s": round(dt, 1),
        "status": m.Status, "solutions": m.SolCount,
        "gurobi_obj_kJ": round(inc, 3) if m.SolCount else None,
        "gurobi_bound_kJ": round(m.ObjBound, 3) if m.Status != GRB.LOADED else None,
        "gurobi_gap_pct": round(100 * m.MIPGap, 3) if m.SolCount else None,
        "our_LB_kJ": ourLB, "our_UB_kJ": ourUB, "our_gap_pct": our_gap,
        "certified_gap_of_gurobi_pct": (round(100 * (inc - ourLB) / inc, 3)
                                        if m.SolCount else None),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    tag = f"{LOGS}/gurobi_{cell}_{int(a.timelimit)}s.json"
    open(tag, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved ->", tag)


if __name__ == "__main__":
    main()
