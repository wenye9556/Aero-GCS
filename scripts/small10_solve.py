# -*- coding: utf-8 -*-
"""small10_solve.py — 三城 10 客户: 张量生成 + Aero-GCS 求解 (K 上限=2, 与 Gurobi 一致)。
输出: results/logs/small10_ours.json (online planner grid built in memory)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aero_gcs import engine as G
from aero_gcs.experiments import runner as E

CITIES = {"sg": "singapore_marinabay", "sz": "shenzhen_futian", "sh": "shanghai_lujiazui"}
BUDGET_S = 120.0


def main():
    # 1) 我方求解: K 上限=2 (K_OVERRIDE), 与 bench_gurobi --fleet 2 完全同一可行集
    E.K_OVERRIDE = 2
    out = {}
    for ab in CITIES:
        # Build the deterministic in-memory 11x11x21 online grid once and pass it
        # to solve_leg (no offline tensor is written or read).
        _city, _cust, T, _K = E.load_instance(ab, 10)
        print(f"online grid {ab}_10: shape={T.shape}", flush=True)
        arms, eng, times, _ = E.solve_leg(ab, 10, budget=BUDGET_S, tensor=T,
                                          tag="small10")
        routes = eng.routes_payload()
        out[f"{ab}_10"] = {
            "arms": arms,
            "routes_n": len(routes),
            "K": 2,
            "budget_s": BUDGET_S,
            "routes": [{"sequence": r["sequence"], "cost_kJ": r.get("cost_kJ")} for r in routes],
        }
        print(f"{ab}_10 ours: M4 LB={arms['M4']['lb_kJ']:.2f} UB={arms['M4']['ub_kJ']:.2f} "
              f"gap={arms['M4']['gap_pct']:.2f}% routes={len(routes)}", flush=True)

    Path(ROOT / "results" / "logs" / "small10_ours.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved -> results/logs/small10_ours.json")


if __name__ == "__main__":
    main()
