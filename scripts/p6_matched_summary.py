# -*- coding: utf-8 -*-
"""p6_matched_summary.py — 汇总 9 算例配对结果, 计算均值, 输出 results/logs/p6_matched_summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"
CELLS = [("sg", 60), ("sz", 60), ("sh", 60),
         ("sg", 90), ("sz", 90), ("sh", 90),
         ("sg", 120), ("sz", 120), ("sh", 120)]

def rho_delta(r):
    if r["L2"]["rho"] is None or r["L3"]["rho"] is None:
        return None
    return round(r["L3"]["rho"] - r["L2"]["rho"], 3)

rows = []
for ab, n in CELLS:
    cell = f"{ab}_{n}"
    d = json.loads((LOGS / f"p6_matched_{cell}.json").read_text(encoding="utf-8"))
    L2, L3 = d["L2"], d["L3"]
    r = {
        "cell": cell,
        "customers": len(d["L3"]["route"]["sequence"]) - 2,
        "delta_kJ": round(L3["total_kJ"] - L2["total_kJ"], 1),
        "delta_pct": round(100 * (L3["total_kJ"] - L2["total_kJ"]) / L2["total_kJ"], 1),
        "rho_2d": L2["rho"], "rho_3d": L3["rho"], "rho_delta": rho_delta(d),
        "wclimb_2d": L2["wclimb_kg_m"], "wclimb_3d": L3["wclimb_kg_m"],
        "wclimb_drop_pct": round(100 * (L2["wclimb_kg_m"] - L3["wclimb_kg_m"]) / L2["wclimb_kg_m"], 1),
        "overtop_2d": L2["share_of_flight"]["overtop"],
        "overtop_3d": L3["share_of_flight"]["overtop"],
        "planar_2d_J": d["planar_cost_2D_J"], "planar_3d_J": d["planar_cost_3D_J"],
    }
    rows.append(r)

def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 1) if vals else None

mean_row = {
    "cell": "Mean",
    "delta_kJ": round(sum(r["delta_kJ"] for r in rows) / 9, 1),
    "delta_pct": round(sum(r["delta_pct"] for r in rows) / 9, 1),
    "rho_2d": mean([r["rho_2d"] for r in rows]),
    "rho_3d": mean([r["rho_3d"] for r in rows]),
    "rho_delta": mean([r["rho_delta"] for r in rows]),
    "wclimb_drop_pct": round(sum(r["wclimb_drop_pct"] for r in rows) / 9, 1),
    "overtop_2d": round(sum(r["overtop_2d"] for r in rows) / 9, 1),
    "overtop_3d": round(sum(r["overtop_3d"] for r in rows) / 9, 1),
}
city_mean = {}
for ab in ("sg", "sz", "sh"):
    rs = [r for r in rows if r["cell"].startswith(ab)]
    city_mean[ab] = {
        "delta_pct": round(sum(r["delta_pct"] for r in rs) / 3, 1),
        "wclimb_drop_pct": round(sum(r["wclimb_drop_pct"] for r in rs) / 3, 1),
    }

out = {"rows": rows, "mean": mean_row, "city_mean": city_mean}
(LOGS / "p6_matched_summary.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
for r in rows:
    print(f"{r['cell']:<8} 客户{r['customers']:>2} | Δ={r['delta_kJ']:+6.1f} kJ ({r['delta_pct']:5.1f}%) | "
          f"ρ {r['rho_2d']}→{r['rho_3d']} | wclimb {r['wclimb_2d']}→{r['wclimb_3d']} (−{r['wclimb_drop_pct']}%) | "
          f"越顶 {r['overtop_2d']}→{r['overtop_3d']}%")
print(f"\nMean: Δ={mean_row['delta_kJ']:+.1f} kJ ({mean_row['delta_pct']:.1f}%) | "
      f"ρ {mean_row['rho_2d']}→{mean_row['rho_3d']} | wclimb −{mean_row['wclimb_drop_pct']}%")
print("城市均值 Δ%:", {k: v['delta_pct'] for k, v in city_mean.items()})
print("saved -> results/logs/p6_matched_summary.json")
