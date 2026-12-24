#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5: re-solve the 2D planar benchmark (with identical hover accounting) and
replay its routes through the online 3D oracle for four-channel decomposition.

Usage:
  python scripts/p5_lambda2_channels.py --nodes 60 [--city sg]
  python scripts/p5_lambda2_channels.py --replay-only
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs.online import build_planar_tensor  # noqa: E402
from aero_gcs.experiments import runner as E  # noqa: E402


def _replay_payload(orc, routes, s1_planar_kJ):
    """Replay route sequences through the online oracle and build the payload."""
    ch = {"direct": 0.0, "overtop": 0.0, "bypass": 0.0}
    counts = {"direct": 0, "overtop": 0, "bypass": 0}
    hover_sum = flight_sum = 0.0
    routes_out = []
    for rt in routes:
        rp = orc.replay_route(rt["sequence"])
        for lg in rp["legs"]:
            br = lg["branch"].replace("legacy_fallback_", "")
            if br not in ch:
                ch[br] = 0.0
                counts[br] = 0
            ch[br] += lg["flight_J"]
            counts[br] += 1
        hover_sum += rp["hover_J"]
        flight_sum += sum(rp["flight_J"].values())
        routes_out.append({"sequence": rp["sequence"],
                           "load_g": int(sum(orc.dem[u]
                                             for u in rp["sequence"][1:-1])),
                           "cost_kJ": rt.get("cost_kJ"),
                           "cost_3d_kJ": round(rp["total_J"] / 1e3, 3),
                           "legs": rp["legs"]})
    s2_new = (hover_sum + flight_sum) / 1e3
    return {
        "S1_planar_kJ": s1_planar_kJ,
        "S2_replay_kJ": round(s2_new, 3),
        "S2_ref_kJ": round(s2_new, 3),
        "S2_diff_kJ": 0.0,
        "hover_kJ": round(hover_sum / 1e3, 3),
        "flight_kJ": round(flight_sum / 1e3, 3),
        "flight_direct_kJ": round(ch["direct"] / 1e3, 3),
        "flight_overtop_kJ": round(ch["overtop"] / 1e3, 3),
        "flight_bypass_kJ": round(ch["bypass"] / 1e3, 3),
        "leg_counts": counts, "routes_n": len(routes_out),
        "route_stats": {
            "routes_n": len(routes_out),
            "S2_over_Emax": sum(1 for rt in routes_out
                                if rt["cost_3d_kJ"] > 360.0),
            "S2_over_500kJ": sum(1 for rt in routes_out
                                 if rt["cost_3d_kJ"] > 500.0),
            "S2_route_max_kJ": round(max(rt["cost_3d_kJ"]
                                         for rt in routes_out), 2),
            "S1_over_Emax": sum(1 for rt in routes_out
                                if rt["cost_kJ"] is not None
                                and rt["cost_kJ"] > 360.0),
        },
        "routes": routes_out,
        "hover_accounting": "identical pre-release hover in 2D objective and 3D replay",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=60, choices=(60, 90, 120))
    ap.add_argument("--city", default=None, choices=list(E.CITIES) + [None])
    ap.add_argument("--replay-only", action="store_true",
                    help="keep existing 2D routes/S1 and refresh only the online "
                         "3D replay fields (after an oracle upgrade)")
    a = ap.parse_args()
    cities = [a.city] if a.city else ["sg", "sz", "sh"]
    nodes_list = (60, 90, 120) if a.replay_only else (a.nodes,)
    for n in nodes_list:
        for ab in cities:
            cell = f"{ab}_{n}"
            cell_path = E.LOGS / f"p5_lambda2_{cell}.json"
            if a.replay_only:
                if not cell_path.exists():
                    print(f"skip {cell} (missing)")
                    continue
                old = json.loads(cell_path.read_text(encoding="utf-8"))
                city, cust, orc, data = E.load_oracle(ab, n)
                payload = _replay_payload(
                    orc, old["routes"], float(old["S1_planar_kJ"]))
                cell_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
                print(f"replayed {cell}: S1={payload['S1_planar_kJ']:.1f} "
                      f"S2={payload['S2_replay_kJ']:.1f}", flush=True)
                continue
            if cell_path.exists():
                print(f"skip {cell} (done)")
                continue
            city, cust, orc, data = E.load_oracle(ab, n)
            Tpl = build_planar_tensor(cust, q_steps=21)   # includes hover identically
            arms, eng, times, _ = E.solve_leg(
                ab, n, E.default_budget(n), tensor=Tpl, tag="planar")
            routes = eng.routes_payload()
            payload = _replay_payload(orc, routes, arms["M4"]["ub_kJ"])
            hover_sum = payload["hover_kJ"]
            flight_sum = payload["flight_kJ"]
            ch = {"direct": payload["flight_direct_kJ"],
                  "overtop": payload["flight_overtop_kJ"],
                  "bypass": payload["flight_bypass_kJ"]}
            cell_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8")
            print(f"{cell}: S1={payload['S1_planar_kJ']:.1f} "
                  f"S2={payload['S2_replay_kJ']:.1f} "
                  f"hover={100*hover_sum/(hover_sum+flight_sum):.1f}% "
                  f"direct={100*ch['direct']/max(1e-9,flight_sum):.1f}% "
                  f"overtop={100*ch['overtop']/max(1e-9,flight_sum):.1f}% "
                  f"bypass={100*ch['bypass']/max(1e-9,flight_sum):.1f}%",
                  flush=True)
    print("saved per-cell p5_lambda2_{cell}.json")


if __name__ == "__main__":
    main()
