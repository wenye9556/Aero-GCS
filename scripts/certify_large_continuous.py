#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Online large-instance certification for the continuous 3D routing model.

For every 60/90/120-customer instance this script

1. reads only the raw instance geometry/customers and physics constants;
2. replays the feasible route sequences with :class:`OnlineArcOracle`, which
   synthesizes every arc trajectory at its realized suffix payload on demand
   and validates obstacle clearance, capacity and the 360 kJ battery ceiling;
3. computes an admissible lower bound with the online ordered depth-flow
   certificate (:mod:`aero_gcs.depth_flow_bounds`), using only analytic arc
   lower bounds generated at query time (with lazy mandatory endpoint
   clearance-window verticals) and valid rounded-capacity cuts separated by
   binary MILP;
4. writes the open interval ``[LB, UB]``, all online-query statistics and the
   historical eager-baseline comparison to
   ``results/logs/large_instance_certificates.json``.

No precomputed trajectory/energy tensor, global visibility graph,
obstacle lower-bound grid or solve-start 21/41-anchor table is built, stored or
read; local per-query candidate geometry is constructed lazily and cached.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs.depth_flow_bounds import OnlineDepthFlowCertificate  # noqa: E402
from aero_gcs.experiments.runner import fleet_k  # noqa: E402
from aero_gcs.online import OnlineArcOracle, buildings_from_data  # noqa: E402

CITY = {"sg": "singapore_marinabay", "sz": "shenzhen_futian",
        "sh": "shanghai_lujiazui"}
ORDER = [("sg", 60), ("sg", 90), ("sg", 120),
         ("sz", 60), ("sz", 90), ("sz", 120),
         ("sh", 60), ("sh", 90), ("sh", 120)]
PLANNER_KW = dict(profile_mode="lp", candidate_mode="height_layers",
                  lp_top_k=0, n_segments=60,
                  tangent_candidates=True, tangent_max_caps=None)


def replay_and_verify(orc: OnlineArcOracle, routes, demands_g, q_max=1019,
                      e_max=360000.0):
    """Replay every route online and check capacity/trajectory/battery gates."""
    reps = []
    all_feasible = True
    cap_ok = True
    max_e = 0.0
    min_margin = float("inf")
    n_legs = 0
    n = len(demands_g)
    seen = []
    if len(routes) < 1 or len(routes) > 50:
        raise AssertionError(f"unexpected route count {len(routes)}")
    for route in routes:
        if len(route) < 3 or int(route[0]) != 0 or int(route[-1]) != 0:
            raise AssertionError(f"route must start/end at depot: {route}")
        internals = [int(v) for v in route[1:-1]]
        if any(v < 1 or v >= n for v in internals):
            raise AssertionError(f"route contains invalid customer id: {route}")
        seen.extend(internals)
        if len(set(internals)) != len(internals):
            raise AssertionError(f"route revisits a customer: {route}")
        load = sum(int(demands_g[u]) for u in internals)
        if load > q_max:
            cap_ok = False
        rep = orc.replay_route(route)
        reps.append(rep)
        e = float(rep["total_J"])
        max_e = max(max_e, e)
        for leg in rep["legs"]:
            n_legs += 1
            all_feasible = all_feasible and bool(leg["feasible"])
            m = leg.get("clearance_margin_m")
            if m is not None:
                min_margin = min(min_margin, float(m))
    if sorted(seen) != list(range(1, n)):
        raise AssertionError("routes do not cover every customer exactly once")
    total = sum(float(r["total_J"]) for r in reps)
    battery_ok = max_e <= e_max + 1e-6
    return {
        "total_J": total,
        "max_route_J": max_e,
        "capacity_ok": bool(cap_ok),
        "trajectories_feasible": bool(all_feasible),
        "battery_ok": bool(battery_ok),
        "min_clearance_margin_m": (None if min_margin == float("inf")
                                   else float(min_margin)),
        "n_legs": int(n_legs),
        "n_arc_queries": len(orc._traj_cache),
        "n_traj_cache": len(orc._traj_cache),
        "n_flight_queries": len(orc._energy_cache),
        "routes": [[int(v) for v in r] for r in routes],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list, e.g. sg_60,sz_90")
    ap.add_argument("--seed-routes",
                    default=str(ROOT / "results/archive/legacy_best_routes.json"))
    ap.add_argument("--baseline-results",
                    default=str(ROOT / "results/logs/ablation4_post.json"))
    ap.add_argument("--out",
                    default=str(ROOT / "results/logs/large_instance_certificates.json"))
    ap.add_argument("--q-steps", type=int, default=41)
    ap.add_argument("--max-cuts", type=int, default=120,
                    help="cap on total newly added rounded-capacity cuts")
    ap.add_argument("--cut-rounds", type=int, default=12)
    ap.add_argument("--refine-rounds", type=int, default=1)
    ap.add_argument("--cvb-budget", type=int, default=800,
                    help="max distinct non-return support arcs refined at all anchors")
    ap.add_argument("--planner", default="height_layers")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--separation-time", type=float, default=15.0)
    ap.add_argument("--lp-time-limit", type=float, default=2400.0)
    ap.add_argument("--w-quant", type=float, default=None,
                    help="optional finer W-adaptive plane cell width (default 0.5 N)")
    ap.add_argument("--w-quant-overrides", action="append", default=[],
                    help="per-instance w-quant override KEY=VALUE, e.g. sz_90=0.1")
    ap.add_argument("--update", action="store_true",
                    help="merge into an existing canonical JSON")
    ap.add_argument("--ub-only", action="store_true",
                    help="replay the supplied route seed and update only UB fields in an existing JSON")
    args = ap.parse_args()

    if args.only and not args.update and Path(args.out).resolve() ==             (ROOT / "results/logs/large_instance_certificates.json").resolve():
        raise SystemExit("refusing to overwrite the canonical certificate JSON with a "
                         "--only subset; pass --out <temporary.json> or --update")
    seed = json.loads(Path(args.seed_routes).read_text(encoding="utf-8"))
    seeds = seed["instances"] if "instances" in seed else seed
    baseline = {}
    bp = Path(args.baseline_results)
    if bp.exists():
        baseline = json.loads(bp.read_text(encoding="utf-8"))
    out_path = Path(args.out)
    if args.update and out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        out = {
            "schema": "aero-gcs-online-depth-flow-certificates/v1",
            "status": "open_interval",
            "object": "unrestricted continuous-trajectory model (all continuous 3D feasible trajectories)",
            "certificate": "online ordered-payload depth-flow LP with certified payload-slope tilted affine floor underestimators, valid rounded-capacity cuts and lazy CVB+ support-refinement rounds",
            "online_definition": "analytic W-adaptive arc lower bounds (with lazy mandatory endpoint clearance-window verticals) generated on demand from physics and raw endpoint footprints; optional CVB+ support refinement uses a lazily built local geometry oracle on selected queried arcs; per-query memoization only; no stored trajectory, energy or obstacle tensor/grid or solve-start anchor table",
            "ub_channel": "height-layer continuous oracle with PAVA/T-2 profiles (full-LP fallback) and all-layer HLCO-TG tangent/host-exit augmentation, replayed at realized suffix loads; all legs validated online",
            "instances": {},
        }
    old_protocol = dict(out.get("protocol", {}))
    wq_overrides = dict(old_protocol.get("w_quant_overrides", {}))
    for item in args.w_quant_overrides:
        kk, vv = item.split("=", 1)
        wq_overrides[kk.strip()] = float(vv)
    wanted = set(x.strip() for x in args.only.split(",") if x.strip())
    for ab, nn in ORDER:
        key = f"{ab}_{nn}"
        if wanted and key not in wanted:
            continue
        city = CITY[ab]
        data_path = ROOT / "data" / "instances" / f"{city}_{nn}nodes.json"
        data = json.loads(data_path.read_text(encoding="utf-8"))
        cust = data["customers"]
        qg = [int(round(float(c.get("demand_kg", 0.0)) * 1000.0)) for c in cust]
        K = fleet_k(sum(qg), len(cust))
        routes = seeds[key]["routes"] if key in seeds else None
        if routes is None:
            raise SystemExit(f"missing seed routes for {key} in {args.seed_routes}")
        t0 = time.time()
        orc = OnlineArcOracle(cust, buildings_from_data(data),
                              planner_mode=args.planner,
                              planner_kwargs=dict(PLANNER_KW))
        ub = replay_and_verify(orc, routes, qg)
        t_ub = time.time() - t0
        assert ub["capacity_ok"] and ub["trajectories_feasible"] and ub["battery_ok"], \
            f"online replay failed validation on {key}"
        if args.ub_only:
            if not out_path.exists():
                raise SystemExit("--ub-only requires an existing --out JSON")
            out = json.loads(out_path.read_text(encoding="utf-8"))
            prev = out["instances"].get(key)
            if prev is None:
                raise SystemExit(f"missing existing entry for {key}")
            lb = float(prev["lb_kJ"]) * 1e3
            gap = 100.0 * (ub["total_J"] - lb) / ub["total_J"]
            prev.update({
                "ub_kJ": round(ub["total_J"] / 1e3, 6),
                "ub_exact_online_kJ": round(ub["total_J"] / 1e3, 6),
                "ub_max_route_kJ": round(ub["max_route_J"] / 1e3, 6),
                "ub_capacity_ok": ub["capacity_ok"],
                "ub_trajectories_feasible": ub["trajectories_feasible"],
                "ub_battery_ok": ub["battery_ok"],
                "ub_min_clearance_margin_m": ub["min_clearance_margin_m"],
                "routes": ub["routes"],
                "gap_pct": round(gap, 6),
            })
            prev["online"]["oracle_arc_queries"] = ub["n_arc_queries"]
            prev["online"]["oracle_traj_cache"] = ub["n_traj_cache"]
            prev["online"]["planner_stats"] = dict(getattr(orc._planner, "_stats", {}))
            prev["times_s"]["ub_replay"] = round(t_ub, 3)
            out["instances"][key] = prev
            vals = list(out["instances"].values())
            gaps = sorted(v["gap_pct"] for v in vals)
            out["summary"] = {
                "n_instances": len(vals),
                "gap_min_pct": min(gaps),
                "gap_max_pct": max(gaps),
                "gap_mean_pct": sum(gaps) / len(gaps),
                "gap_median_pct": (gaps[len(gaps) // 2] if len(gaps) % 2
                                   else 0.5 * (gaps[len(gaps) // 2 - 1] + gaps[len(gaps) // 2])),
                "interval_kind": "open_interval",
                "aggregate_oracle_arc_queries": sum(v["online"]["oracle_arc_queries"] for v in vals),
                "aggregate_depth_flow_arc_queries": sum(v["online"]["depth_flow"]["arc_queries"] for v in vals),
                "aggregate_cvb_queries": sum(v["online"]["depth_flow"]["cvb_queries"] for v in vals),
                "aggregate_cvb_attempts": sum(v["online"]["depth_flow"].get("cvb_attempts", 0) for v in vals),
                "aggregate_cvb_refined_arcs": sum(v["online"]["depth_flow"].get("cvb_arcs_refined", 0) for v in vals),
                "aggregate_depth_flow_time_s": round(sum(v["times_s"]["depth_flow"] for v in vals), 2),
                "aggregate_ub_replay_time_s": round(sum(v["times_s"]["ub_replay"] for v in vals), 2),
                "cuts_total_min": min(v["online"]["cuts"] for v in vals),
                "cuts_total_max": max(v["online"]["cuts"] for v in vals),
            }
            out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
            print(f"{key} UB-only: UB={ub['total_J']/1e3:.3f} gap={gap:.3f}% t_ub={t_ub:.1f}s", flush=True)
            continue
        t1 = time.time()
        wq_instance = float(wq_overrides.get(
            key, args.w_quant if args.w_quant is not None else
            old_protocol.get("w_quant", 0.5)))
        cert = OnlineDepthFlowCertificate(cust, K, q_steps=args.q_steps,
                                          max_cuts=args.max_cuts,
                                          cut_rounds=args.cut_rounds,
                                          refine_rounds=args.refine_rounds,
                                          cvb_budget=args.cvb_budget,
                                          threads=args.threads,
                                          separation_time=args.separation_time,
                                          lp_time_limit=args.lp_time_limit,
                                          w_quant=wq_instance)
        cert.attach_buildings(buildings_from_data(data))
        res = cert.solve()
        t_lb = time.time() - t1
        if res.status != 0:
            raise SystemExit(f"depth-flow LP failed on {key}: {res.message}")
        lb = float(res.lb_safe_J)
        ubj = float(ub["total_J"])
        gap = 100.0 * (ubj - lb) / ubj if ubj > 0 else float("inf")
        entry = {
            "city": city,
            "nodes": nn,
            "K": K,
            "status": "open_interval",
            "lb_kJ": round(lb / 1e3, 6),
            "lb_base_kJ": round(float(res.lb_rounds[0]) / 1e3, 6) if res.lb_rounds else None,
            "ub_kJ": round(ubj / 1e3, 6),
            "gap_pct": round(gap, 6),
            "ub_exact_online_kJ": round(ubj / 1e3, 6),
            "ub_max_route_kJ": round(ub["max_route_J"] / 1e3, 6),
            "ub_capacity_ok": ub["capacity_ok"],
            "ub_trajectories_feasible": ub["trajectories_feasible"],
            "ub_battery_ok": ub["battery_ok"],
            "ub_min_clearance_margin_m": ub["min_clearance_margin_m"],
            "routes": ub["routes"],
            "online": {
                "oracle_arc_queries": ub["n_arc_queries"],
                "oracle_traj_cache": ub["n_traj_cache"],
                "planner_stats": dict(getattr(orc._planner, "_stats", {})),
                "depth_flow": res.stats,
                "lb_rounds_kJ": [round(x / 1e3, 6) for x in res.lb_rounds],
                "num_vars": res.num_vars,
                "num_x": res.num_x,
                "num_eq": res.num_eq,
                "cuts": len(res.cuts),
                "support_arcs": res.support_arcs,
            },
            "times_s": {"ub_replay": round(t_ub, 3),
                        "depth_flow": round(t_lb, 3)},
            "historical_eager_baseline": None,
        }
        if key in baseline:
            b = baseline[key]
            entry["historical_eager_baseline"] = {
                "source": "results/logs/ablation4_post.json (21-anchor eager planner-cost model)",
                "status": "historical_offline_planner_cost_model_reference_not_online_result",
                "lb_kJ": b["arms"]["M4"]["lb_kJ"],
                "ub_kJ": b["arms"]["M4"]["ub_kJ"],
                "gap_pct": b["arms"]["M4"]["gap_pct"],
                "note": "The historical interval certifies a finite 21-anchor planner-cost model, not all continuous trajectories; it is not comparable as a global continuous certificate.",
            }
        entry["lb_w_quant_N"] = round(float(wq_instance), 6)
        out["instances"][key] = entry
        print(f"{key}: LB={lb/1e3:.3f} UB={ubj/1e3:.3f} gap={gap:.3f}% "
              f"cuts={len(res.cuts)} cvb={res.stats['cvb_queries']} "
              f"t_ub={t_ub:.1f}s t_lb={t_lb:.1f}s", flush=True)
        out["protocol"] = {
            "q_steps": args.q_steps,
            "max_cuts": args.max_cuts,
            "cut_rounds": args.cut_rounds,
            "refine_rounds": args.refine_rounds,
            "cvb_budget": args.cvb_budget,
            "threads": args.threads,
            "separation_time": args.separation_time,
            "lp_time_limit": args.lp_time_limit,
            "planner": args.planner,
            "planner_kwargs": PLANNER_KW,
            "seed_routes": str(Path(args.seed_routes).relative_to(ROOT))
            if Path(args.seed_routes).is_relative_to(ROOT) else str(args.seed_routes),
            "method": "ordered-payload depth-flow affine-floor LP with certified payload-slope tilt; 41 payload anchors; arc/hover anchors evaluated on demand from the W-adaptive certified analytic branch envelope plus endpoint clearance-window mandatory verticals (computed lazily for all endpoints from raw footprints); CVB+ support-refinement rounds for empty return arcs at anchor 0 and selected support arcs at all 41 anchors using lazy local raw geometry; valid rounded-capacity cuts separated by binary MILP; UB by all-layer HLCO-TG replay of archived route sequences",
            "lb_note": "LB uses analytic arc lower bounds generated on demand from physics and lazy endpoint-window geometry, tilted on each payload cell by certified flight/hover power derivatives (lambda_fl=10, lambda_hov=15, T_min bound), plus CVB+ support-refinement bounds computed on demand from raw geometry only for selected arcs (finite building subsets, max 2 corridor buildings by default); affine floors are reconstructed after admissible anchor raises; binary-MILP cuts are valid for every integer dispatch.",
            "ub_note": "UB routes are replayed at realized suffix loads with on-demand height-layer trajectory synthesis including all-layer HLCO-TG tangent augmentation; route sequences carry no stored energies.",
            "cvb_note": "The refinement phase raises all n-1 empty return-arc floor values at anchor 0 and up to cvb_budget distinct non-return support arcs at all 41 anchors using the lazy CVB+ bound, then enforces the prefix maximum over anchors. Each raised value is admissible; rebuilding affine floors can only increase the LP value; finite refinement rounds preserve validity.",
            "cut_semantics": "max_cuts caps total newly added rounded-capacity cuts; binary MILP separation is attempted for at most cut_rounds rounds; stopping early only omits valid cuts and weakens the bound.",
            "cvb_budget_semantics": "max distinct non-return support arcs refined at all anchors; all n-1 empty return arcs are refined at anchor 0 in the first refinement round; 0 disables CVB+ support refinement",
            "note": "UB routes are replayed at realized suffix loads with on-demand trajectory synthesis; the route sequences are a warm start from the archived feasible dispatch and carry no stored energies.",
            "w_quant": (args.w_quant if args.w_quant is not None
                        else old_protocol.get("w_quant", 0.5)),
            "w_quant_overrides": wq_overrides,
            "w_quant_note": old_protocol.get(
                "w_quant_note",
                "Certified W-adaptive planes use 0.5 N cells by default; per-instance finer certified subdivisions, if any, are recorded in w_quant_overrides."),
        }
        vals = list(out["instances"].values())
        gaps = sorted(v["gap_pct"] for v in vals)
        out["summary"] = {
            "n_instances": len(vals),
            "gap_min_pct": min(gaps),
            "gap_max_pct": max(gaps),
            "gap_mean_pct": sum(gaps) / len(gaps),
            "gap_median_pct": (gaps[len(gaps) // 2] if len(gaps) % 2
                               else 0.5 * (gaps[len(gaps) // 2 - 1] + gaps[len(gaps) // 2])),
            "interval_kind": "open_interval",
            "aggregate_oracle_arc_queries": sum(v["online"]["oracle_arc_queries"] for v in vals),
            "aggregate_depth_flow_arc_queries": sum(v["online"]["depth_flow"]["arc_queries"] for v in vals),
            "aggregate_cvb_queries": sum(v["online"]["depth_flow"]["cvb_queries"] for v in vals),
            "aggregate_cvb_attempts": sum(v["online"]["depth_flow"].get("cvb_attempts", 0) for v in vals),
            "aggregate_cvb_refined_arcs": sum(v["online"]["depth_flow"].get("cvb_arcs_refined", 0) for v in vals),
            "aggregate_depth_flow_time_s": round(sum(v["times_s"]["depth_flow"] for v in vals), 2),
            "aggregate_ub_replay_time_s": round(sum(v["times_s"]["ub_replay"] for v in vals), 2),
            "cuts_total_min": min(v["online"]["cuts"] for v in vals),
            "cuts_total_max": max(v["online"]["cuts"] for v in vals),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
