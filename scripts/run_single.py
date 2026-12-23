#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aero-GCS single-instance entry point (online arc oracle, no offline tensor).

Usage:
    python scripts/run_single.py --city shanghai_lujiazui --nodes 60 --budget 500
    python scripts/run_single.py --city singapore_marinabay --nodes 120 --seed 42

The arc-cost grid is built in memory at solve time by the online oracle
(src/aero_gcs/online.py); no .npy tensor is read or written.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aero_gcs import engine as G  # noqa: E402
from aero_gcs.experiments.runner import (CERT_POST, KERNEL_SHARE, base_kw,  # noqa: E402
                                         default_budget, load_instance)

CITIES = ("singapore_marinabay", "shenzhen_futian", "shanghai_lujiazui")
AB = {"singapore_marinabay": "sg", "shenzhen_futian": "sz",
      "shanghai_lujiazui": "sh"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Aero-GCS certified solver (online oracle)")
    ap.add_argument("--city", required=True, choices=CITIES)
    ap.add_argument("--nodes", type=int, required=True, choices=(10, 60, 90, 120))
    ap.add_argument("--budget", type=float, default=None,
                    help="time budget seconds; default 60n=500, 90n=1000, 120n=2000")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="route result json output path")
    args = ap.parse_args()

    budget = args.budget if args.budget is not None else default_budget(args.nodes)
    ab = AB[args.city]
    t_build = time.time()
    city, cust, T, K = load_instance(ab, args.nodes)
    t_build = time.time() - t_build
    print(f"online arc grid built in {t_build:.1f}s: shape={T.shape}", flush=True)

    eng = G.BPEngine(T, cust, K=K, dynamic_payload=True, time_budget_s=budget,
                     seed=args.seed, verbose=False, **base_kw(args.nodes))
    t0 = time.time()
    r = eng.solve()
    t_base = time.time() - t0
    if not eng.ub_routes:
        print("no feasible incumbent within budget; increase --budget")
        return
    ub1, lb1 = eng.ub, r["lb_tree_kJ"] * 1e3

    t0 = time.time()
    lb2 = eng.certify_post(lb1, ub1, **CERT_POST)
    t_cert = time.time() - t0
    cert_anom = int(getattr(eng, "cert_anomalies_last", 0))
    t0 = time.time()
    ub2 = eng.mono_kernel(share=KERNEL_SHARE)
    t_kern = time.time() - t0
    assert lb2 >= lb1 - 1e-6 and ub2 <= ub1 + 1e-6, "post-processing monotonicity violated"

    gap = 100.0 * (ub2 - lb2) / ub2
    print(f"city={args.city} nodes={args.nodes} seed={args.seed} budget={budget:.0f}s K={K}")
    print(f"LB={lb2/1e3:.2f} kJ  UB={ub2/1e3:.2f} kJ  certified gap={gap:.2f}%")
    print(f"wall: build={t_build:.0f}s base={t_base:.0f}s + cert_post={t_cert:.0f}s + "
          f"kernel={t_kern:.0f}s")
    if args.out:
        out = {"ub_kJ": ub2 / 1e3, "lb_tree_kJ": lb2 / 1e3, "gap_pct": gap,
               "base_lb_kJ": lb1 / 1e3, "base_ub_kJ": ub1 / 1e3,
               "cert_post_gain_kJ": (lb2 - lb1) / 1e3,
               "kernel_gain_kJ": (ub1 - ub2) / 1e3,
               "cert_anomalies": cert_anom,
               "times_s": {"online_grid_build": round(t_build, 1),
                           "base": round(t_base, 1),
                           "cert_post": round(t_cert, 1),
                           "kernel": round(t_kern, 1)},
               "routes": eng.routes_payload()}
        Path(args.out).write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
