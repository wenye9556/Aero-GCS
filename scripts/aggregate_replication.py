#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate the multi-seed ablation campaign into mean/range replication stats.

Reads the canonical seed-42 log ``ablation4_post.json`` together with the
seed-suffixed replications ``ablation4_post_s43.json`` / ``ablation4_post_s44.json``
(produced by ``scripts/run_ablation_all.py --seed S``) and writes
``results/logs/replication_seeds.json`` with, per cell and per arm, the
mean and range of the certified gap plus LB/UB means.  Used by the manuscript
replication statement (Section 5).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"
SEEDS = (42, 43, 44)
ARMS = ("M1", "M2", "M3", "M4")


def main():
    logs = {}
    for s in SEEDS:
        p = LOGS / ("ablation4_post.json" if s == 42 else f"ablation4_post_s{s}.json")
        if not p.exists():
            print(f"missing {p.name}, skipping seed {s}", file=sys.stderr)
            continue
        logs[s] = json.loads(p.read_text(encoding="utf-8"))
    assert logs, "no campaign logs found"
    cells = sorted(set.intersection(*(set(v) for v in logs.values())))
    out = {"protocol": {"seeds": sorted(logs), "arms": list(ARMS),
                        "metric": "certified gap (%) per cell/arm, mean and range "
                                  "across seeds"},
           "cells": {}}
    all_gaps = {a: [] for a in ARMS}
    for cell in cells:
        crow = {}
        for arm in ARMS:
            gaps, lbs, ubs = [], [], []
            for s, log in sorted(logs.items()):
                m = log[cell]["arms"][arm]
                gaps.append(float(m["gap_pct"]))
                lbs.append(float(m["lb_kJ"]))
                ubs.append(float(m["ub_kJ"]))
            crow[arm] = {
                "gap_mean_pct": round(sum(gaps) / len(gaps), 4),
                "gap_min_pct": round(min(gaps), 4),
                "gap_max_pct": round(max(gaps), 4),
                "gap_values_pct": [round(g, 4) for g in gaps],
                "lb_mean_kJ": round(sum(lbs) / len(lbs), 3),
                "ub_mean_kJ": round(sum(ubs) / len(ubs), 3),
            }
            all_gaps[arm].extend(gaps)
        out["cells"][cell] = crow
    out["overall"] = {arm: {"gap_mean_pct": round(sum(v) / len(v), 4),
                            "gap_max_pct": round(max(v), 4),
                            "n": len(v)}
                      for arm, v in all_gaps.items()}
    (LOGS / "replication_seeds.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["overall"], indent=2))
    print("->", LOGS / "replication_seeds.json")


if __name__ == "__main__":
    main()
