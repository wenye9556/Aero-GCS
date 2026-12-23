#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Derive p3_2d3d_{cell}.json (F1 data) from p5_lambda2_channels.json + ablation4_post.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"


def main():
    p5 = json.loads((LOGS / "p5_lambda2_channels.json").read_text(encoding="utf-8"))
    try:
        ab = json.loads((LOGS / "ablation4_post.json").read_text(encoding="utf-8"))
    except Exception:
        ab = {}
    for cell, v in p5.items():
        d = {"legs": {cell: {"S1": v["S1_planar_kJ"], "S2": v["S2_replay_kJ"]}},
             "route_stats": {cell: v.get("route_stats", {})},
             "S3_univ_UB": {}}
        if cell in ab:
            d["S3_univ_UB"][cell] = ab[cell]["arms"]["M4"]["ub_kJ"]
        p = LOGS / f"p3_2d3d_{cell}.json"
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", p)


if __name__ == "__main__":
    main()
