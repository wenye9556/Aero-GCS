#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge per-cell p5_lambda2_{cell}.json into p5_lambda2_channels.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"


def main():
    out = {}
    for p in sorted(LOGS.glob("p5_lambda2_*.json")):
        cell = p.stem.replace("p5_lambda2_", "")
        if cell == "channels":
            continue
        out[cell] = json.loads(p.read_text(encoding="utf-8"))
    (LOGS / "p5_lambda2_channels.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged {len(out)} cells -> {LOGS / 'p5_lambda2_channels.json'}")


if __name__ == "__main__":
    main()
