#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the 9-cell M1-M4 ablation campaign in parallel (online oracle), then merge.

Each cell is an independent process; its online arc grid is built in memory
inside that process (no offline tensor files).  Outputs (seed 42, canonical):
  results/logs/ablation4_post_{cell}.json  (per-cell)
  results/logs/ablation4_post.json         (merged)
  results/logs/ablation_{cell}.log         (per-cell stdout)
For any other seed S, all filenames gain a _sS suffix (e.g.
ablation4_post_s43.json) so replication campaigns never overwrite the
canonical seed-42 artifacts.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(ab, n) for ab in ("sg", "sz", "sh") for n in (60, 90, 120)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--grid-procs", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=1,
                    help="车间并发格数 (默认 1=顺序, 与正式日志协议一致; "
                         "墙钟预算使 anytime 结果对 CPU 争用敏感, 勿高并发)")
    ap.add_argument("--cells", default="", help="optional comma list like sg_60,sz_60")
    a = ap.parse_args()
    sfx = "" if a.seed == 42 else f"_s{a.seed}"
    cells = CELLS
    if a.cells:
        want = set(a.cells.split(","))
        cells = [(ab, n) for ab, n in CELLS if f"{ab}_{n}" in want]
    # LPT: launch the longest (120-node) cells first for tight packing
    cells = sorted(cells, key=lambda x: (-x[1], x[0]))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["AERO_GRID_PROCS"] = str(a.grid_procs)
    pending = list(cells)
    running = {}
    failed = []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < max(1, a.jobs):
            ab, n = pending.pop(0)
            cell = f"{ab}_{n}"
            logf = ROOT / "results" / "logs" / f"ablation_{cell}{sfx}.log"
            fh = open(logf, "w", encoding="utf-8")
            cmd = [sys.executable, "-m", "aero_gcs.experiments.runner", "ablation",
                   "--city", ab, "--nodes", str(n), "--seed", str(a.seed)]
            if sfx:
                cmd += ["--out-suffix", sfx]
            if a.budget:
                cmd += ["--budget", str(a.budget)]
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                 stderr=subprocess.STDOUT)
            running[cell] = (p, fh)
            print(f"launched {cell}", flush=True)
        time.sleep(2)
        for cell in list(running):
            p, fh = running[cell]
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[cell]
            print(f"done {cell} rc={rc} elapsed={time.time()-t0:.0f}s", flush=True)
            if rc != 0:
                failed.append(cell)
    merged = {}
    for ab, n in cells:
        cell = f"{ab}_{n}"
        p = ROOT / "results" / "logs" / f"ablation4_post_{cell}{sfx}.json"
        if p.exists():
            merged.update(json.loads(p.read_text(encoding="utf-8")))
    out = ROOT / "results" / "logs" / f"ablation4_post{sfx}.json"
    old = {}
    if out.exists():
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            old = {}
    old.update(merged)
    out.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged {len(merged)} cells -> {out}; failed={failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
