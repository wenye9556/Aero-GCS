#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run 2D planar re-solves (with matched hover) for all 9 cells in parallel."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(ab, n) for ab in ("sg", "sz", "sh") for n in (60, 90, 120)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--jobs", type=int, default=1,
                    help="并发格数 (默认 1=顺序; 墙钟预算下并发会扭曲 anytime 结果)")
    a = ap.parse_args()
    cells = CELLS
    if a.cells:
        want = set(a.cells.split(","))
        cells = [(ab, n) for ab, n in CELLS if f"{ab}_{n}" in want]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    pending = list(cells)
    running = {}
    failed = []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < max(1, a.jobs):
            ab, n = pending.pop(0)
            cell = f"{ab}_{n}"
            logf = ROOT / "results" / "logs" / f"p5_{cell}.log"
            fh = open(logf, "w", encoding="utf-8")
            cmd = [sys.executable, str(ROOT / "scripts" / "p5_lambda2_channels.py"),
                   "--nodes", str(n), "--city", ab]
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                 stderr=subprocess.STDOUT)
            running[cell] = (p, fh)
            print("launched", cell, flush=True)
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
    subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_p5.py")],
                   cwd=ROOT, env=env, check=False)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
