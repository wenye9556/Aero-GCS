#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run matched-pair P6 for all 9 cells in parallel, then summarize and draw F6."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = [f"{ab}_{n}" for ab in ("sg", "sz", "sh") for n in (60, 90, 120)]


def main():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    procs = []
    for cell in CELLS:
        logf = ROOT / "results" / "logs" / f"p6_{cell}.log"
        fh = open(logf, "w", encoding="utf-8")
        p = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "p6_matched_pair.py"),
                              "--cell", cell], cwd=ROOT, env=env, stdout=fh,
                             stderr=subprocess.STDOUT)
        procs.append((cell, p, fh))
    t0 = time.time()
    failed = []
    for cell, p, fh in procs:
        rc = p.wait(); fh.close()
        print("done", cell, rc, f"{time.time()-t0:.0f}s", flush=True)
        if rc != 0:
            failed.append(cell)
    for script in ("p6_matched_summary.py", "p6_make_figure.py"):
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / script)],
                           cwd=ROOT, env=env)
        print(script, "rc=", p.returncode, flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
