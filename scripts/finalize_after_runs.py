#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wait for online-run artifacts, then merge/aggregate/render downstream outputs."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"
CELLS = [f"{ab}_{n}" for ab in ("sg", "sz", "sh") for n in (60, 90, 120)]
ENV = dict(os.environ)
ENV["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + ENV.get("PYTHONPATH", "")


def wait_for(paths, timeout_s=4 * 3600):
    t0 = time.time()
    while True:
        missing = [str(p) for p in paths if not p.exists()]
        if not missing:
            return
        if time.time() - t0 > timeout_s:
            print("TIMEOUT waiting for:", missing, flush=True)
            return
        time.sleep(15)


def run(cmd):
    print("RUN", cmd, flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env=ENV)
    print("-> rc", r.returncode, flush=True)
    return r.returncode


def main():
    # 1) ablation merge + P4
    wait_for([LOGS / f"ablation4_post_{c}.json" for c in CELLS])
    merged = {}
    for c in CELLS:
        p = LOGS / f"ablation4_post_{c}.json"
        if p.exists():
            merged[c] = json.loads(p.read_text(encoding="utf-8"))[c]
    (LOGS / "ablation4_post.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print("merged ablation", len(merged), flush=True)
    run([sys.executable, "-m", "aero_gcs.experiments.runner", "p4"])

    # 2) 2D merge + p3 derivation
    wait_for([LOGS / f"p5_lambda2_{c}.json" for c in CELLS])
    run([sys.executable, str(ROOT / "scripts" / "merge_p5.py")])
    run([sys.executable, str(ROOT / "scripts" / "p3_from_p5.py")])

    # 3) matched pairs + figures
    run([sys.executable, str(ROOT / "scripts" / "run_p6_all.py")])
    run([sys.executable, str(ROOT / "scripts" / "run_model_all.py")])
    run([sys.executable, "-m", "aero_gcs.experiments.figures"])
    print("FINALIZE CHAIN DONE", flush=True)


if __name__ == "__main__":
    main()
