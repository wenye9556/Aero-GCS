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


def _merge_seed(cells, seed):
    sfx = "" if seed == 42 else f"_s{seed}"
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
    print(f"merged {len(merged)} cells -> {out}", flush=True)
    return len(merged)


def _solve_seed_shared(payload):
    """Worker: solve one seed on an in-memory cost grid (no disk tensor)."""
    ab, n, budget, seed, T = payload
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from aero_gcs.experiments import runner as R
    arms, eng, times, routes_m1 = R.solve_leg(
        ab, n, budget, seed, tensor=T, tag=f"shared_grid_s{seed}")
    return {"seed": seed, "arms": arms, "times": times,
            "routes_M1": routes_m1, "routes_M4": eng.routes_payload()}


def _run_shared_grid(a, cells, seeds):
    """Build each cell's deterministic in-memory grid once, then solve seeds.

    The grid is a pure function of the instance geometry and is never written
    to disk; each seed still uses a fresh BPEngine with its own seed.  Seeds
    run in separate processes when more than one seed is requested (each
    timed solve gets a dedicated core; no CPU contention on the 24-core host).
    """
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from aero_gcs.experiments import runner as R
    failed = []
    for ab, n in cells:
        cell = f"{ab}_{n}"
        t_build = time.time()
        city, cust, T, K = R.load_instance(ab, n, processes=a.grid_procs)
        print(f"grid {cell} built in {time.time()-t_build:.0f}s", flush=True)
        budget = a.budget if a.budget else R.default_budget(n)
        try:
            if len(seeds) > 1:
                import multiprocessing as mp
                ctx = mp.get_context("spawn")
                payloads = [(ab, n, budget, seed, T) for seed in seeds]
                with ctx.Pool(processes=len(seeds)) as pool:
                    results = pool.map(_solve_seed_shared, payloads)
            else:
                results = [_solve_seed_shared((ab, n, budget, seeds[0], T))]
        except Exception as exc:
            print(f"FAILED {cell} seeds={seeds}: {exc}", flush=True)
            failed.append((cell, tuple(seeds)))
            continue
        for res in results:
            seed = int(res["seed"])
            sfx = "" if seed == 42 else f"_s{seed}"
            result = {cell: {"arms": res["arms"], "times": res["times"],
                             "routes_M1": res["routes_M1"],
                             "routes_M4": res["routes_M4"]}}
            out_path = (ROOT / "results" / "logs" /
                        f"ablation4_post_{cell}{sfx}.json")
            out_path.write_text(json.dumps(result, ensure_ascii=False,
                                           indent=2), encoding="utf-8")
            log_path = (ROOT / "results" / "logs" /
                        f"ablation_{cell}{sfx}.log")
            log_path.write_text(
                f"grid {cell} built in {time.time()-t_build:.0f}s\n"
                f"seed={seed} arms={json.dumps(res['arms'], ensure_ascii=False)}\n",
                encoding="utf-8")
            print(f"done {cell} seed={seed}", flush=True)
    for seed in seeds:
        _merge_seed(cells, seed)
    if failed:
        raise SystemExit(1)


def _run_cells_parallel(a, cells, seeds):
    """Build all cell grids sequentially, then solve cells/seeds concurrently.

    Only the in-memory grids are shared/passed to worker processes; nothing is
    written to disk except the per-cell result JSONs.  Each timed solve runs in
    its own single-threaded process on a dedicated core.
    """
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from aero_gcs.experiments import runner as R
    grids = {}
    build_times = {}
    for ab, n in cells:
        cell = f"{ab}_{n}"
        t0 = time.time()
        city, cust, T, K = R.load_instance(ab, n, processes=a.grid_procs)
        grids[(ab, n)] = T
        build_times[(ab, n)] = time.time() - t0
        print(f"grid {cell} built in {build_times[(ab, n)]:.0f}s", flush=True)
    payloads = []
    meta = []
    for seed in seeds:
        for ab, n in cells:
            budget = a.budget if a.budget else R.default_budget(n)
            payloads.append((ab, n, budget, seed, grids[(ab, n)]))
            meta.append((ab, n, seed))
    n_proc = max(1, min(int(a.cells_parallel), len(payloads)))
    print(f"parallel solve mode: tasks={len(payloads)} processes={n_proc}",
          flush=True)
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_proc) as pool:
        results = pool.map(R.solve_seed_on_tensor, payloads)
    failed = []
    for res, (ab, n, seed) in zip(results, meta):
        cell = f"{ab}_{n}"
        sfx = "" if seed == 42 else f"_s{seed}"
        if "error" in res:
            print(f"FAILED {cell} seed={seed}: {res['error']}", flush=True)
            failed.append((cell, seed))
            continue
        result = {cell: {"arms": res["arms"], "times": res["times"],
                         "routes_M1": res["routes_M1"],
                         "routes_M4": res["routes_M4"]}}
        out_path = (ROOT / "results" / "logs" /
                    f"ablation4_post_{cell}{sfx}.json")
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        log_path = (ROOT / "results" / "logs" /
                    f"ablation_{cell}{sfx}.log")
        log_path.write_text(
            f"grid {cell} built in {build_times[(ab, n)]:.0f}s\n"
            f"seed={seed} arms={json.dumps(res['arms'], ensure_ascii=False)}\n",
            encoding="utf-8")
        print(f"done {cell} seed={seed}", flush=True)
    for seed in seeds:
        _merge_seed(cells, seed)
    if failed:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="",
                    help="optional comma list of seeds; builds each cell grid "
                         "once in memory and solves all listed seeds sequentially")
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--grid-procs", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=1,
                    help="车间并发格数 (默认 1=顺序, 与正式日志协议一致; "
                         "墙钟预算使 anytime 结果对 CPU 争用敏感, 勿高并发)")
    ap.add_argument("--cells", default="", help="optional comma list like sg_60,sz_60")
    ap.add_argument("--cells-parallel", type=int, default=1,
                    help="if >1, build all cell grids first then solve all "
                         "cell/seed tasks with this many worker processes "
                         "(each timed solve is single-threaded)")
    a = ap.parse_args()
    sfx = "" if a.seed == 42 else f"_s{a.seed}"
    cells = CELLS
    if a.cells:
        want = set(a.cells.split(","))
        cells = [(ab, n) for ab, n in CELLS if f"{ab}_{n}" in want]
    # LPT: launch the longest (120-node) cells first for tight packing
    cells = sorted(cells, key=lambda x: (-x[1], x[0]))
    if a.seeds:
        seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
        if int(getattr(a, "cells_parallel", 1)) > 1:
            print(f"parallel-cells mode: cells={len(cells)} seeds={seeds} "
                  f"proc={a.cells_parallel}", flush=True)
            _run_cells_parallel(a, cells, seeds)
        else:
            print(f"shared-grid mode: cells={len(cells)} seeds={seeds}", flush=True)
            _run_shared_grid(a, cells, seeds)
        return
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
