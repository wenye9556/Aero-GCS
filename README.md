# Aero-GCS: Certified Energy Routing of Urban Drone Delivery Fleets in 3D Airspace

Code, instances, and reproduction artifacts for the manuscript
"Certified Energy Routing of Urban Drone Delivery Fleets in Three-Dimensional
Airspace: A Branch-and-Price Framework with an Online Trajectory Oracle".
Arc costs are synthesized **online at query time** by the Height-Layered
Continuous-height Oracle (HLCO), which returns explicit clearance-validated
continuous-height trajectories and payload-dependent BEMT energy from static
city geometry; no offline trajectory or energy table is stored.

## Key features

- **Height-Layered Continuous-height Oracle** (`src/aero_gcs/trajectory.py` +
  `layered_paths.py` + `fast_height.py` + `height_profile.py` + `online.py`):
  each `(i, j, payload)` query enumerates all critical roof-clearance layers
  with lifted endpoints (endpoint-covering footprints exempt from the lateral
  raster), buffered visibilities, Numba grid-\(A^*\), strict visibility
  string-pulling, and exact PAVA/taut-string height profiles
  (`fast_height.py`, ~1 ms warm, machine-precision equivalent to the full LP).
  Every candidate is evaluated; clearance is validated at every breakpoint,
  realized segment endpoint, dense sample and against solid prisms, and the
  oracle returns an explicit 3D waypoint polyline, realized height profile,
  branch, clearance margin and energy.  On the deterministic 108-query 60-node
  sample this reduces feasible arc energy by a mean 21.8% (max 94.5%) and cuts
  the mean certified continuous-path gap from 7.27% to 5.38% (108/108
  admissible; one outlier 30.8%), documented in
  `results/logs/continuous_oracle_validation.json`.  The historical
  `candidate_mode="legacy"` / `visibility_height` modes remain available for
  the ablation baselines.  No `.npy` trajectory/energy tensor is stored or loaded.
- **Dual-channel lazy oracle** (`OracleArcCosts` in `engine.py`): columns, RMP
  objective, battery gates and incumbents use exact online trajectory queries
  at realized suffix loads; completion bounds, A* heuristics and Farley/DP
  certification use an admissible floor-anchor lower-bound table (optionally
  warmed at a coarse set of payload knots from the same oracle and tightened
  lazily by queried rows).  `scripts/run_online_lazy.py` runs the lazy path;
  `scripts/run_single.py` uses the online planner in solve-time grid mode.
- **Optional cut layer** (`src/aero_gcs/cuts.py`, `docs/theory/cut_generation_derivations.md`):
  obstacle/energy-aware entry-arc rounded capacity cuts with arc-additive
  pricing, cut-aware Farley certification, SRI-3 cuts with a state-augmented
  exact pricing DP for small active pools plus an admissible cut relaxation
  fallback, and parametric min-cut/local-search separation.  A rigorous
  W-adaptive interval-certified affine envelope with certified continuous-path
  bounds is used in validation: the new `certified_bounds.py` combines the
  all-local height-threshold disjunction, inward bevel inner footprints, a
  conservative fast geodesic, and the mandatory terminal-vertical
  decomposition (raised e.g. SH 41→40 q=1 from 5.96 to 7.92 kJ; 108/108
  admissible, mean gap 5.38% vs 7.27% old on the 60-node arc sample).
  Engine flags `enable_entry_cuts` / `enable_sri` are opt-in and default off.
- **Innovation-oriented ablation logs**: route-level obstacle/height-layer model
  ablation across the three 60-node cities (P0 planar matched-hover vs P2
  online visibility/height-layer planner; P1 legacy-branch arc-level ablation)
  and obstacle-cut arc-level ablation are written
  to `results/logs/innovation_model_ablation.json` and
  `results/logs/obstacle_cut_ablation.json`.
- **Theory fixes** (`docs/theory/`):
  - backward suffix-load label state `g_i` and correct Pareto dominance
    (`g1 <= g2`, `rc1 <= rc2`, `E1 <= E2`, `M1 subset M2`);
  - proofs of dominance, energy pruning, floor-quantization/interpolation
    lower bounds and ng-relaxation validity;
  - consistent payload/depot-return equations in the MINLP (Section 3.6);
  - explicit guarantee scope: class-exact model certificates, realizable
    upper bounds, and the universal W-adaptive affine and height-threshold obstacle-cut lower bound for continuous paths.
- **2D benchmark with matched hover accounting**: the planar reference model
  now uses the same pre-release hover term and release convention as the 3D
  model, isolating vertical-routing effects.
- **Independent verification** (`scripts/verify_online_small.py`,
  `scripts/verify_universal_lb.py`, `tests/`): exact small-instance
  pricing/partition checks that call the online oracle directly at realized
  suffix loads, dominance/rounding stress tests, online-oracle parity/unit
  tests, and trajectory-planning/clearance tests.

## Layout

```
src/aero_gcs/
  constants.py      physical/aerodynamic/battery constants (SSOT)
  physics.py        BEMT power, affine envelope, 3D clearance geometry
  trajectory.py     online visibility/height-layer trajectory planner
  layered_paths.py  critical-height layered raster/grid-A* candidates + lifted endpoints
  fast_height.py    exact PAVA/taut-string continuous-height profile solver
  certified_bounds.py continuous-path lower bounds (all-local threshold + split LP)
  height_profile.py continuous-height LP, T-2 realization, polyline clearance
  online.py         online arc oracle + coarse warm cache + planar/lower grids
  engine.py         branch-and-price / pricing / certificates / LNS / dual-channel costs
  paths.py          canonical project paths
  experiments/
    runner.py       experiment driver (run / ablation / model / p3 / p4)
    figures.py      paper figure renderer (F1-F5)
scripts/            experiment, verification, figure and packaging entry points
tests/              unit/regression/verification tests
data/instances/     three cities x {10,60,90,120} node instances
results/logs/       canonical evidence JSONs produced by the pipeline
paper/              revised manuscript, supplement, references, figures
docs/               theory proofs and protocol notes
```

## Quick start

```bash
set PYTHONPATH=src
python -m aero_gcs.experiments.runner selfcheck
python scripts/run_single.py --city shanghai_lujiazui --nodes 60 --budget 500
python scripts/run_online_lazy.py --city singapore_marinabay --nodes 10 --K 2 --budget 20 --warm-knots 5
python scripts/verify_online_small.py --city singapore_marinabay --nodes 10 --K 2
python scripts/run_continuous_oracle_validation.py
python scripts/repair_instance_geometry.py
python scripts/run_ablation_all.py --seeds 42 --cells-parallel 3 --grid-procs 16
# (builds each cell's deterministic in-memory 21-anchor grid sequentially, then
#  solves independent cell/seed tasks with 3 single-threaded workers; each timed
#  solve gets a dedicated core, no offline tensor is written or read)
# multi-seed replication (seed-suffixed outputs, canonical seed-42 files untouched):
#   python scripts/run_ablation_all.py --seeds 43,44 --cells-parallel 3 --grid-procs 16
#   python scripts/aggregate_replication.py
python scripts/run_2d_all.py
python scripts/p3_from_p5.py
python -m aero_gcs.experiments.runner p4
python -m aero_gcs.experiments.figures
python scripts/planner_ablation.py
python scripts/audit_release.py
```

`run_single.py` builds the in-memory online cost grid and solves; `run_online_lazy.py`
uses the dual-channel lazy oracle (optionally with a parallel 5-knot lower-bound
warm cache) and reports oracle query counts. The online-planner exact
verification is run with `scripts/verify_online_small.py`.
