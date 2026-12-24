# Project file manifest (single canonical copy of every artifact)

## Source (`src/aero_gcs/`)
- `constants.py` — physical, aerodynamic, battery, scenario and fleet constants (SSOT).
- `physics.py` — BEMT power model, frozen 20-plane affine envelope and W-adaptive interval-certified branch envelope, 3D clearance geometry (`TangentOracle3D`).
- `trajectory.py` — **height-layered continuous-height trajectory oracle** (`VisibilityHeightPlanner`, `TrajectoryResult`); the default `candidate_mode="height_layers"` mode searches all critical roof layers with lifted endpoints, buffered visibility raster and exact PAVA/T-2 profiles, while retaining legacy direct/tangent/layered candidates and fast analytic profiles for ablation baselines; exact breakpoint clearance validation, explicit 3D polylines/height profiles, and 3D solid-prism validation helper.
- `layered_paths.py` — **height-layered horizontal path candidates**: clearance rasterization with endpoint-covering ("lifted") footprint exemption, buffered active-cell raster, exact endpoint attachment and strict visibility string-pulling, Numba grid-\(A^*\) kernel.
- `fast_height.py` — **PAVA/taut-string exact dual solver** for the continuous-height profile LP (machine-precision equivalent to the LP, ~1 ms warm).
- `certified_bounds.py` — **certified continuous-path lower bounds**: all-local height-threshold disjunction, inward bevel inner footprints, conservative fast geodesic, mandatory terminal vertical decomposition LP.
- `online.py` — **online arc-energy oracle** (`OnlineArcOracle`; default `height_layers` with exact PAVA/LP profile and all candidates; `visibility_height` and `legacy` retained for ablations; explicit `evaluate_trajectory`), coarse online lower-bound warm cache, in-memory grid builder, matched-hover planar grid, path-independent lower-bound grid. No offline `.npy` tensor is stored or loaded.
- `height_profile.py` — continuous-height convex problem (`psi**`, clearance LP, endpoint vertical maneuvers, T-2 two-slope physical realization, polyline clearance extraction with boundary-safe windows).
- `cuts.py` — obstacle/energy-aware entry-arc rounded capacity cuts, parametric min-cut + local-search separation, arc-additive cut penalty matrices, and the SRI-3 cut helpers (exact state-augmented DP in `engine.py`, additive surrogate, admissible relaxation); default-off in the engine.
- `engine.py` — branch-and-price engine (RMP, pricing DP/A*, frontier Pareto kernel, certificates, LNS/monotone kernel); `OracleArcCosts` implements the dual-channel lazy oracle (exact trajectory costs for columns/UB; admissible floor-anchor lower-bound table for DP/Farley, tightened lazily by queried rows).
- `paths.py` — canonical project paths.
- `experiments/runner.py` — experiment driver (`selfcheck/run/ablation/model/p3/p4`).
- `experiments/figures.py` — paper figure renderer F1–F5 from `results/logs` (writes `paper/figures`); F6 is rendered by `scripts/p6_make_figure.py`.

## Scripts (`scripts/`)
- `run_single.py` — single-instance online-planner solve (in-memory grid mode).
- `run_online_lazy.py` — single-instance solve with the lazy dual-channel online trajectory oracle and optional coarse-knot lower-bound warm cache.
- `run_ablation_all.py` — 9-cell M1–M4 ablation campaign + merge; `--seeds` with `--cells-parallel` builds each cell's deterministic in-memory grid once and solves independent cell/seed tasks in dedicated single-threaded processes without persisting any tensor.
- `aggregate_replication.py` — aggregate the multi-seed ablation campaign (seeds 42/43/44) into per-cell mean/range replication stats (`results/logs/replication_seeds.json`).
- `p5_lambda2_channels.py`, `merge_p5.py`, `p3_from_p5.py`, `run_2d_all.py` — matched-hover 2D re-solve, 3D replay/channel decomposition, F1 data.
- `run_model_all.py` — parallel P1/P2/P5 physics experiments.
- `run_p6_all.py`, `p6_matched_pair.py`, `p6_matched_summary.py`, `p6_make_figure.py` — matched-pair replays, summary and F6.
- `bench_gurobi.py`, `small10_solve.py` — commercial-solver comparison protocol on 10/60-node instances.
- `verify_online_small.py` — independent Held–Karp/subset-DP exact verification that queries the online trajectory oracle directly at realized suffix loads on 10-node instances.
- `verify_universal_lb.py` — obstacle-blind W-adaptive affine versus obstacle-disjunctive height-threshold cut and strengthened CVB universal lower-bound validation on 10-node instances (floor-anchor interpolation).
- `run_cut_validation.py` — deterministic SG60 root cut-generation diagnostic (entry-arc and SRI-3 separation, cut-augmented RMP, exact state-augmented pricing).
- `run_obstacle_cut_ablation.py` — route-level 10-node + arc-level 60-node obstacle-disjunctive height-threshold cut lower-bound ablation.
- `run_continuous_oracle_validation.py` — validates the height-layered oracle and the new certified continuous-path bound on the deterministic 108-query 60-node sample and the 10-customer route replays (`results/logs/continuous_oracle_validation.json`).
- `run_model_ablation.py` — route-level obstacle/height-layer model ablation (P0 planar matched-hover vs P2 visibility/height-layer planner on three 60-node cities; optional P1 legacy-branch arm, with arc-level legacy ablation in `planner_ablation.json`).
- `repair_instance_geometry.py` — deterministic geometry audit/snapping of customers out of solid LOD1 prisms.
- `planner_ablation.py` — sampled-arc planner component ablation (legacy / fast layers / LP).
- `fill_tokens.py`, `update_paper_ablation.py`, `update_paper_2d.py`, `update_paper_p6.py` — deterministic paper number back-fill helpers.
- `finalize_after_runs.py` — downstream orchestration helper.
- `audit_release.py` — clean-release audit (no offline tensors/temp files, required logs/figures present).

## Data (`data/instances/`)
- `{singapore_marinabay,shenzhen_futian,shanghai_lujiazui}_{10,60,90,120}nodes.json` — the 12 benchmark instance files after geometry audit (see `results/logs/instance_geometry_audit.json`).

## Results (`results/logs/`)
- Four-arm ablation: `ablation4_post.json` (seed 42), `ablation4_post_s43.json`, `ablation4_post_s44.json`, and the aggregated three-seed summary `replication_seeds.json`.
- Online exact verification: `verify_online_{sg,sz,sh}10.json`; universal lower-bound validation (obstacle-blind W-adaptive affine and height-threshold obstacle cut): `universal_lb_validation.json`; cut-generation diagnostic: `cut_generation_validation.json`; obstacle-cut arc ablation: `obstacle_cut_ablation.json`; route-level model ablation: `innovation_model_ablation.json`.
- 2D matched-hover: `p5_lambda2_channels.json`, `p3_2d3d_*.json`.
- Channel decomposition: `p4_energy_decomposition.json` + `p4_routes/`.
- Matched pairs: `p6_matched_*.json`, `p6_matched_summary.json`.
- Physics panels: `model_experiments_v2.json`.
- Commercial solver: `gurobi_*.json`, `small10_ours.json`.
- Geometry audit: `instance_geometry_audit.json`.
- Planner ablation: `planner_ablation.json`.
- Continuous oracle validation: `continuous_oracle_validation.json` (new height-layered planner vs old planner on 108 queries, new certified bound gaps, 10-customer route replays).

## Paper (`paper/`)
- `manuscript.tex` / `manuscript.pdf` — main manuscript (EJOR format).
- `manuscript_zh.tex` / `manuscript_zh.pdf` — complete Chinese version of the manuscript.
- `supplementary_material.tex` / `supplementary_material.pdf` — Supplementary Material (proofs, verification, tables).
- `references.bib`.
- `figures/` — F1–F6, figure1, crash photos.
- `cover_letter.tex`, `highlights.tex`, `title_page.tex`, `declaration_of_interest.tex`.

## Submission package (`EJOR_submission/`)
- `UPLOAD_PACKAGE/00_投稿清单_MANIFEST.md` — numbered upload checklist.
- `UPLOAD_PACKAGE/01–08` — manuscript, source zip, highlights, cover letter, title page, declaration, figures, supplementary materials.
- Root copies and `submission_meta.json` for regeneration via the journal-submission-package skill.

## Tests (`tests/`)
- `test_online_oracle.py`, `test_trajectory.py`, `test_instance_geometry.py`, `test_frontier_kernel.py`, `test_dominance_rounding.py`, `test_exact_pricing_small.py`, `test_height_profile.py`, `test_entry_cuts.py`, `test_layered_paths.py`, `test_fast_height.py`, `test_certified_bounds.py`.

## Documentation (`docs/theory/`)
- `continuous_height_derivation.md`, `dominance_rounding_proof.md`, `height_profile_notes.md`, `cut_generation_derivations.md`, `continuous_3d_path_oracle.md`.
