# Project manifest (final online-certificate release)

Working tree root: `E:\project_2_uav_continuous_height`. The final
gap-closure and release audit is `docs/audit/gapfix_report.md`. The release is
maintained in Git; the supplementary gallery/films are published separately at
<https://wenye9556.github.io/aero-gcs-supplementary/> (local build snapshot in
`supplementary_site/`, excluded from the main repository).

## Canonical evidence (`results/logs/`)
- `large_instance_certificates.json` — **single source of truth** for the nine
  online `open_interval` certificates (SG/SZ/SH × 60/90/120 nodes). Contains
  LB, UB, gap, route sequences, replay validation, online query/time counts,
  depth-flow stage values, historical eager baseline and summaries.
- `continuous_oracle_validation.json` — 108-query 60-node arc study: PAVA height-layer planner
  feasibility/energy reduction and CVB+ vs earlier cut.
- `verify_online_{sg,sz,sh}10.json` — Held–Karp exact DP on 10-customer
  instances (visibility-height fast oracle at realized suffix loads).
- `gurobi_{sg,sz,sh}_10_600s.json`, `small10_ours.json` — historical 21-anchor
  SOS2 model Gurobi comparison and our finite-table interval.
- `planner_ablation.json`, `obstacle_cut_ablation.json` — 108-query sample and
  earlier cut baseline used by the validation script.
- `p5_lambda2_channels.json`, `p3_2d3d_{sg,sz,sh}_90.json` — historical
  planar-vs-3D matched-hover diagnostic (used only in the historical paragraph
  and F1); not online certificates.
- `ablation4_post.json`, `ablation4_post_s43.json`, `ablation4_post_s44.json`,
  `replication_seeds.json` — historical 21-anchor eager planner-cost campaign.
- `instance_geometry_audit.json` — geometry repair audit.
- `results/archive/legacy_best_routes.json` — route-only warm-start sequences
  from the historical campaign; no energies or trajectories are reused.

Removed during finalization: temporary per-instance merge logs, older route
archive duplicates, superseded audit working documents, per-cell
ablation/p5 duplicates, run stdout logs, old p4 energy-channel / p6 matched-pair
families, old model/physics ablation logs, old 60-node Gurobi logs, superseded
cut/universal tables not cited by the final paper, caches, LaTeX auxiliaries and
`_work/`.

## Production code (`src/aero_gcs/`, `scripts/`)
- `online.py` — `OnlineArcOracle`; query-time trajectory synthesis, per-query
  memoization, lazy geometry. Legacy eager builders are isolated historical
  baselines and are not called by the production path.
- `trajectory.py`, `layered_paths.py`, `fast_height.py`, `height_profile.py` —
  height-layer candidates, PAVA/LP profile solvers, T-2 realization and
  clearance validation.
- `certified_bounds.py` — CVB+ continuous-path lower bound (all-local height
  threshold, bevel inner sets, conservative geodesic, pitch-aware split branch
  LP with terminal pure-vertical decomposition).
- `depth_flow_bounds.py` — online ordered depth-flow certificate with 41
  payload anchors, on-demand analytic W-adaptive branch lower bounds (plus
  mandatory endpoint clearance-window verticals), certified payload-slope tilted
  lazy affine-floor underestimators, binary-MILP-separated rounded-capacity cuts,
  and one lazy CVB+ support-refinement round on empty return arcs and selected
  support arcs.
- `engine.py` — branch-and-price engine and dual-channel cost theory.
- `scripts/certify_large_continuous.py` — canonical nine-instance certificate
  production; `scripts/make_online_certificate_figure.py` — F7.
- `scripts/verify_online_small.py`, `run_continuous_oracle_validation.py`,
  `planner_ablation.py`, `run_obstacle_cut_ablation.py`, `run_online_lazy.py`,
  `run_single.py`, `run_ablation_all.py`, `aggregate_replication.py`,
  `p5_lambda2_channels.py`, `run_2d_all.py`, `merge_p5.py`, `p3_from_p5.py` —
  validation/historical evidence drivers; `scripts/make_hazard_schematics.py`
  generates the two original hazard schematics.
- `scripts/audit_release.py` — clean-release + online-compliance + certificate
  consistency audit; `scripts/check_online_consistency.py` — table/PDF check.
- `src/aero_gcs/experiments/runner.py` — legacy experiment helpers used only
  by historical validation drivers; not used by the canonical depth-flow path.

## Manuscript and supplement (`paper/`)
- `manuscript.tex` / `manuscript.pdf` — 34-page English main manuscript
  (four groups A–D, 13 theorem statements, 6 tables, 4 figures incl. F7).
- `manuscript_zh.tex` / `manuscript_zh.pdf` — 34-page Chinese version, synchronized.
- `supplementary_material.tex` / `supplementary_material.pdf` — 19-page
  supplement with full proofs (A–D), validation and historical evidence.
- `references.bib`, `highlights.tex/pdf` (5 items ≤85 chars),
  `cover_letter.tex/pdf`, `title_page.tex/pdf`,
  `declaration_of_interest.tex/pdf`.
- `figures/`: `figure1.png` (scenario), two original author-created hazard
  schematics `drone_{aaib_london,yancheng_facade}.jpg`,
  `F1_2d_fatal_failure.{png,svg}` (historical 2D diagnostic),
  `F7_online_certificates.{png,svg}` (canonical intervals).

## Submission package (`EJOR_submission/`)
Built with the `journal-submission-package` EJOR profile:
- `submission_meta.json`, `manuscript.tex/pdf`, `supplementary_material.tex/pdf`,
  `references.bib`, `Highlights.tex/pdf`, `Cover_Letter.tex/pdf`,
  `Title_Page.tex/pdf`, `Declaration_of_Interest.tex/pdf`.
- `UPLOAD_PACKAGE/00_投稿清单_MANIFEST.md`, `01_Manuscript`, `02_Manuscript_LaTeX_Source.zip`,
  `03_Highlights`, `04_Cover_Letter`, `05_Title_Page_with_Author_Details`,
  `06_Declaration_of_Competing_Interest`, `07_Figures_for_EM_upload`,
  `08_Supplementary_Materials` (+ zip).

## Tests (`tests/`)
`test_online_oracle.py`, `test_trajectory.py`, `test_instance_geometry.py`,
`test_frontier_kernel.py`, `test_dominance_rounding.py`,
`test_exact_pricing_small.py`, `test_height_profile.py`, `test_entry_cuts.py`,
`test_layered_paths.py`, `test_fast_height.py`, `test_certified_bounds.py`,
`test_depth_flow_bounds.py`, `test_online_compliance.py`.

## Audit / traceability (`docs/audit/`)
- `gapfix_report.md` — final gap-closure results, algorithmic changes,
  verification record and residual limitations.
- `docs/theory/continuous_3d_path_oracle.md`, `cut_generation_derivations.md`,
  `dominance_rounding_proof.md` — supporting/derivation notes (older tensor-era
  details are superseded by the supplement and the four-group statements).
- `docs/theory/continuous_height_derivation.md` and `height_profile_notes.md`
  were deleted as superseded (see final report); production docstrings point to
  the Supplementary Material instead.

## Release hygiene
- Removed the six unused `p3_2d3d_*_{60,120}.json` logs (only the `_90` cells
  are used by the paper/F1); removed obsolete scripts that wrote superseded
  `model_experiments_v2`, `innovation_model_ablation`,
  `cut_generation_validation` or `universal_lb_validation` logs, and the dead
  F2–F6 figure module.
- `supplementary_site/` is a local build snapshot of the separate Pages
  repository and is gitignored in the main repository; it contains the final
  EN/ZH 90 s films, rebuilt viewers, S2 dispatch JSON and source build chain.
- `NOTICE.md`, `CITATION.cff`, `data/README.md` record licence/ODbL scope and
  citation metadata.
