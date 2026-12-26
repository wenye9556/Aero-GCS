# Final gap-closure and release audit report

**Canonical working tree:** `E:\project_2_uav_continuous_height` (single canonical editing copy; old copies have been removed).
No git commit or push was performed.

## Outcome

Nine valid `open_interval` certificates for the unrestricted continuous model are produced by the online ordered-payload depth-flow certificate with a certified payload-slope tilt and one lazy CVB+ support-refinement round. Gaps are **3.59%–6.07% (mean 4.93%, median 5.15%)**, compared with 4.96%–7.76% (mean 6.51%) in the previous release and 18.90%–27.36% in the earlier candidate release. Both internal targets are met: maximum gap ≤ 8% and mean gap ≤ 6%.

| Instance | LB (kJ, outward) | UB (kJ, outward) | Gap | Oracle q. | DF q. | CVB+ q. | Cuts | t_LB (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SG60 | 912.75 | 948.23 | 3.74% | 64 | 130331 | 6079 | 111 | 311.2 |
| SG90 | 1351.82 | 1414.36 | 4.42% | 97 | 296192 | 9242 | 95 | 854.1 |
| SG120 | 1786.68 | 1897.34 | 5.83% | 130 | 532882 | 11650 | 94 | 1594.4 |
| SZ60 | 1022.99 | 1068.16 | 4.23% | 64 | 129151 | 7381 | 120 | 293.0 |
| SZ90 | 1443.41 | 1531.96 | 5.78% | 97 | 293700 | 9229 | 120 | 1238.7 |
| SZ120 | 1843.29 | 1951.69 | 5.55% | 131 | 524195 | 11295 | 103 | 1596.9 |
| SH60 | 1027.28 | 1065.55 | 3.59% | 64 | 129918 | 6340 | 120 | 297.2 |
| SH90 | 1485.69 | 1566.44 | 5.15% | 98 | 294768 | 9275 | 116 | 1017.5 |
| SH120 | 1894.13 | 2016.45 | 6.07% | 130 | 526694 | 13284 | 120 | 1671.5 |

Table endpoints are rounded outward to two decimals (LB down, UB up), matching the manuscript; exact endpoints are in the JSON. All 9 rows: `status=open_interval`, capacity/trajectory/battery checks true; maximum single-route energy 334.46 kJ (SZ60) < 360 kJ; minimum clearance margin recorded -1.1e-12 m, within the 1e-5 m validation tolerance. Summary: aggregate DF arc queries 2,857,831, CVB+ successful anchor raises 83,775 (134,297 attempts), refined non-return arcs 3,256, LB time 8,874.65 s, UB replay time 1,648.40 s.

## Algorithmic and mathematical changes

- **True-online ordered depth-flow certificate** (`src/aero_gcs/depth_flow_bounds.py`): 41 payload anchors; lazy on-demand analytic W-adaptive branch lower bounds (no precomputed trajectory/energy tensor, global visibility graph, obstacle lower-bound grid or solve-start anchor table; local per-query candidate geometry is built lazily); certified **payload-slope tilted affine floor** underestimators built lazily by `best_affine_floor_lazy`. The tilt uses certified derivative bounds `lambda_fl = 10` (from Theorem A3: dP/dW >= 1.5 k_bl sqrt(20) > 10.0487) and `lambda_hov = 15` (hover derivative >= 1.5 k_sum sqrt(20) > 15.31), with `T_min = max(d_xy/15, max(dz,0)/6 + max(-dz,0)/3)`; its proof is in the revised supplementary Group D and a unit test samples the derivative bounds.
- **CVB+ support refinement** is now implemented and used once in every canonical run: all empty return arcs are raised at anchor `q_0=0`, and up to 800 distinct non-return support arcs are raised at all 41 anchors by the larger of the current admissible value and the lazy CVB+ bound (at most two corridor buildings, built from raw geometry); a prefix maximum preserves monotone admissible floors. Proposition D3r (supplement) proves admissibility and monotone LP improvement; rebuilding keeps all valid cuts. The previous release used no CVB+ support refinement.
- **Rounded-capacity cuts** separated by binary MILP (up to 120 cuts, up to 12 rounds per cut phase) remain; all proof statements in Group D (`thm:D1`–`thm:D4`, `prop:D3r`, affine-floor lemma, payload-tilt inequalities, C2w endpoint cuts) are aligned with code.
- **HLCO-TG upper-bound channel** unchanged: archived route sequences (best seed per instance) are replayed through the online height-layer oracle with all-layer tangent/host-exit augmentation at realized suffix loads; no stored energies/trajectories are used.
- **SZ90** uses a finer certified 0.1 N weight-cell subdivision; all other instances use 0.5 N cells.

## Adversarial audit follow-up

Four independent subagent audits (gap-tightening analysis, code/proof audit, editorial/package audit, UB route-search prototype) were run. Their substantive findings were fixed:

- **108-query baseline:** the published 21.79% energy-reduction claim compared the height-layer planner with the minimum over all five prior configurations, not the labelled visibility-height legacy planner. The baseline is now filtered to `config=legacy`, giving mean **34.21%**, median **14.97%**, maximum **94.69%**, and **99/108** queries with >1% reduction; `continuous_oracle_validation.json`, EN/ZH text, supplement, cover letter, README and validation script were corrected.
- **Per-instance W quantization leak:** `solve()` now sets/restores the weight quantization for every instance and clears both branch-envelope and split-LP caches on change; the generator passes each instance's resolved `w_quant` and uses a per-instance override map (`sz_90=0.1`).
- **Reproducibility/schema:** the generator defaults and protocol strings now match the canonical refinement protocol; route replay validates route count, depot endpoints, uniqueness/coverage, capacity and battery; `cut_separation_rounds` reports actual attempts and keeps `cut_round_cap`; `--ub-only` recomputes the complete summary.
- **Proof/code consistency:** split definition (`V_i+V_j>0`), D2 RHS-1 cut text, affine-floor endpoint construction, N1 numerical guard, anchor count (`M=40`, 41 anchors), endpoint-offset laziness, and `C3-geodesic`/`B2c` aliases were corrected; Chinese control-character corruptions were fixed.
- **Submission polish:** EJOR keyword list now begins with official keyword `Logistics`; all three LaTeX documents use `biblatex-apa` (APA 7 reference style, biber) and compile cleanly; F1 caption sample/ratio wording corrected; cover letter competing-interest phrase removed; title page uses “Research paper” and a keyword line; data-availability wording unified; README/MANIFEST/EJOR metadata synchronized.
- **UB route search:** evaluated archived alternative seeds and an obstacle-aware surrogate local search; alternative seeds were 19–115 kJ worse and exact polish improved SG60 by only 0.064 kJ (gap 5.27%→5.26% before LB improvements), so route search was not adopted and remains a feasible-UB heuristic with no certificate role.
- **Second release-round audits (four independent subagents):** a code/artifact redundancy audit, an EN/ZH paper consistency audit, a video/supplementary-site audit and a GitHub release/security audit. Fixes: corrected the separation-round claim from "≤12 rounds" to "up to 12 rounds per pass, 12–17 observed" (EN/ZH/supplement); corrected Chinese Theorem B4(c) to exclude column generation from monotonicity; synchronized SG60 time to 311.2 s; fixed missing Chinese translations (CVB empty/forced-set conventions, D1 integer-$x$ wording, proof references C1/C2/A4 and C4, realised-load wording); fixed displayed endpoint rounding on the site (LB down, UB up); added `t_UB` column to the supplementary table; removed obsolete data/scripts (`p3_2d3d_*_{60,120}` six files, four legacy scripts, dead F2–F6 renderer); added OSM ODbL/data-README, `NOTICE.md`, `CITATION.cff` and `.gitattributes`; replaced the two third-party photos with original author-created schematics; rebuilt and re-rendered the EN/ZH 90 s films from the final canonical data; updated the GitHub Pages site and its README/manifest metadata.

## Verification

- `PYTHONPATH=src python -m pytest -q -p no:cacheprovider`: **61 passed** (final run).
- `PYTHONPATH=src python scripts/check_online_consistency.py`: PASS (outward intervals, EN/ZH table rows, control-character scan, stale-value scan, abstract 226 words, 5 highlights, metadata, PDF page counts).
- `PYTHONPATH=src python scripts/audit_release.py`: PASS after final cache/LaTeX cleanup (also ignores the separate Pages snapshot).
- PDFs: main EN 34 pages, main ZH 34 pages, supplement 19 pages; cover/highlights/title/declaration 1 page each; no unresolved references or stale result strings.
- EJOR package: source/PDF copies synchronized, all 7 figure files and the two hazard schematics synced, 01–08 upload files and both zips rebuilt; manifest page count and metadata paths updated; zip content hashes match `paper/`.
- Supplementary site: nine viewer payloads, S2, index and all nine HTML pages regenerated from `large_instance_certificates.json`; all 74 viewer routes replay to the certified UB and every page displays outward-rounded LB/UB; static link and Playwright viewer smoke checks pass. Final films: 90.8 s, 1920×1080, H.264 yuv420p + AAC, 39.9 MB (EN) and 39.4 MB (ZH), with 20/19 new SRT cues; narration/subtitle numbers match the final paper.
- Online-compliance tests verify lazy geometry, query-time trajectory synthesis, and absence of tensor/grid artifacts; production modules do not call eager tensor/grid builders.

## Residual limitations and honest scope

1. The depth-flow LP is a relaxation of integer routes; its UBs replay archived feasible route sequences (best seed per instance) without re-optimising visiting order under the height-layer oracle. The UB polishing prototype found only negligible improvements.
2. Large-instance arc bounds are analytic obstacle-blind branch bounds with certified payload-slope tilt plus one CVB+ support-refinement round on selected arcs; full obstacle-threshold CVB+ rows are not evaluated on every large-instance arc.
3. `open_interval` means a positive, unclosed bracket `LB <= Z^cont <= UB`, not a closed optimality gap; no exact continuous-path optimum is claimed.
4. The 108-query arc-sample rows in `continuous_oracle_validation.json` were restored/updated from stored validation rows and the historical planner ablation JSON; they were not re-executed in the first gap-closure session (the 61-test suite and the final consistency/audit checks were re-run). Its 10-customer route-replay block was recomputed from current exact routes and the current oracle.
5. The nine large-instance certificates were regenerated with the released code path; the final canonical JSON is the single source of truth. The supplementary site is maintained as a separate GitHub Pages repository (`aero-gcs-supplementary`) and appears locally as the gitignored `supplementary_site/` snapshot; the main repository links to it.
6. The 90 s film's single-sortie planar estimate (172.3 kJ) is a historical illustrative value whose source log hash is recorded in `supplementary_site/_src/video_pair_sg60.json`; its executed energies (228.1 / 212.3 kJ) are regenerated by the current oracle. It is labelled as a historical diagnostic, not a certificate.
