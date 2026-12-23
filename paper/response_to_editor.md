# Response to the Editor and Reviewers

Manuscript: *Certified Energy Routing of Urban Drone Delivery Fleets in Three-Dimensional Airspace: A Branch-and-Price Framework with an Online Trajectory Oracle* (revised submission)

We thank the Editor and the reviewers for the careful assessment.  The
revision addresses every point raised; below we summarize the changes and
point to the exact revised locations and verification artifacts.

## 1. Dominance rule in Eq. (45) and the pricing recursion

**Concern.** Equation (43) subtracts each delivery from the remaining payload
while Eq. (45) let a label with less remaining payload dominate one with more,
so pruning could remove feasible continuations and overstate the lower bound.

**Root cause and fix.** The implementation already builds labels backward from
the depot with a *suffix-load* state `g_i` (payload carried on the arc entering
`i`, equal to the demand of the suffix starting at `i`; extension to a
predecessor `h` gives `g_h = g_i + q_h`).  The previous manuscript instead
described a forward "remaining payload" variable `u_i = u_i - q_j` and kept the
inequality `u^1 <= u^2`, which is indeed the wrong direction.  We have removed
the forward remaining-payload variable entirely and rewritten Section 4.4.1 in
the implementation's backward suffix-load semantics.

Under suffix load, the dominance rule is
`c̄^1 <= c̄^2`, `M^1 ⊆ M^2`, `g^1 <= g^2`, `E^1 <= E^2`.
A smaller suffix load is both cheaper (arc and hover energy are nondecreasing
in load) and easier to prepend; Lemma 1 proves that every feasible prefix
completion of the dominated label can be prepended to the dominating label
with no larger reduced cost, energy, or load.  Because the bound uses the
*reversed* direction of the payload resource, the counterexample in the letter
(0.1 kg remaining vs 0.3 kg remaining) no longer applies: in the revised state
the label with 0.3 kg of suffix demand is the larger-`g` label and is dominated
by the smaller-`g` label only when that label is also no more expensive and no
more energy-consuming.

**Proofs.** Lemma 1 (dominance validity), Lemma 2 (energy-pruning validity
using relaxed energy <= true energy and monotone nonnegative energy), Lemma 3
(floor demand quantization + linear interpolation gives a pointwise arc-cost
under-estimator), Proposition 1 (ng-walk superset and μ̂ <= min exact reduced
cost), and the revised proof of Theorem 3 (decoupling legitimacy) are given in
the manuscript and in `docs/theory/dominance_rounding_proof.md`.

**Independent verification.** `scripts/verify_online_small.py` enumerates all
feasible elementary routes / solves independent subset DPs on the three
10-customer instances, querying the online oracle directly at the exact
realized suffix load with no cost table, dominance or quantization code shared
with the engine.  It verifies that the certified interval brackets the
independently computed exact optimum under the online model in every city:
SG10 [232.091, 237.575] vs exact 237.575 (2.308%),
SZ10 [251.283, 257.313] vs 257.313 (2.343%),
SH10 [286.370, 294.759] vs exact 294.674 (2.846%, UB within 0.03% of exact).
Separately, synthetic dominance/quantization stress tests and all-arc online payload
monotonicity/floor-anchor checks pass (zero quantization violations; dominance toggling
changed the pricing value by at most 3.6e-15 kJ; LP/T-2 realization and 3D solid-prism
clearance tests pass).  Running the engine on the obstacle-disjunctive branch-cut lower-bound grid
yielded valid universal continuous-path lower bounds of 173.966, 203.165 and
236.313 kJ for SG/SZ/SH, improving on the obstacle-blind affine grid values
172.648, 146.088 and 227.974 kJ while remaining below the online-model exact
optima, confirming the logical separation of planner-class and universal
bounds.  Results are in
`results/logs/verify_online_{sg,sz,sh}10.json` and
`results/logs/universal_lb_validation.json`; tests include
`tests/test_trajectory.py`, `tests/test_instance_geometry.py`,
`tests/test_exact_pricing_small.py` and `tests/test_dominance_rounding.py`.

## 2. Payload and depot-return equations in Section 3.7

Section 3.7 now uses the service-after departure payload `w_ik` consistently
with the backward pricing recursion: `w_0k` is the total demand of route `k`,
`w_jk = w_ik - q_j` on every used arc `i -> j`, return arcs are empty
(`w_ik = 0` whenever `x_i0k = 1`, charged `c_i0(0)`), and the pre-release
arrival payload at `j` equals `w_ik`.  An explicit return-energy variable
`E^ret_0k` and propagation `E^ret_0k >= E_ik + c_i0(0) - M_E(1 - x_i0k)` with
`E^ret_0k <= E_usable` have been added.  The objective, master route cost
`c_r`, and label recursion now telescope to the same expression; all original
equation labels are preserved.

## 3. Guarantee scope: precomputed trajectories vs continuous paths

The revision removes the offline trajectory tensor.  The online planner
(`src/aero_gcs/trajectory.py`, wired through `src/aero_gcs/online.py`)
synthesizes an explicit three-dimensional trajectory from static city geometry
and the BEMT model at query time: direct, tangent-visibility bypass, layered
active-obstacle candidates (with a dense-corridor grid-A* fallback), and a
continuous-height profile (convexified LP with T-2 two-slope realization or a
fast analytic feasible profile), validated pointwise against the clearance
profile.  It returns the waypoint polyline, realized height profile, branch
label, clearance margin and payload-dependent energy; no offline `.npy`
trajectory table is created or loaded.  The engine (`OracleArcCosts`) uses a
dual-channel lazy oracle: columns, the RMP objective, battery gates and
incumbents use exact trajectory queries at realized suffix loads; pricing
completion bounds, the A* heuristic and Farley/DP certification use an
admissible floor-anchor lower-bound table that is warmed at a coarse set of
payload knots from the same online oracle and tightened lazily as queries
arrive.  No all-pairs trajectory/energy tensor is persisted or loaded.

Section 3.5/4.1 and the `Guarantee Scope` subsection distinguish three objects:

1. **Declared planner-class trajectory model**: the declared planner candidates
   (direct, tangent-visibility bypass, layered active-obstacle and dense-corridor
   grid-A* candidates) with continuous-height profiles; the routing results and
   certified gaps refer to this model, with horizontal-path-class completeness
   stated as an explicit limitation.
2. **Realizable upper bounds**: explicit pointwise-clearance-verified continuous
   trajectories; these are feasible for the original continuous flight model.
3. **Universal continuous-path lower bound**: the certified affine BEMT power
   envelope uses only horizontal Euclidean distance, net altitude change and
   weight and is valid for *any* kinematically admissible continuous trajectory;
   it provides a conservative path-independent bracket, separate from the
   planner-class gap.

The previous manuscript conflated (1) and (3); this is corrected explicitly.

A deterministic geometry audit also repaired the benchmark coordinates: 65
customers across the 60/90/120-node instances that fell strictly inside solid
LOD1 building prisms were moved horizontally to the nearest point outside the
safety-margin-inflated footprints (altitude unchanged; zero affected customers
in the 10-node instances); after repair no customer lies inside a solid prism,
and the planner validates explicit 3D trajectories against the solid prisms in
addition to the horizontal clearance profile.  The audit is recorded in
`results/logs/instance_geometry_audit.json`.

Under the new online model, independent Held--Karp subset DPs that call the
oracle directly at realized suffix loads give exact optima 237.575, 257.313 and
294.674 kJ for SG10/SZ10/SH10; the lazy engine's certified intervals
[232.091, 237.575], [251.283, 257.313] and [286.370, 294.759] bracket them
(gaps 2.31%--2.85%), with far-end UB equal to the exact optimum for SG/SZ and
within 0.03% for SH.
These results are in `results/logs/verify_online_{sg,sz,sh}10.json` and are
produced by `scripts/verify_online_small.py`.

## 4. Hover time in the planar benchmark

The planar reference model now uses exactly the same pre-release hover term
`e_j^hov(w) = P_BEMT(0,0,W(w)) τ_j` and release instant as the 3D model
(new Section "Planar Benchmark with Matched Pre-Release Hover Accounting").
All nine 2D instances were re-solved and replayed through the online 3D
oracle; the counterfactual table, F1 and F3 and the channel decomposition now
separate hover from flight channels.  The revised numbers show how much of
the apparent planar error was hover bookkeeping versus genuine 3D flight
routing; all reported 2D-versus-3D comparisons use the matched convention.

## 5. Algorithmic positioning

Section 2.3 now states explicitly that branch-and-price, ng-route relaxation,
dual smoothing and LNS are established prior art, and the manuscript has been
repositioned so that the *transferable methodological contributions* lead the
abstract, the contribution list and the conclusion: (i) certified pricing under
an online physics oracle (proved suffix-load dominance, energy pruning and
floor-quantization lower bounds for load- and altitude-dependent 3D costs, plus
cut-aware Farley certificates with exact state-augmented SRI pricing); (ii) a
lazy dual-channel arc-cost oracle whose floor-anchor bound channel is proved
monotone and admissibility-preserving under lazy exact-query updates; and
(iii) an obstacle-disjunctive branch-cut lower bound valid for all
model-feasible continuous trajectories (not only the declared planner class).
A new capability table (Table 1 in Section 2) positions these against
\citet{dorling2017vehicle}, \citet{cheng2020drone}, \citet{xia2023branch},
\citet{pei2024branch}, \citet{pei2025branch} and \citet{chan2025near} along the
axes of arc-cost model, 3D obstacles / continuous height, bound-certificate
type and exactness validation, followed by three falsifiable claims (C1--C3)
that demarcate the delta relative to that prior art.  The engineering
integration (dual stabilization, ng-neighbourhoods, LNS) is described as the
vehicle for these guarantees, not the claim itself.  The A* geometry search
inside the oracle is distinguished from the customer-graph pricing A*;
SIPP-style safe-interval altitude layers appear only as layered active-obstacle
candidates for static prisms, and no claim is made of a time-expanded
dynamic-obstacle planner.

## 6. Full-scale results under the online model

All nine benchmark instances were re-solved with the online visibility/height-layer
trajectory planner (using the eager in-memory 21-anchor cost grid generated at
solve start; the dual-channel lazy oracle is exercised in the exact-verification
and lazy-interface runs); the tables, figures, abstract, and discussion now report
these recalibrated results.  The full-scale certified-performance validation yields
a mean certified gap of 6.39% for Aero-GCS versus 8.27% for the base solver (mean
tightening 1.88 percentage points, zero degradations relative to the base solver across
the nine cells); across the 27 runs of the three-seed campaign (seeds 42/43/44) the
mean falls from 7.78% to 6.28%, a mean tightening of 1.51 percentage points (max 12.08%).  Under
the matched-hover planar benchmark the 2D self-estimate underestimates executed
mission energy by 1.53--2.17 times (flight channel 3.89--6.54 times), while the
certified 3D plans save 21.0--37.7% of validated battery energy; 13 of 72 replayed
planar sorties (18.1%) breach the 360 kJ ceiling.  Matched-pair replays show planar
orders consuming 1.7--36.2% (mean 15.9%) more true 3D energy than 3D-optimized
orders.  The commercial-solver comparison on 60-node instances returns no incumbent
for Gurobi 12.0 within 500 s in any city, and its dual bound remains 21.7--23.7%
below the certified Aero-GCS lower bounds.


## 7. Obstacle-aware cut generation and cut-aware certification

We added a complete, optional cut layer.  For a customer subset `S`,
entry-arc rounded capacity cuts combine the payload bound
`ceil(d(S)/Q_max)` with an energy-footprint bound
`ceil((sum_{j in S} w_j)/(E_usable - delta))`, where `w_j` is a certified lower
bound on any arc entering `j` and `delta` is the empty return-arc bound.  Their
dual enters pricing through a load-independent arc-adjustment matrix, so the
cut-aware reduced cost remains compatible with suffix-load DP and energy
gating; the Farley certificate holds with the exact cut-enhanced minimum
reduced cost.  Separation uses obstacle-aware nearest-neighbour prefixes,
parametric s-t min-cuts and local add/remove improvement.  SRI-3 inequalities
`sum_r floor(|r cap S|/2) lambda_r <= 1` are also implemented; because they are
non-robust, we provide an exact state-augmented backward DP for a small active
pool (three states per active triple, `3^m` total) together with a proven
admissible cut relaxation and additive surrogate.  Full derivations and proof
details are collected in Section S5 of the supplement; unit tests in
`tests/test_entry_cuts.py` cover validity,
separation, dual signs, exact pricing parity, recovery, soft-slack safety and
end-to-end cut-aware brackets.  We report the master cut layer honestly: at the
deterministic SG60 root diagnostic the most violated SRI row moves the LP
objective by only +0.05% and no entry cut is violated, so the layer is
default-off in the production campaign and is presented as proved optional
machinery rather than a headline result; the obstacle-disjunctive branch cut is
the active cut mechanism in the universal bound.

For the continuous-path guarantee layer, the obstacle-disjunctive branch cut
over the certified 20-plane BEMT envelope produced a clear improvement: the
valid universal lower bounds on SG10/SZ10/SH10 increased from
172.648/146.088/227.974 kJ to 173.966/203.165/236.313 kJ (gains of 1.318,
57.077 and 8.339 kJ), staying below the exact online-model optima
237.575/257.313/294.674 kJ.  On the deterministic 108-query 60-node arc sample, the obstacle-cut lower
bound improves 84/108 queries (mean tightening +4.87%; maximum absolute tightening +7.126 kJ / 15.82% on that query, maximum relative tightening +19.01% on a different query) while
all 108 bounds satisfy `affine <= obstacle-cut <= minimum feasible planner
flight energy`; a deterministic SG60 root diagnostic
(`scripts/run_cut_validation.py`, `results/logs/cut_generation_validation.json`)
illustrates the master cut layer separately: entry-arc cuts were inactive at
that LP, while SRI-3 separation found 1,106 violated triples; the optional cut
layer is reported for transparency and certification rather than included in
the main anytime gaps.

## 8. Innovation-oriented ablation redesign

In response to the algorithmic-positioning concern, the ablation has been reorganized around the paper's own innovations rather than standard branch-and-price/LNS machinery.

**Obstacle and continuous-height model ablation (Section 5.3, Table 3).** On the three 60-node cities, with identical solver, seed, budget, fleet size and data, we compare P0 planar costs with matched pre-release hover against P2 the online visibility/height-layer planner. Every route sequence is replayed through one common online 3D oracle. P0's self-estimated objective is 1.70--2.17 times below the common 3D replay energy and 4 of its 15 routes exceed 360 kJ after replay (maximum route 556.5 kJ; SG 849.5/1442.8, SZ 860.1/1585.5, SH 859.2/1864.1 kJ self/replay). P2's self-certified UB agrees with the independent 3D replay to better than 0.02% in every city (SG 1049.1/1049.1, SZ 1154.9/1154.9, SH 1161.2/1161.2 kJ), has zero battery violations across all 15 routes, and has lower operational energy. The intermediate legacy three-branch evaluator is quantified at the arc level on the 108-query sample in Supplement S5 (mean energy ratio 0.9455 for fast layer-1 and 0.8508 for LP/T-2 relative to legacy, zero fallback/infeasibility/solid-prism violations).

**Obstacle-disjunctive cut lower-bound ablation (Section 5.4, Tables 4 and 5).** At the route level on the exact 10-customer instances the obstacle-cut grid improves the universal continuous-path lower bound from 172.648/146.088/227.974 kJ to 173.966/203.165/236.313 kJ, all below the exact optima. On the deterministic 108-query 60-node arc sample it improves 84/108 queries (mean +1.136 kJ, +4.87%; maximum absolute tightening +7.126 kJ (15.82% on that query) and maximum relative tightening +19.01% (on a different query)), with all 108 bounds satisfying affine <= obstacle-cut <= minimum feasible planner flight energy.

**Engineering validation.** The former four-arm Base/+RP/+LNS/Full table is retained as full-scale certified performance and decoupled post-processing validation (Section 5.5 and Supplement S5), not as the primary novelty axis.

## 9. Additional revision round: independent audits, corrections, and replication

Before submission we ran four independent audits (mathematical derivation
refereeing, paper-vs-log consistency checking with ~120 machine-checked
numerical claims, code-vs-derivation numerical verification with 932/932
brute-force parity checks passing, and a journal-readiness panel) and corrected
everything they raised.  The substantive changes:

1. **Proof and statement repairs.** The cut-aware Farley proof in the
   supplement carried a sign slip in the fleet-row dual term (the theorem was
   correct; the printed identity now uses y0(m-K)+y1(m-K_min) with y0<=0,
   y1>=0); the obstacle-disjunctive proposition now states its model-feasibility
   hypotheses explicitly (vortex-ring-state vertical-speed exclusion; clearance
   against d_safe-inflated footprints; D_b=infty convention for interior
   endpoints); the compact MILP in the supplement is printed in fully linear
   solvable form (big-Q pinning rows instead of a bilinear equality); the
   universal-model clause of the ng-walk proposition is now argued; and the
   beta_E energy-footprint cut states that its validity is relative to the arc
   table's cost model.
2. **Statistical corrections.** Parcel-throughput endpoints are now divided by
   the actual customer counts (59/89/119): 18.3--21.1 versus 11.4--16.6
   parcels per 360 kJ cycle (17.1--19.7 versus 21.7--31.6 kJ per parcel).  The
   108-query cut-ablation table now pairs the maximum-gain query with its own
   percentage (15.82%) and reports the maximum relative tightening (+19.01%)
   separately; the mean +4.87% is labelled as a mean per-query ratio.  The
   conclusion's "5.56x worst individual arcs" is corrected to a city-mean
   per-arc ratio.
3. **Pricing-DP robustness fix (audited CRITICAL).** Demands that floor to
   zero on a load-grid step create same-level transitions that a single
   vectorized DP sweep can miss when chained; all three pricing DPs now iterate
   each load level until no entry changes (bounded by Z+1 rounds, where Z is
   the number of zero-step nodes on the grid; Z=0 reduces to the legacy single
   sweep), restoring provable admissibility for arbitrary q_i >= 0.
   Verified against brute-force enumeration on synthetic two-zero-demand
   instances (DP value equals the elementary minimum exactly).
4. **Replication.** The full-scale campaign is now run with three random seeds
   across all nine cells; certified gaps are reported as mean with range
   (`results/logs/replication_seeds.json`), replacing single-run claims.
5. **Repositioning and packaging.** Title now reads "Certified Energy Routing
   ..."; the contribution list is led by the three transferable methodological
   results; the capability table and falsifiable claims C1--C3 are added to
   Section 2; internal repository paths are removed from the submission text;
   and the code, instances, and one-command reproduction scripts are publicly
   available rather than on request.
6. **Final editorial pass.** The abstract was rewritten to 220 words with a
   plain problem-gap-method-results structure; Sections 3--5 were reorganized
   for readability (planner procedure, guarantee scope, oracle channels,
   pricing recursion, ablations); all five result figures were regenerated
   from the current logs; and the front-matter declarations were aligned with
   the EJOR submission.
7. **Scope and formulation clarifications.** The manuscript now states
   explicitly that the nine-cell campaign uses the 21-anchor piecewise-linear
   planner-cost model (with the load-exact lazy oracle reserved for the
   10-customer verification, where the two optima differ by 3--6 J), describes
   the terminal-pad clearance convention, defines `LB_tree` as the minimum over
   open nodes and the incumbent, and states the root-snapshot/no-slack
   hypotheses of the fine-grid decoupling theorem. The zero-step load-grid DP
   closure was corrected to `Z+1` sweeps for arbitrary nonnegative demands and
   covered by a regression test.
