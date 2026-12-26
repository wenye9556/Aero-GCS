# Cut-generation derivations for Aero-GCS

This note records the valid inequalities, pricing/certification identities, and
obstacle-cut lower bounds implemented in `src/aero_gcs/cuts.py` and
`src/aero_gcs/engine.py` (default-off flags preserve the original branch-and-price
behaviour).  All inequalities below are valid for **integer** selections
`lambda_r in {0,1}` of energy-feasible routes.  No optimality claim is made for
continuous trajectories beyond the stated lower-bound relaxations.

Notation: depot `0`, customers `N={1..N}`, route `r=(0,i_1,...,i_m,0)`,
payload demand `q_i >= 0` (integer grams in code), vehicle capacity `Q_max`
(1019 g), battery limit `E_usable=360 kJ`, route cost
`c_r=sum_{(u,v) in r} c_hat_{uv}(w)` with pre-release payload and folded hover.
The master problem is

```
min  sum_r c_r lambda_r
s.t. sum_{r∋i} lambda_r = 1        (i in N)
     K_min <= sum_r lambda_r <= K
     lambda_r in {0,1}.
```

## 1. Entry-arc rounded capacity cuts

For `S subseteq N`, `S != empty`, let `entry_S(r)` be the number of arcs of `r`
entering `S` from outside `S` (`u notin S, v in S`; the depot is outside `S`).
Define `d(S)=sum_{i in S} q_i` and

```
beta_Q(S) = ceil( d(S) / Q_max ).
```

### Proposition 1 (validity)

Every integer feasible route selection satisfies

```
sum_r entry_S(r) lambda_r >= beta_Q(S).
```

Proof. Let `R_S={r: lambda_r=1, r∩S != empty}`. The selected routes partition
`N`, so they partition `S` and `sum_{r in R_S} d(r∩S)=d(S)`. Each route obeys
`d(r∩S) <= d(r) <= Q_max`; hence `|R_S| >= ceil(d(S)/Q_max) = beta_Q(S)`. Every
route starts/ends at the depot outside `S`, so every `r in R_S` must enter `S` at
least once: `entry_S(r) >= 1`. Therefore
`sum_r entry_S(r) lambda_r >= sum_{r in R_S} lambda_r = |R_S| >= beta_Q(S)`.
QED.

The inequality is not redundant in the fractional route LP.  Example: three
customers with `q_i=0.4 Q_max` and three pair routes `{1,2},{2,3},{1,3}` with
`lambda=0.5` each cover every customer once and are capacity-feasible, but
`entry_S(r)=1` per route gives LHS `1.5 < beta_Q(S)=2`.

The left-hand side is **arc-additive**: for a dual multiplier `alpha_S >= 0`
of the lower-cut row, define the source-first arc penalty matrix

```
P[u,v] = sum_{S: u notin S, v in S} alpha_S,    Delta_route(r)=sum_{(u,v) in r} P[u,v].
```

Then `Delta_route(r)=sum_S alpha_S entry_S(r)`, and the cut-augmented reduced
cost is

```
rc_r = c_r - sum_{i in r} pi_i - sigma - Delta_route(r).
```

The cut dual is independent of payload, so load monotonicity and floor-anchor
admissibility are preserved.  `Arccosts.cost` remains the true cost/energy table;
the overlay is only used in pricing reduced-cost arithmetic and energy gates keep
using the uncut table.

### Proposition 2 (cut-aware Farley bound)

Let `z_RMP` be the optimal value of the RMP with valid entry cuts included, no
artificial slack active, and suppose

```
mu_hat <= min_{r in Omega_E} rc_r
```

with `rc_r` evaluated with the duals `(pi,sigma,alpha)` of the cut-augmented RMP.
Then

```
LB = z_RMP + K * min(0, mu_hat) <= Z_IP^*.
```

Proof. Let `y_0 <= 0` and `y_1 >= 0` be the duals of the fleet rows
`sum_r lambda_r <= K` and `sum_r lambda_r >= K_min`, so `sigma = y_0 + y_1`
and `z_RMP = sum_i pi_i + K y_0 + K_min y_1 + sum_S alpha_S beta_Q(S)` (no
artificial slack active). For any integer feasible `lambda^*` with
`m = sum_r lambda_r^* in [K_min, K]` (note `m >= K_min >= 1`), substituting
the definition of `rc_r` gives

```
sum_r c_r lambda_r^* = sum_i pi_i + sigma m
                    + sum_S alpha_S entry_S(lambda^*)
                    + sum_r rc_r lambda_r^*.
```

Rearranging against `z_RMP`,

```
sum_r c_r lambda_r^* - z_RMP
 = y_0 (m - K) + y_1 (m - K_min)
 + sum_S alpha_S (entry_S(lambda^*) - beta_Q(S))
 + sum_r rc_r lambda_r^*.
```

The first term is nonnegative (`y_0 <= 0`, `m <= K`), the second nonnegative
(`y_1 >= 0`, `m >= K_min`), the third by cut validity, and the last is at
least `m mu_hat` (using `rc_r >= mu_hat` and `m >= 1`), which for
`mu_hat <= 0` is at least `K mu_hat = K min(0, mu_hat)`. Hence
`Z_IP^* >= z_RMP + K min(0, mu_hat)`. The identity extends verbatim when SRI
rows are present: their contribution
`-sum_k p_k sum_r gamma_k(r) lambda_r^* >= -sum_k p_k` by SRI validity enters
as a further nonnegative correction, and any active elastic slack disables
bound sampling (Section 3). QED.

### Separation

For fractional `lambda`, define arc flow `X[u,v]=sum_r lambda_r 1[(u,v) in r]`
and directed exits/entries `x^+(S)`.  For closed depot routes the entries and
exits of any subset agree, `x^+(S)=x^-(S)`, so the min-cut objective
`x^-(S)+mu*d(N\S)` equals `x^+(S)-mu*d(S)+mu*d(N)` up to a constant.  Violated
subsets are sought by
(a) obstacle-aware nearest-neighbour prefixes using the planner's mid-load
symmetric arc-cost matrix, (b) parametric s-t min-cuts that minimize
`x^+(S)-mu*d(S)` over all subsets (source-to-customer arcs `mu*q_i`, customer
graph arcs `X[u,v]`, sink at the depot), and (c) local add/remove improvement.
Because validity is independent of how `S` is found, heuristic separation is
safe.  No violated entry-capacity cut was found at the tested SG60/SH60 root
fractional LPs; the separation is nonetheless verified on a known fractional
counterexample in `tests/test_entry_cuts.py`.

## 2. Energy-footprint strengthening

For a certified admissible arc lower-bound table `M` (exact online grid in eager
mode, or floor-anchor lower bound in lazy mode), define

```
w_j = min_{u != j} M[u,j,q_j]          (folded flight+hover lower bound)
delta = min_{v in N} M[v,0,0]          (empty return-arc lower bound)
beta_E(S) = ceil( (sum_{j in S} w_j) / (E_usable - delta) ).
```

Validity of `beta_E` is relative to the cost model defined by `M`: an
admissible table yields a bound valid for the unrestricted
continuous-trajectory model, while the eager online-planner table (planner
trajectory energies) yields a bound valid for the declared planner-class model
that underlies the certified gaps; the universal bracket of Section 4 uses
only certified admissible tables.

### Proposition 3 (validity)

Every integer feasible route selection satisfies
`sum_r entry_S(r) lambda_r >= beta_E(S)`.

Proof. In a route, the pre-release payload of the arc entering customer `j` is at
least `q_j`; by payload monotonicity its folded arc cost plus arrival hover is at
least `M[u_j,j,q_j] >= w_j`.  Summing over `j in r`, and adding the return arc
lower bound `delta`, gives `c_r >= delta + sum_{j in r} w_j`; battery
feasibility implies `sum_{j in r} w_j <= E_usable - delta`.  Partitioning `S`
over the routes in `R_S` and using `entry_S(r) >= 1` for each route touching `S`
yields `sum_{j in S} w_j <= |R_S| (E_usable - delta)`, hence
`|R_S| >= beta_E(S)`. QED.

The combined cut uses `beta(S)=max(beta_Q(S), beta_E(S))`; each term is a valid
lower bound on `|R_S|` and so is their maximum.  A floating-point margin of
`1e-3 J` per customer is subtracted before the ceiling in `cut_beta` as a
numerical safety guard.

## 3. Subset-row (SRI-3) cuts and the robust additive surrogate

For `S={a,b,c}` define `gamma_S(r)=floor(|r∩S|/2) in {0,1}`.  For integer
feasible selections, `sum_r gamma_S(r) lambda_r <= 1`: two distinct selected
routes cannot both contain at least two of the three customers without sharing a
customer.

SRI cuts are not robust: `gamma_S(r)` depends on whether a route has already
visited two members of `S`, so exact cut-aware pricing requires a 3-state
automaton per active triple (`0/1/2` visited) in the label DP.  A conservative
additive relaxation is obtained from

```
floor(k/2) >= k/2 - 1/2,   k=|r∩S| in {0,1,2,3}.
```

For `p_S = -sri_pen_S >= 0`, exact cut-augmented reduced cost is
`rc_free + p_S floor(k/2) >= rc_free + p_S k/2 - p_S/2`.  The right-hand side is
implemented with a negative arc adjustment `-p_S/2` on arcs entering members of
`S` and a dual shift `Sigma p_S/2` added to `sigma` (`add_sri_surrogate_adj`).
This is a guaranteed lower bound on the exact cut-augmented reduced cost, so the
Farley bound remains valid.  `tests/test_entry_cuts.py` verifies
`rc_surrogate <= rc_exact` over all elementary routes on a synthetic instance.
Because the surrogate carries a constant `-p_S/2` per route, large SRI duals can
make it loose; exact state-augmented pricing remains the preferred route if SRI
cuts are used aggressively.  The optional SRI path is therefore default-off.

### Exact state-augmented DP for a small active cut pool

Let `S_1,...,S_m` be the active SRI triples with `p_k = -sri_pen_k > 0`.  For a
route `r` define its state vector
`q(r) = (min(2, |r cap S_k|))_{k=1}^m in {0,1,2}^m`.  Since `r` is elementary
and `|S_k|=3`, `floor(|r cap S_k|/2) = 1` iff `q_k(r)=2`.  Opening the label
state to `(g, h, M, q)` adds a three-state automaton per active cut: when a
customer `v in S_k` is appended, `q_k` moves `0->1`, `1->2`, or stays at `2`,
and the penalty `p_k` is charged exactly on the `1->2` transition.  The
backward recurrence of Section 4.3 therefore becomes

```
U[g,h,M,q] = min( close_h(g),
                  min_{k not repeated} { c_hat_{kh}(g) - pi_k
                      + pen(q,k) + U[g+q_k, k, T(h,M,k), q'] } )
```

with `q'=next(q,k)`.  This returns the exact minimum SRI-cut-augmented reduced
cost over **elementary** routes within the ng memory: every elementary route is
a walk of the relaxation and is charged exactly `sum_k p_k floor(|r∩S_k|/2)`,
so the DP minimum is at most the elementary minimum and hence a valid lower
bound over the elementary energy-feasible route set `Omega_E`.  (The saturating
automaton may *over*-charge non-elementary walks that revisit a triple
member—the distinct-count coefficient would be smaller—so no exactness is
claimed over the full walk relaxation; over-charging only shrinks the walk
minimum and cannot break admissibility.)  A recovered route is admitted only if
it is elementary and energy-feasible.  The state space is `3^m`; `Pricer.exact_sri_dp`
handles `m <= 4` in closed form, and the engine caps the active pool at
`max_exact_sri_cuts=2` (nine states) on the coarse 60-node grid.

### Load-grid flooring and same-level closure

The DPs quantize loads onto a grid of step `Q_max/G`.  A demand with
`floor(q_i / step) = 0` (a zero-demand customer, or `q_i` below one coarse
step) produces *same-level* transitions, and a single vectorized sweep over a
load level reads the level's table before writing it: the first sweep only
builds direct completions, and each further sweep can prepend one more
same-level zero-step customer.  Chains of zero-step customers would therefore
be absent from the walk space and the DP value could exceed the elementary
minimum.  All three DPs (`u_table`, `exact_ng4_dp`, `exact_sri_dp`)
therefore iterate each load level until no entry changes, capped at `Z+1`
rounds where `Z` is the number of zero-step customers on the grid in use: an
elementary route contains each zero-step customer at most once and hence
performs at most `Z` same-level prepends, so `Z+1` sweeps cover every
elementary route (with `Z=0` the loop reduces to the single historical sweep,
and `Z>=1` needs the extra sweep; the cap can be exceeded only by revisiting a
zero-step customer, which is non-elementary and only loosens the bound).
Admissibility over `Omega_E` (and every Farley-type bound built on it)
therefore holds for arbitrary demands `q_i >= 0`, with no assumption that
`min_i q_i` exceeds one grid step.

### Admissible relaxation and monotone lower-bound combination

If the active pool exceeds the state cap, or the fine certification grid is
too large for the extra state dimension, the engine uses the *cut relaxation*
that drops the SRI terms from pricing:

```
rc_relax(r) = c_r - sum_i pi_i - sigma - sum_S alpha_S entry_S(r)
rc_exact(r) = rc_relax(r) + sum_k p_k floor(|r cap S_k|/2) >= rc_relax(r).
```

Hence `mu_relax = min_r rc_relax(r) <= min_r rc_exact(r)` and
`LB = z_RMP + K min(0, mu_relax)` is a valid Farley bound.  For the same
reason the surrogate value `mu_surr` is also a valid lower bound, so the
maximum `max(mu_relax, mu_surr)` is valid and tighter.  The exact state DP,
when available, dominates both and is used for the final cut-aware
certificate.  The RMP enters SRI rows with an elastic `-s <= 1` slack priced at
`M_pen`; if that slack is active the bound is disabled, but soft slack prevents
numerical infeasibility of a restricted column pool.

## 4. Obstacle-disjunctive branch cuts for continuous-path lower bounds

For a blocked arc `(a,b)` and a blocking building `b`, let `P_b` be a polygonal
footprint contained in the true Euclidean `d_safe` offset of the solid footprint
(the implementation uses the raw solid footprint, which is always such a subset),
and let `H_b = z_b + z_safe` be its roof-clearance height.  Every model-feasible
continuous trajectory satisfies either (L) its horizontal projection avoids
`int(P_b)`, or (O) it enters `int(P_b)`, in which case clearance forces
`z >= H_b` at some transit point.  Vertical speeds avoid the VRS dead-band
`v_z in [-3,-0.5] cup {0} cup [0.5,6]` m/s a.e., so the time axis partitions into
the three vertical-velocity branches.

For a branch with horizontal lower bound `d_min`, net altitude change `dz`, and
mandatory total ascent/descent `(cr,dr)`, the branch integrals `T_r, L_r, Z_r`
satisfy

```
min e_-+e_0+e_+
s.t. L_r <= 15 T_r,
     -3 T_- <= Z_- <= -0.5 T_-,
     0.5 T_+ <= Z_+ <= 6 T_+,
     Z_-+Z_+ = dz,
     L_-+L_0+L_+ >= d_min,
     Z_+ >= cr, Z_- <= -dr             (when a peak is imposed),
     e_r >= a L_r + c Z_r + beta T_r    for every certified W-cell branch plane,
     T,L >= 0, e_r >= 0
```

This is a valid relaxation because every plane satisfies
`P_BEMT(v_h,v_z,W) >= a v_h + c v_z + beta` pointwise on the applicable branch
and weight cell.  Planes are generated per weight cell `[w_q, w_q+0.5]` and
branch, with intercepts certified by outward-rounded one-dimensional interval
branch-and-bound (Theorem S1.1); monotonicity of `P_BEMT` in `W` makes the cell
valid.  The LP uses `sum L_r >= d_min` (never equality, because real paths may
be longer than their displacement lower bound).

Two valid obstacle layers are combined by taking a maximum:

1. **Single-obstacle disjunction.** For each `b`, `min(LB_lat(b), LB_over(b))`
   is valid for every trajectory, where `LB_lat` uses the geodesic outside `P_b`
   and `LB_over` imposes peak climb/descent to `H_b`.  Endpoint-forced buildings
   (whose solid footprint lies within `d_safe` of an endpoint) use the overtop
   branch only when `d_xy > 0`.
2. **Height-threshold disjunction.** For each critical roof height `h`, every
   trajectory either avoids the union of footprints with `H_b > h` or reaches
   at least the maximum roof clearance at or below `h`.  The lateral length is
   the exact visibility-graph geodesic around the union boundary (including
   edge-intersection vertices), and only `m+1` height thresholds are needed
   instead of `2^m` obstacle subsets.  The minimum over `h` is valid for every
   trajectory; the base bound and the single-obstacle maximum are taken as
   additional valid floors.

The implementation caches per-arc obstacle geometry (`_universal_spec`), uses
exact float cache keys, and falls back to the obstacle-blind bound on any LP or
geometry failure.  Applied to the 10-customer validation (historical values retained as
`old_universal_cut_lb_J` in `results/logs/continuous_oracle_validation.json`;
the old universal validation log was superseded in final cleanup), the obstacle-cut grid raises the
obstacle-blind W-adaptive bounds from `179.296 / 149.611 / 253.318 kJ` to
`180.257 / 213.239 / 256.492 kJ` for SG/SZ/SH (gains `0.961 / 63.628 / 3.174 kJ`),
remaining below the exact planner-model optima `237.575 / 257.313 / 294.674 kJ`
(gaps `24.1% / 17.1% / 13.0%`).  On the deterministic 108-query 60-node arc sample
the same two grids improve 57 queries (mean `+2.70%`, maximum `+24.72%`), with
every cut bound satisfying `affine <= cut <= minimum observed feasible planner
flight energy` (`scripts/run_obstacle_cut_ablation.py`,
`results/logs/obstacle_cut_ablation.json`).

## 5. Why a generic s-t min-cut is not used as an energy bound

For nonnegative edge lengths `l`, a cut `delta^+(S)` only implies
`length(P) >= min_{e in delta^+(S)} l_e` for every s-t path; the cut capacity
`sum_{e in delta} l_e` is a max-flow quantity, not a shortest-path lower bound.
The correct dual object for shortest-path length is a feasible potential
`p_v-p_u <= l_uv` (equivalently, via the level-set decomposition of a feasible
potential, a nested cut-packing certificate).  Min-cut
capacities are useful for feasibility/clearance certificates but are not used as
arc-energy bounds in this project.  The obstacle-disjunctive branch cut in
Section 4 is the rigorous replacement.
