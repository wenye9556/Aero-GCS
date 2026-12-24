# Continuous 3D path oracle, lifted endpoints, and certified bounds

This note records the algorithm and proofs implemented in
`src/aero_gcs/layered_paths.py`, `src/aero_gcs/fast_height.py`,
`src/aero_gcs/trajectory.py` (`candidate_mode="height_layers"`), and
`src/aero_gcs/certified_bounds.py`.  The companion validation log is
`results/logs/continuous_oracle_validation.json`.

## 1. Feasible trajectory model

Buildings are solid LOD1 prisms \(O_b=\mathcal O_b^{\mathrm{fp}}\times[0,z_b]\).
During horizontal transit the clearance disjunction is

\[
\operatorname{dist}_2(\boldsymbol\ell(s),\mathcal O_b^{\mathrm{fp}})\ge d_{\mathrm{safe}}
\quad\vee\quad z(s)\ge H_b:=z_b+z_{\mathrm{safe}},\qquad \forall b,\ \forall s.
\tag{1}
\]

The initial climb and final descent at a vertiport are performed at fixed
horizontal position; they must avoid the solid prisms but are exempt from the
lateral/roof margins.  This convention is what makes a rooftop endpoint inside
the inflated footprint of a taller neighbour admissible: the trajectory can
climb vertically to that neighbour's roof clearance before horizontal transit.

The planner's exact-clearance height profile is a continuous piecewise-linear
function \(z(s)\) on the horizontal ground track with
\(z(s)\ge h_\pi(s)\) (the step clearance profile from the same inflated
footprints) and with slopes in \(\{0\}\cup[-R_{\max},-R_{\mathrm{dead}}]\cup
[R_{\mathrm{dead}},R_{\max}]\), where
\(R_{\max}=\tan 25^\circ\), \(R_{\mathrm{dead}}=0.5/15\), plus terminal
vertical segments priced at the optimal vertical energy rates.  Its energy is
computed with the BEMT specific-energy function \(\psi(r,W)\).

## 2. Height-layered planner with lifted endpoints

### Algorithm

For an arc \((\mathbf p_a,\mathbf p_b)\):

1. Collect local buildings \(B_{\mathrm{loc}}\) whose raw footprint bounding box
   intersects the padded corridor (padding 80 m).
2. Let \(F\) be the **endpoint-covering** buildings whose inflated footprint
   covers either endpoint.  Remove \(F\) from the lateral blocking raster:
   vertical terminal maneuvers are exempt from margins, and the exact clearance
   profile will price their roof windows at \(s=0\) or \(s=L\).
3. Build a raster of cell clearance heights \(H_{\mathrm{cell}}\) from
   non-excluded inflated footprints dilated by \(0.75\,\mathrm{res}\)
   (round join).  With this buffer, every straight edge between two adjacent
   allowed cell centres stays outside every active inflated footprint.
4. For each critical layer
   \(h\in\{0\}\cup\{H_b:b\in B_{\mathrm{loc}}\setminus F\}\), let
   \(T_h=\{b\notin F:H_b>h\}\).  Cells with \(H_{\mathrm{cell}}\le h\) are
   passable and cells with \(H_{\mathrm{cell}}>h\) are blocked.  Attach each
   exact endpoint to the nearest allowed cell centre visible against the
   inflated footprints of \(T_h\) (ring search), run grid \(A^*\) (Numba
   kernel; exact-python fallback), and string-pull the cell-centre path with
   visibility checks against all exact inflated polygons of \(T_h\).  Any
   shortcut edge must be visible; otherwise the raw grid path is used or the
   layer candidate is discarded.  The returned polyline is laterally clear of
   every building in \(T_h\); lower buildings may be overflown.
5. Along every candidate polyline extract the exact closed-window clearance
   profile \(h_\pi(s)\) from the inflated footprints and solve the
   continuous-height problem by the exact PAVA dual solver (below), followed
   by T-2 realization and exact breakpoint clearance validation.  Every
   3D polyline is also checked against the solid LOD1 prisms.  Return the
   feasible trajectory with minimum energy over all candidates.

### Validity

**Lemma 1 (lifted endpoints).**  *Removing an endpoint-covering footprint from
the lateral raster does not remove any feasible trajectory.*
At \(s=0^+\) (resp. \(s=L^-\)) the horizontal transit starts (ends) inside the
inflated footprint of every building in \(F\).  Violation of (1) is avoided
only by clearing that building's roof; the continuous-height profile enforces
the closed window \(h_\pi(0)\ge H_b\) through the vertical start climb, and
symmetrically at the end.  The vertical segment itself is exempt from the
margins by the model convention and is separately checked against solid
prisms.

**Lemma 2 (layer candidate clearance).**  *Every returned layer polyline is
laterally clear of all active footprints \(T_h\) (up to a visibility-test
numerical miss that the exact clearance profile must then price as roof
overflight), and the height profile is feasible for (1).*
The \(0.75\,\mathrm{res}\) raster buffer implies that an edge between two
allowed 8-neighbour cell centres cannot intersect an active footprint
(for diagonal edges, each point is within \(\mathrm{res}/\sqrt2<0.75\,\mathrm{res}\)
of a centre).  Endpoint attachment and string-pulling test visibility against
the exact inflated polygons (proper edge crossings plus interior-sample
parity), and the raw grid path is retained if a shortcut fails.  Every returned
profile is independently checked against the exact closed clearance profile
over all inflated footprints, so a missed lateral crossing is either rejected
or priced as a roof-overflight window by the height profile; the exact
breakpoint validation checks every breakpoint of both \(z\) and \(h\).

**Remark (completeness scope).**  The finite candidate family is a
height-layer family, not a proof of global optimality over all continuous
paths.  It contains the straight/overflight profiles, full bypass, and
critical-height layers that allow overflying lower roofs while avoiding
taller ones; the certified lower bound below is separate and valid for all
model-feasible trajectories.

## 3. Exact continuous-height profile by PAVA

On the LP grid \(s_0<\dots<s_N\), the discrete convex problem is

\[
\min_{z_i\ge l_i}\ \sum_{i=0}^{N-1} d s_i\, \psi^{**}\!\left(\frac{z_{i+1}-z_i}{d s_i}\right)
+\beta_{\mathrm{up}}(z_0-z_a)+\beta_{\mathrm{dn}}(z_N-z_b),
\tag{2}
\]
with \(l_i=h_i\) internally, \(l_0=\max(h_0,z_a)\),
\(l_N=\max(h_N,z_b)\).  Its Fenchel dual is a separable concave isotonic
problem in a slope price \(p_i\):

\[
\max\ \beta_{\mathrm{up}}(l_0-z_a)+\beta_{\mathrm{dn}}(l_N-z_b)
+\sum_i \left[p_i(l_{i+1}-l_i)-d s_i\, f^*(p_i)\right]
\quad\text{s.t.}\quad \beta_{\mathrm{up}}\ge p_0\ge\dots\ge p_{N-1}\ge-\beta_{\mathrm{dn}}.
\tag{3}
\]

Pool-Adjacent-Violators pools adjacent blocks while their marginal price
decreases, and the primal taut-string profile is reconstructed from each
block's slope interval.  Strong duality for (2) and complementary slackness
show the PAVA output has the same optimal value as the full LP; this is
verified numerically in `tests/test_fast_height.py` to machine precision
(relative error \(<10^{-9}\)) and against the reference LP in
`height_profile.continuous_height_energy`.

## 4. Certified lower bounds for all continuous trajectories

Let \(\mathcal B\) be any finite building set (our implementation uses the
nearest non-forced local buildings to the straight corridor, up to 24, which
keeps runtime bounded; **any subset is sound**).  Let \(\mathcal F\) be the
endpoint-forced set of all buildings satisfying
\(\operatorname{dist}_2(\mathbf p_a^{xy},\mathcal O_b^{\mathrm{fp}})<d_{\mathrm{safe}}-\varepsilon\)
or similarly for \(\mathbf p_b^{xy}\), with \(\varepsilon=10^{-4}\);
buildings in \(\mathcal F\) are excluded from the lateral active sets of
\(\mathcal B\) and only their maximum height \(H_F\) enters the peak
requirement (they need not belong to \(\mathcal B\)).
For each \(b\), let \(P_b\) be an **inner** lateral footprint:
the raw solid footprint expanded by an inward bevel limit
\(r=d_{\mathrm{safe}}-0.01<d_{\mathrm{safe}}\) (or the raw footprint).
Thus \(P_b\subseteq\{x:\operatorname{dist}_2(x,\mathcal O_b^{\mathrm{fp}})<d_{\mathrm{safe}}\}\).

Let \(G(A)\) be the shortest horizontal path from \(\mathbf p_a^{xy}\) to
\(\mathbf p_b^{xy}\) outside \(\bigcup_{b\in A}\operatorname{int}(P_b)\), and
let \(Q_{\mathrm{split}}(d,\Delta z,W,C,D,V_s,V_e)\) be the certified branch LP
with horizontal lower bound \(d\), mandatory total ascent/descent \(C,D\), and
mandatory terminal vertical climb/descent \(V_s,V_e\) (Section 4.2).

### 4.1 All-local height-threshold disjunction

Let \(H_F=\max_{b\in\mathcal F}H_b\) (\(-\infty\) if \(\mathcal F=\emptyset\)).
For each critical height \(h\in\{-\infty\}\cup\{H_b:b\in\mathcal B\}\cup\{H_{\mathcal F}\}\),
define \(\mathcal B_h=\{b\in\mathcal B\setminus\mathcal F:H_b>h\}\).  Then
every model-feasible trajectory satisfies

\[
E(\tau)\ \ge\
\max\Big\{\underline c^{\mathrm{base}}_{ab},\
\min_h Q_{\mathrm{split}}\big(G(\mathcal B_h),\,\Delta z,W,\,
(h-z_a)^+,(h-z_b)^+;\,V_{\mathrm{start}},V_{\mathrm{end}}\big)\Big\},
\tag{4}
\]
where for \(h=-\infty\) the peak requirements use \(H_F\).

**Proof.** Let \(S_\tau\subseteq\mathcal B\setminus\mathcal F\) be the
buildings whose inner footprint \(P_b\) the horizontal transit enters, and let
\(h=\max(\{H_b:b\in S_\tau\}\cup\{H_b:b\in\mathcal F\})\).  Entering \(P_b\)
means horizontal distance to the raw footprint is \(<d_{\mathrm{safe}}\), so
(1) forces \(z\ge H_b\) at some transit point; hence total ascent is at least
\((h-z_a)^+\) and total descent at least \((h-z_b)^+\).  Every building outside
\(S_\tau\cup\mathcal F\) is avoided laterally, so the horizontal length
\(L\ge G(\mathcal B\setminus(S_\tau\cup\mathcal F))\ge G(\mathcal B_h)\)
because \(\mathcal B_h\subseteq\mathcal B\setminus(S_\tau\cup\mathcal F)\)
and geodesic distance is monotone under adding avoided obstacles.  The branch
integrals of \(\tau\) are feasible for the split branch LP, so
\(E(\tau)\ge Q_{\mathrm{split},h}\ge\min_h Q_{\mathrm{split},h}\).  Taking the
maximum with the path-independent base bound preserves validity.  The
threshold reduction uses exactly the same argument as Proposition S1 of the
supplement: for any \(S_\tau\) with peak \(h\), \(S_\tau\cup\mathcal F\) is
contained in the threshold set at \(h\), so the minimum is attained at a
critical height.

### 4.2 Mandatory terminal vertical decomposition

**Proposition 1.**  *If an endpoint \(\mathbf p_a\) lies strictly inside the
true \(d_{\mathrm{safe}}\) offset of a building \(b\) with \(H_b>z_a\), then
before positive horizontal transit begins the trajectory must perform a
vertical climb with \(v_h=0\) of height at least \(H_b-z_a\).  Symmetrically,
at the destination a vertical descent of height at least
\(H_b-z_b\) is mandatory when \(\mathbf p_b\) is inside the offset.*

Indeed, at \(s=0^+\) the trajectory is inside the forbidden lateral set and
\(z_a<H_b\); continuity of \(z\) and positive horizontal velocity would keep
the trajectory inside the forbidden set at altitudes below \(H_b\), violating
(1).  Thus the initial segment must have \(v_h=0\) until \(z\ge H_b\).

Define
\[
V_{\mathrm{start}}=\max\Big(0,\max_{b:\,\operatorname{dist}(\mathbf p_a,\mathcal O_b^{\mathrm{fp}})<d_{\mathrm{safe}}-\varepsilon}(H_b-z_a)\Big),
\]
\[
V_{\mathrm{end}}=\max\Big(0,\max_{b:\,\operatorname{dist}(\mathbf p_b,\mathcal O_b^{\mathrm{fp}})<d_{\mathrm{safe}}-\varepsilon}(H_b-z_b)\Big).
\]
Split the branch integrals of any trajectory into the mandatory terminal
vertical segments (with \(v_h=0\)) and the remaining transit.  Apply the
certified branch epigraph rows separately at \(L=0\) for the terminal climb
(branch \(+\), \(Z_s\ge V_{\mathrm{start}}\)) and terminal descent (branch
\(-\), \(Z_d\le -V_{\mathrm{end}}\)), plus transit variables with the same
branch rows, horizontal lower bound, and total peak constraints.  The split
LP optimum is a valid lower bound because each part's energy is bounded by the
same certified affine planes and the integral decomposition is exact.  It is
strictly tighter than the unsplit LP whenever \(V_{\mathrm{start}}>0\) or
\(V_{\mathrm{end}}>0\), because the affine envelope is convex and the
mandatory vertical segment cannot be combined with horizontal motion to
exploit the lower combined plane.

### 4.3 Geodesic, offset, and soundness remarks

* The inner bevel polygons satisfy \(P_b\subseteq\{x:\operatorname{dist}_2(x,
  \mathcal O_b^{\mathrm{fp}})<d_{\mathrm{safe}}\}\); boundary samples confirm
  distance \(0.99<1\) for the default parameters.
* The fast visibility geodesic can miss an obstacle crossing only by
  **shortening** the path; it never overestimates the true geodesic, so it
  preserves the lower-bound property.  On 25 samples it matched the previous
  exact union-boundary geodesic within \(2.8\times10^{-14}\).
* Aggregate slope/pitch constraints are **not** imposed in the certified
  lower-bound LP: the universal trajectory class admits terminal vertical
  segments with \(v_h=0\), which violate \(Z_+\le\tan(25^\circ)L_+\) when
  \(L_+=0\); adding such constraints would overestimate the bound on valid
  trajectories.
* Disjunctive branch-and-bound over avoid/overfly decisions has the same
  fully-expanded bound as the threshold minimum and is slower; it is therefore
  not used.  Expanding to a complete decision tree yields the same bound as the
  critical-height threshold formula.

## 5. Validation summary (production code)

`scripts/run_continuous_oracle_validation.py` writes
`results/logs/continuous_oracle_validation.json`:

* On the deterministic 108-query 60-node arc sample (same queries as
  `planner_ablation.json`), the height-layered planner with PAVA and all
  candidates reduces feasible energy by a mean **21.79%** (median 0.57%,
  maximum 94.47%; 54/108 improve by more than 1%), with 108/108 feasible
  trajectories and solid-prism/clearance validation passing.
* The new certified bound has mean gap **5.38%** (median 4.56%, maximum
  30.81%), versus mean **7.27%** (max 49.45%) for the old cut; 108/108 rows
  satisfy `LB <= feasible UB`.
* Independent load-exact Held--Karp dynamic programs on the three 10-customer
  instances give optima **190.659 / 229.332 / 273.239 kJ** (SG/SZ/SH); the
  eager 21-anchor certified intervals [190.632, 190.664], [229.315, 229.338]
  and [273.202, 273.244] bracket them with gaps **0.017% / 0.010% / 0.015%**.
  Along these exact-optimal routes, the route-sum of CVB arc bounds is
  **186.4 / 221.4 / 266.3 kJ**, bracketing the executed route energies within
  **2.24% / 3.44% / 2.53%**; the fleet-level CVB grid bounds are
  **180.774 / 215.496 / 258.502 kJ** (gaps 5.2% / 6.0% / 5.4% to the
  load-exact optima).
* Runtime: PAVA height profiles cost ~1 ms (versus ~60–130 ms for the old LP
  solver); the source module uses Numba grid-\(A^*\) and Numba visibility
  kernels, with conservative string-pulling.  The trajectory search and
  certification are separate: the planner returns feasible trajectories; the
  certificate is valid for every continuous trajectory in the model.
