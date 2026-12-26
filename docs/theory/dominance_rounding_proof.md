# Dominance, Energy Pruning, Rounding/Quantization, and Theorem B4 Validity

> Revision draft for the Aero-GCS manuscript. This note fixes the direction and
> semantics of payload-dependent labels and proves the chain
> `suffix dominance -> energy pruning -> floor-quantized lower bound -> ng superset -> Farley/Theorem B4`.
> All statements are aligned with `src/aero_gcs/engine.py` (backward `Pricer`,
> suffix load `g`, suffix-load dominance, fine-grid floor quantization,
> energy-aware frontier kernel `_kernel_v2` and energy-unaware legacy DP
> `exact_ng4_dp`). It does not modify `src/` or `paper/`.

## 0. Notation, model, and route space

- Customers $\mathcal{N}=\{1,\dots,n\}$, depot $0$, $\mathcal{N}_0=\mathcal{N}\cup\{0\}$,
  fleet $\mathcal{K}$, demand $q_i>0$ ($i\in\mathcal{N}$), capacity $Q_{\max}>0$,
  usable battery $E_{\mathrm{usable}}>0$.
- For a directed arc $(i,j)\in\mathcal{A}$ and payload $w\in[0,Q_{\max}]$:
  - $c_{ij}(w)$: flight energy;
  - $e_j^{\mathrm{hov}}(w)$: pre-release hover work at destination $j$,
    $e_0^{\mathrm{hov}}\equiv 0$;
  - folded arc charge
    $\hat c_{ij}(w)=c_{ij}(w)+e_j^{\mathrm{hov}}(w)$ for $j\in\mathcal{N}$ and
    $\hat c_{i0}(w)=c_{i0}(w)$ (no depot hover).
  The implementation stores $\hat c_{ij}$ on the
  $n_q^{\mathrm{pay}}=21$ payload grid
  $Q_m=mQ_{\max}/(n_q^{\mathrm{pay}}-1)$, $m=0,\dots,20$.  The legacy
  fixed-grid baseline uses piecewise-linear interpolation (`ArcCosts.cost`);
  the dual-channel lazy oracle (`OracleArcCosts`) uses floor-anchor evaluation
  on the lower-bound channel and exact trajectory-oracle queries on the
  upper-bound channel.  The lazy-tightening lemma (Supplementary Material Theorem B3)
  shows that floor-anchor updates preserve admissibility and therefore the
  validity of the Farley/DP bounds.
- **Monotonicity invariant (M).** For every $(i,j)\in\mathcal{A}$,
  $\hat c_{ij}(w)$ is nondecreasing in $w\in[0,Q_{\max}]$. On the stored grid
  this is asserted at construction (`ArcCosts.__init__`,
  $\hat c^{m+1}_{ij}\ge \hat c^{m}_{ij}$ up to the $10^{-6}$ relative numerical
  tolerance); piecewise-linear interpolation preserves monotonicity. No
  convexity is assumed or needed. All arc energies are nonnegative:
  $\hat c_{ij}(w)\ge 0$.
- A route $r=(0,i_1,\dots,i_m,0)$ has departure loads
  $w^{r}_{0}=\sum_{s=1}^{m}q_{i_s}$ and
  $w^{r}_{i_t}=\sum_{s=t+1}^{m}q_{i_s}$ for $t=1,\dots,m$ (so
  $w^{r}_{i_m}=0$). Its energy is
  $$c_r=\sum_{t=0}^{m-1}\Big[c_{i_t i_{t+1}}\big(w^{r}_{i_t}\big)
          +e_{i_{t+1}}^{\mathrm{hov}}\big(w^{r}_{i_t}\big)\Big]
        +c_{i_m0}(0)
      =\sum_{(i,j)\in r}\hat c_{ij}\big(w^{r}_{i}\big),\qquad i_0=0 .$$
  Equivalently, the load on arc $(i_t,i_{t+1})$ is the pre-release payload at
  $i_{t+1}$, i.e. $w^{r}_{i_t}=w^{r}_{i_{t+1}}+q_{i_{t+1}}$.
- $\Omega_E$ (or $\Omega_E(\text{bctx})$ under a branch context) is the set of
  **elementary** routes respecting branch arc masks, capacity
  ($w^{r}_{0}\le Q_{\max}$), and exact battery feasibility
  ($c_r\le E_{\mathrm{usable}}$).

## 1. Backward suffix labels and their semantics

The pricing DP is built **backward from the depot**. A partial suffix at
customer $i$ is a sequence
$i=v_0\to v_1\to\dots\to v_m\to 0$ (not necessarily elementary in the
$ng$-relaxation; elementary for exact columns). Define the **suffix load**

$$g_i \;=\; \sum_{s=0}^{m} q_{v_s}
        \;=\; w^{r}_{\,\mathrm{pred}(i)}+q_i
        \;=\; \text{payload on the arc entering } i ,$$

for a suffix whose first customer is $i$; thus $g_i$ is the total demand of the
customers in the suffix including $i$, equal to the pre-release arrival payload
at $i$ and to the departure load from any predecessor. In particular
$g_i=w_i+q_i$ where $w_i$ is the service-after departure load of
Section 3.6, and at the last customer $j$ of the suffix, $g_j=q_j$ and the
return arc $j\to0$ carries load $w_j=0$.

A label at node $i$ is
$$\boldsymbol{\Xi}_i=(\bar c_i,\;M_i,\;g_i,\;E_i),$$
where:
- $\bar c_i$ is the accumulated reduced cost of the suffix from $i$ to the
  depot, including arc charges from $i$ onward and the customer duals of the
  suffix, but excluding the arc entering $i$, the arrival hover at $i$, and the
  fleet dual (applied once at closing);
- $M_i$ is the unreachable-memory bitset of the $ng$-route relaxation
  (for exact elementary labels, $M_i$ is the full set of suffix customers);
- $g_i$ is the suffix load defined above;
- $E_i$ is the accumulated energy of the suffix from $i$ to the depot: all
  flight arcs from $i$ onward (return arc included) and the pre-release hover
  work at downstream customers, **excluding** the arc entering $i$ and the
  hover at $i$ (these are charged when a predecessor or the depot is
  prepended).

**Initialization** at a last customer $j$ (suffix $j\to0$):
$$g_j=q_j,\qquad
  \bar c_j=c_{j0}(0)-\pi_j,\qquad
  M_j=\{j\},\qquad
  E_j=c_{j0}(0).$$

**Backward extension** from label $\boldsymbol{\Xi}_i$ to a predecessor
$h\in\mathcal{N}\setminus\{i\}$ (arc $h\to i$ allowed by the branch context,
$h\notin M_i$, and the optional immediate-reversal filter):
$$\begin{aligned}
g_h &= g_i+q_h, \label{eq:ext_g}\\
\bar c_h &= \bar c_i+c_{hi}(g_i)+e_i^{\mathrm{hov}}(g_i)-\pi_h, \label{eq:ext_rc}\\
M_h &= \big(M_i\cap \mathcal{N}_h^{\mathrm{ng}}\big)\cup\{h\}, \label{eq:ext_memory}\\
E_h &= E_i+c_{hi}(g_i)+e_i^{\mathrm{hov}}(g_i). \label{eq:ext_E}
\end{aligned}$$
The added arc cost is evaluated at load $g_i$ because, after serving $h$, the
aircraft carries exactly the suffix demand $g_i$ on $h\to i$; the hover at $i$
is likewise charged at its pre-release load $g_i$.

**Closing** at the first customer $i$ (prepending the depot arc $0\to i$):
$$\bar c_r=\bar c_i+c_{0i}(g_i)+e_i^{\mathrm{hov}}(g_i)-\Sigma,
  \qquad
  E_r=E_i+c_{0i}(g_i)+e_i^{\mathrm{hov}}(g_i),$$
where $\Sigma=y_0+y_1$ is the aggregated fleet dual (so that
$-\Sigma=+\mu_0$ matches Eq. (reduced-cost) of the master; the same convention
is used in Eq. `rc_formula`). Closure requires $g_i\le Q_{\max}$, exact
$E_r\le E_{\mathrm{usable}}$ (or the relaxed superset gate; see Lemma 2), and
elementary recovery when a column is emitted.

> **Remark (why the forward remaining-load variable is not retained).**
> Merely reversing the inequality on a forward remaining-load variable does not
> repair the label semantics: in a backward suffix DP the natural state is the
> load already committed to the suffix, $g_i$, which is what every prepended arc
> actually carries. In this variable the dominance direction is
> $g_i^{(1)}\le g_i^{(2)}$, and monotone arc costs make the proof below
> direct. The implementation (`engine.py`) uses exactly this suffix load
> (`load` in `Pricer.a_star`, `g` in the backward DP), with dominance
> $g^{(1)}\le g^{(2)}$, $\bar c^{(1)}\le\bar c^{(2)}$,
> $E^{(1)}\le E^{(2)}$ and memory inclusion.

## 2. Lemma 1 (label semantics and dominance validity)

**Lemma 1 (Backward suffix dominance).** Fix a node $i$, a branch context, and
two labels $\boldsymbol{\Xi}_i^{(1)},\boldsymbol{\Xi}_i^{(2)}$ at $i$
satisfying
$$\bar c_i^{(1)}\le\bar c_i^{(2)},\qquad
  M_i^{(1)}\subseteq M_i^{(2)},\qquad
  g_i^{(1)}\le g_i^{(2)},\qquad
  E_i^{(1)}\le E_i^{(2)}. \tag{D}$$
Then for every feasible prefix completion
$P=(0=u_0,u_1,\dots,u_p)$ prepended to label 2 (including the empty prefix,
i.e. direct closure $0\to i$), the same prefix can be prepended to label 1,
the resulting $ng$-walk (or elementary route when $M$ is the full visited set)
has no larger total reduced cost, no larger total energy, and no larger total
load; in particular, every energy-feasible completion of label 2 has an
energy-feasible completion of label 1 with reduced cost no larger. Hence
label 1 dominates label 2.

**Proof.** Let $\gamma_a=g_i^{(a)}$, $a\in\{1,2\}$, and
$\Delta=\gamma_2-\gamma_1\ge0$. For any prefix $P$ of length $p\ge1$, the
load carried by prefix arc $(u_t,u_{t+1})$ (and by $u_p\to i$) is
$\gamma_a+\sum_{s=t+1}^{p}q_{u_s}$ (with the obvious empty sum for $u_p\to i$),
which under label 1 is exactly $\Delta$ smaller than under label 2. Every
prefix arc flight cost $c_{uv}(\cdot)$ and every hover cost at a prefix
customer/at $i$ is nondecreasing in its payload argument by (M). Therefore the
prefix contribution $F_P(\gamma_1)\le F_P(\gamma_2)$, and the total route load
$\gamma_1+\sum_{s=1}^{p}q_{u_s}\le\gamma_2+\sum_{s=1}^{p}q_{u_s}\le Q_{\max}$.
Adding the suffix contributions and using
$\bar c_i^{(1)}\le\bar c_i^{(2)}$, $E_i^{(1)}\le E_i^{(2)}$ gives
$$\bar c_{\text{full}}^{(1)}
 \le \bar c_i^{(1)}+F_P(\gamma_1)-\sum_{s=1}^{p}\pi_{u_s}
 \le \bar c_i^{(2)}+F_P(\gamma_2)-\sum_{s=1}^{p}\pi_{u_s}
 =\bar c_{\text{full}}^{(2)},$$
and analogously $E_{\text{full}}^{(1)}\le E_{\text{full}}^{(2)}$. If
$E_{\text{full}}^{(2)}\le E_{\mathrm{usable}}$, then
$E_{\text{full}}^{(1)}\le E_{\mathrm{usable}}$.

For memory, the extension rule is monotone in the memory set. If
$M_i^{(1)}\subseteq M_i^{(2)}$, then any predecessor sequence allowed by
$M^{(2)}$ (never extending to a node in the current memory) is allowed by
$M^{(1)}$; inductively, at every prepended node the new memories satisfy
$M^{(1)}\subseteq M^{(2)}$ because
$(M^{(1)}\cap\mathcal{N}_h^{\mathrm{ng}})\cup\{h\}\subseteq
 (M^{(2)}\cap\mathcal{N}_h^{\mathrm{ng}})\cup\{h\}$.
Thus every $ng$-feasible completion of label 2 is also $ng$-feasible for label 1.
When $M$ is the full visited set, the same inclusion argument preserves
elementary feasibility (the prefix avoids all nodes of $M^{(2)}$, hence all of
$M^{(1)}$). The empty-prefix closure is the same argument with
$F_\emptyset(\gamma)=c_{0i}(\gamma)+e_i^{\mathrm{hov}}(\gamma)$, which is
nondecreasing in $\gamma$ by (M). $\square$

**Implementation notes.** (i) The production in-loop A$^*$ applies the 3-D rule
$(\bar c,\text{memory inclusion},g)$ and drops $E$ from dominance for
throughput; by Lemma 1 the 4-D rule is sufficient and exact. Dropping $E$ can
only cause missed columns (completeness of heuristic pricing), never invalid
columns: every candidate is re-checked by exact closure energy and exact
elementarity, and the certified lower bound comes from the superset
certification DP/frontier kernel of Proposition 1 (energy-unaware or
fine-grid energy-aware). (ii) The implementation's bucket key uses a
quantized load index; comparisons inside the bucket use the exact integer-gram
load and memory subset. Coarsening the bucket does not weaken the dominance
implication; it only reduces pruning opportunities. (iii) The optional
immediate-reversal filter ($h\ne$ immediate successor, allowing $h\to i\to h$
to be skipped) is a valid symmetry cut for elementary routes and only shrinks
the $ng$-walk relaxation; it never removes an elementary route.

## 3. Lemma 2 (energy pruning and the closure gate)

**Lemma 2 (Energy pruning is conservative).** Assume all arc flight and hover
energies are nonnegative ($\hat c_{ij}(w)\ge0$), as in the certified tensor.
Let $r$ be any route whose exact interpolated energy satisfies
$c_r\le E_{\mathrm{usable}}$.

1. **Suffix hard prune.** Every suffix label of $r$ encountered during backward
   extension has $E_i\le c_r\le E_{\mathrm{usable}}$. Therefore the rule
   "prune a label whenever $E_i>E_{\mathrm{usable}}$" removes no suffix of any
   feasible route.
2. **Closure gate.** The exact closure test
   $E_i+c_{0i}(g_i)+e_i^{\mathrm{hov}}(g_i)\le E_{\mathrm{usable}}$
   accepts every feasible route and rejects every route whose exact interpolated
   energy exceeds the budget. If a relaxation replaces the exact energy by a
   lower bound $E^{\mathrm{rel}}_r\le c_r$ (Lemma 3), the relaxed prune
   $E^{\mathrm{rel}}_i>E_{\mathrm{usable}}$ still cannot remove a feasible
   route because $E^{\mathrm{rel}}_i\le c_r\le E_{\mathrm{usable}}$; the
   relaxed closure gate may accept some truly battery-infeasible walks, which
   is admissible inside the superset relaxation, while an exact gate (used
   before emitting a column / accepting an incumbent) filters them out.

**Proof.** By (backward extension),
$E_h=E_i+c_{hi}(g_i)+e_i^{\mathrm{hov}}(g_i)\ge E_i$ because both terms are
nonnegative. The closure adds another nonnegative term. Hence along any suffix
of $r$, $E_i$ is a sum of a subset of the nonnegative terms constituting
$c_r$, so $E_i\le c_r$. For a route with $c_r>E_{\mathrm{usable}}$, its exact
closure test fails; a relaxed gate with $E^{\mathrm{rel}}_r\le c_r$ may or may
not fail, but any route it accepts is filtered by exact replay before use as a
column or incumbent. The same monotonicity proves that the upward propagation
of $E$ in the branching/DP does not understate suffix energy. $\square$

**Implementation correspondence.** `Pricer.a_star` accumulates `e` from the
21-level interpolated tensor (the same exact cost used by `ArcCosts`), prunes
when `e > E_MAX_J`, and checks `e + cost(0,j,load) <= E_MAX_J` at closure.
For certification, the implementation has two equivalent relaxations:
(i) the energy-aware Pareto frontier kernel `_kernel_v2` stores the label
triple `(g, rc, E_f)` on the fine grid, prunes when `E_f > E_MAX_J`, applies
the four-dimensional dominance (D) on `(rc, memory, g, E_f)`, and rejects a
closing walk when `E_f + fine_closing_arc > E_MAX_J`; because
`E_f <= E_true` by Lemma 3, neither the prune nor the closure gate can remove
a truly feasible route; (ii) the legacy `Pricer.exact_ng4_dp` drops the
energy dimension entirely and is a superset relaxation (Proposition 1). Both
choices are consistent with Lemma 2: the former never loses a feasible route
and the latter never claims a route feasible without exact filtering when one
is recovered.

## 4. Lemma 3 (floor quantization and interpolation lower bound)

Let the stored 21-level tensor satisfy (M):
$\hat c^{0}_{ij}\le\hat c^{1}_{ij}\le\dots\le\hat c^{20}_{ij}$.
Let $I[\hat c_{ij}](w)$ be its piecewise-linear interpolant on
$[0,Q_{\max}]$; the exact tensor arc cost is
$\hat c_{ij}(w)=I[\hat c_{ij}](w)$. Choose a fine grid with
$G$ intervals and step $\Delta_f=Q_{\max}/G$ (in the implementation $G=126$
or $1020$; the same argument applies to the $21$-level coarse grid). Define
the floor-quantized demand
$$\underline q_i=\Delta_f\left\lfloor \frac{q_i}{\Delta_f}\right\rfloor\le q_i,
\qquad
\underline g_S=\sum_{i\in S}\underline q_i
\quad\text{for a suffix }S .$$
The certification DP stores the integer index
$g_S^{\mathrm{f}}=\sum_{i\in S}\lfloor q_i/\Delta_f\rfloor$ (clamped to
$[0,G]$) and evaluates the fine cost table
$\hat c^{\mathrm{f}}_{ij}(g_S^{\mathrm{f}})
 =I[\hat c_{ij}](g_S^{\mathrm{f}}\Delta_f)$.

**Lemma 3 (Per-arc and per-route lower bounds).** Under (M):

1. $\underline q_i\le q_i$ and
   $\underline g_S\le q_S:=\sum_{i\in S}q_i$; moreover
   $\underline g_S\le \Delta_f\lfloor q_S/\Delta_f\rfloor\le q_S$.
2. For every arc $(i,j)$ and suffix $S$,
   $$\hat c^{\mathrm{f}}_{ij}(g_S^{\mathrm{f}})
      =I[\hat c_{ij}](\underline g_S)
      \le I[\hat c_{ij}](q_S)=\hat c_{ij}(q_S).$$
3. Consequently, for every route $r$, the fine-grid quantized route energy
   satisfies
   $$E^{\mathrm{f}}(r):=\sum_{(i,j)\in r}\hat c^{\mathrm{f}}_{ij}(g_{ij}^{\mathrm{f}})
     \le \sum_{(i,j)\in r}\hat c_{ij}(w^{r}_{i})=c_r,$$
   and for any dual vector $(\boldsymbol{\pi},\Sigma)$,
   $$\bar c^{\mathrm{f}}_r
     :=E^{\mathrm{f}}(r)-\sum_{i\in r}\pi_i-\Sigma
     \le c_r-\sum_{i\in r}\pi_i-\Sigma=:\bar c_r.$$
   Here the suffix used on arc $(i,j)$ is the pre-release suffix including $j$,
   exactly as in (3.6) and the backward recursion.

**Proof.** Item 1 is the elementary inequality
$\sum_i\lfloor x_i\rfloor\le\lfloor\sum_i x_i\rfloor$. Since $\hat c^{m}_{ij}$
is nondecreasing and piecewise-linear interpolation between nondecreasing grid
values is nondecreasing, $I[\hat c_{ij}]$ is nondecreasing; item 1 therefore
gives item 2. Summing item 2 over the arcs of $r$ (using the same suffix loads
as the exact route cost, with return arc load $0$, which is exact on both
grids) gives item 3. No convexity of $\hat c_{ij}$ is used: linear
interpolation can lie above or below a hypothetical continuous curve, but the
comparison here is between the same interpolant evaluated at a smaller
(floor-quantized) load and at the true load. $\square$

**Numerical note.** The implementation's tensor monotonicity assertion uses a
small relative tolerance ($10^{-6}$); in exact arithmetic the inequality is
non-strict, and any certified numerical slack can be propagated as an
additional downward guard on the lower-bound side. The per-arc certified lower
bound routine also subtracts a $10^{-4}$ numerical guard, which can only
decrease the bound and hence preserves validity.

## 5. Proposition 1 ($ng$ relaxation is a superset and $\hat\mu$ is legal)

Let $\mathcal{W}^{\mathrm{ng}}_G$ be the set of finite backward
$ng$-walks on the fine grid allowed by the branch context's arc masks,
capacity grid and memory transition (no elementary restriction), with the
additional convention that if an energy-aware kernel is used, a walk survives
only if its running fine-grid energy satisfies the hard prune
$E^{\mathrm{f}}_i\le E_{\mathrm{usable}}$ and the closing walk satisfies
$E^{\mathrm{f}}_r\le E_{\mathrm{usable}}$ (the energy-unaware legacy DP is
the special case where all walks survive this gate). Let
$$\hat\mu:=\min_{w\in\mathcal{W}^{\mathrm{ng}}_G}\bar c^{\mathrm{f}}(w)$$
be the value returned by the fine-grid certification DP (`Pricer.exact_ng4_dp`
or the frontier kernel `_kernel_v2`, with $\hat\mu=+\infty$ if the set is
empty). Recall $\bar c^{\mathrm{F}}:=\min_{r\in\Omega_E}\bar c_r$.

**Proposition 1 (Superset and legality of $\hat\mu$).**
For every branch context and every dual vector $(\boldsymbol{\pi},\Sigma)$:

1. Every elementary route $r\in\Omega_E$ corresponds to a backward
   $ng$-walk in $\mathcal{W}^{\mathrm{ng}}_G$ with the same customer sequence
   and with quantized suffix loads $\underline g\le g$; moreover, if the
   energy-aware gate is active, Lemma 3 gives
   $E^{\mathrm{f}}_r\le c_r\le E_{\mathrm{usable}}$ and
   $E^{\mathrm{f}}_i\le E^{\mathrm{f}}_r\le E_{\mathrm{usable}}$ at every
   suffix (nonnegative arc costs), so the route survives all energy pruning
   and the closing gate. Hence $\Omega_E\subseteq\mathcal{W}^{\mathrm{ng}}_G$
   (as sequences with their floor-quantized load states).
2. Every elementary route is $ng$-feasible: a path with no repeated customer
   never attempts to extend to a node currently in its suffix memory
   (memory is always a subset of the suffix customers), and the full visited
   set is a valid special case of the $ng$ memory.
3. For any $r\in\Omega_E$,
   $\bar c^{\mathrm{f}}_r\le\bar c_r$ by Lemma 3, and therefore
   $$\hat\mu\le\min_{r\in\Omega_E}\bar c^{\mathrm{f}}_r
     \le\min_{r\in\Omega_E}\bar c_r=\bar c^{\mathrm{F}}.$$
   Thus $\hat\mu$ is a valid under-estimator of the minimum reduced cost over
   the exact energy-feasible elementary route space. It remains valid under
   any $ng$ neighborhood size, under the 2-cycle filter, and under either
   certification kernel (energy-unaware DP or fine-grid energy-aware frontier
   pruning), because these relaxations either enlarge the walk space or remove
   non-elementary/infinitely-expensive walks, while every elementary route in
   $\Omega_E$ survives as shown in item 1.

**Proof.** Parts 1 and 2 are the observations above: for an elementary route
all arc masks are satisfied by branch feasibility, total demand
$\le Q_{\max}$ implies the quantized total index is $\le G$, and no
repetition occurs, so no memory test blocks a step. Part 3 follows by
combining the two inclusions with Lemma 3: the DP minimum is over a superset
and uses per-route costs no larger than the exact tensor costs. Note that the
DP may also contain non-elementary walks and battery-infeasible walks; this can
only decrease $\hat\mu$, preserving the inequality. If a recovered DP walk is
elementary and passes the exact battery check, it is a valid column; if it is
not, it is discarded and the bound remains unchanged. $\square$

## 6. Updated proof structure for Theorem B4 (decoupling legitimacy)

Recall Theorem B4 of the manuscript: for dual multipliers
$(\boldsymbol{\pi}^{(\iota)},\Sigma^{(\iota)})$ recorded at RMP iteration
$\iota$, the fine-grid re-pricing yields a valid reduced-cost under-estimator
and the refined bound $LB'$ is a valid global lower bound. The revised proof
runs through the following chain, using the revised Section 4.3.1 labels and
the propositions above.

**Assumptions.**
(A1) Payload monotonicity (M) holds on the physical tensor
($\hat c_{ij}(w)$ nondecreasing; runtime invariant).
(A2) The certification walk space on the fine grid is the $ng$-relaxation
described in Section 4.3.1, with floor-quantized demands; it is a superset of
the elementary energy-feasible route space in the current branch context.
(A3) The RMP snapshot has no active elastic slack variables, and the dual
convention is the one of Eq. `rc_formula` ($\Sigma=y_0+y_1$,
$-\Sigma=\mu_0$); $\Omega_E$ uses exact tensor-interpolated energy and
$E_{\mathrm{usable}}$ as the battery ceiling.
(A4) Floating-point guards are conservative on the lower-bound side
(tensor monotonicity tolerance, $-10^{-4}$ arc guard, certification threshold
$-10^{-3}$).

**Proof structure.**

1. **Per-route lower bound (Lemma 3).** For every exact route
   $r\in\Omega_E$, let $r^{\mathrm{f}}$ be its fine-grid floor-quantized
   representation. Lemma 3 gives
   $\bar c^{\mathrm{f}}(r^{\mathrm{f}})\le\bar c(r)$ for the fixed snapshot
   duals $(\boldsymbol{\pi}^{(\iota)},\Sigma^{(\iota)})$, and
   $E^{\mathrm{f}}(r^{\mathrm{f}})\le c_r\le E_{\mathrm{usable}}$.
2. **Superset and DP minimum (Proposition 1).** Since
   $\Omega_E\subseteq\mathcal{W}^{\mathrm{ng}}_G$, the exact DP value
   $\hat\mu^{(\iota)}=\min_{w\in\mathcal{W}^{\mathrm{ng}}_G}
   \bar c^{\mathrm{f}}(w)$ satisfies
   $$\hat\mu^{(\iota)}
     \le \min_{r\in\Omega_E}\bar c^{\mathrm{f}}(r^{\mathrm{f}})
     \le \min_{r\in\Omega_E}\bar c(r)
     =:\bar c^{\mathrm{F},(\iota)}.$$
   The DP/kernel is backward, uses the suffix loads and memory transition of
   Section 4.3.1, and either ignores the energy resource or uses a fine-grid
   energy gate $E^{\mathrm{f}}\le E_{\mathrm{usable}}$; ignoring energy
   enlarges the walk space, while the fine-grid gate retains every feasible
   route by Lemma 3 and Proposition 1(1), so in both cases the inequality
   holds.
3. **Farley monotonicity (Theorem B2 / Farley).** For the same snapshot,
   Theorem B2 (Anytime Farley Dual Bound) states that replacing
   $\bar c^{\mathrm{F},(\iota)}$ by any
   $\bar c^{\mathrm{grid}}\le\bar c^{\mathrm{F},(\iota)}$ preserves validity:
   $$LB_{\mathrm{Farley}}^{(\iota)}(\hat\mu^{(\iota)})
     =Z_{\mathrm{RMP}}^{(\iota)}
      +K\min\big(0,\hat\mu^{(\iota)}\big)
     \le Z_{\mathrm{RMP}}^{(\iota)}
      +K\min\left(0,\bar c^{\mathrm{F},(\iota)}\right)
     \le Z_{\mathrm{IP}}^{*}.$$
   The first inequality uses $K\ge0$ and monotonicity of
   $t\mapsto\min(0,t)$ together with
   $\hat\mu^{(\iota)}\le\bar c^{\mathrm{F},(\iota)}$; the second is Theorem B2.
4. **Taking maxima over snapshots and tree nodes.** The refined bound
   $$LB'=\max\left\{LB_{\mathrm{tree}},\;
       \max_{\iota'}\left[Z_{\mathrm{RMP}}^{(\iota')}
       +K\min\big(0,\hat\mu^{(\iota')}\big)\right]\right\}$$
   is valid because each inner quantity is a valid lower bound on
   $Z_{\mathrm{IP}}^{*}$ and $LB_{\mathrm{tree}}$ is a valid inherited lower
   bound; hence $LB'\le Z_{\mathrm{IP}}^{*}$ and $LB'\ge LB_{\mathrm{tree}}$
   by construction.
5. **Role of energy pruning / closure gate.** Lemma 2 ensures that exact
   pruning and exact closure never remove a feasible route. In the
   energy-aware frontier kernel `_kernel_v2`, the gate is applied to the
   fine-grid relaxed energy $E^{\mathrm{f}}\le c_r$; no feasible route is
   removed because $E^{\mathrm{f}}\le c_r\le E_{\mathrm{usable}}$, while any
   extra relaxed-feasible walks only enlarge the relaxation and cannot
   increase $\hat\mu$. Recovered columns are always re-evaluated with exact
   `route_cost` and exact elementarity before entering the master.
6. **Conclusion.** Combining steps 1--5, $\hat\mu^{(\iota)}$ is a legal
   reduced-cost under-estimator, the refined bound is a valid lower bound on
   $Z_{\mathrm{IP}}^{*}$, and the monotone tree envelope remains valid. This
   is the updated proof of Theorem B4; the role of Lemma 3/Proposition 1 is to
   supply the two inequalities
   $\bar c^{\mathrm{f}}\le\bar c$ and
   $\hat\mu\le\bar c^{\mathrm{F}}$ that Theorem B4's statement uses.

## 7. Independent small-instance validation interface

The following interface is intended for a standalone verification harness
(no changes to `src/` or `paper/`); it exposes exactly the quantities used in
Lemmas 1--3 and Proposition 1 on instances small enough for brute-force
enumeration ($N=4$--$6$).

**Input bundle (JSON/NPZ).**
- `N`, `demands_g` (integer grams, length $N+1$, depot demand $0$),
  `Q_max_g`, `E_usable` (J or kJ with a fixed unit tag);
- `arc_mask` ($(N+1)\times(N+1)$ boolean: branch-context allowed arcs),
  `close_ok`/`end_ok` masks, `K`, `pi` (length $N$), `sigma`;
- 21-level tensor `M` of shape $(N+1,N+1,21)$ in J (folded
  $\hat c_{ij}$), payload grid `q_grid`; fine grid size `G_fine` (126/1020);
  `ng_size` and static/dynamic neighborhood masks; seed and tolerance.

**Engine-side interfaces to call.**
- `aero_gcs.engine.ArcCosts(tensor, demands_g)`:
  `cost(u,v,load_g)`, `route_cost(route)`, `_inv_step`;
- `aero_gcs.engine.Pricer(costs, K, ng_size, ...)`:
  `dem_grid`, `_fine_cost_table()`, `exact_ng4_dp(pi, sigma, bctx, n_bits=...)`,
  `_walk_dp_route(...)` (recovered walk), `a_star(...)` (in-loop labels);
- `aero_gcs.engine.BranchCtx` / test mask with `arc_mask_matrix()`,
  `close_ok`, `end_ok`, `arc_ok`;
- `aero_gcs.online.OnlineArcOracle`:
  `arc_energy`, `route_cost`, `replay_route`, `arc_lower_bound`;
- `aero_gcs.physics`: `evaluate_3d_arc_branches` returns
  `(branch, lb, ub)` with the per-arc `lb <= ub` canary.

**Brute-force reference.**
1. Enumerate all sequences of distinct customers of length $1\le m\le N$
   with total demand $\le Q_{\max}$ and all arcs allowed; form
   $r=[0,i_1,\dots,i_m,0]$. Compute suffix loads
   $w^{r}_{i_t}=\sum_{s>t}q_{i_s}$ and exact `route_cost(r)`;
   compute $\bar c_r=c_r-\sum_{i\in r}\pi_i-\Sigma$. Keep
   $\Omega_E=\{r: c_r\le E_{\mathrm{usable}}\}$.
2. For Lemma 1, enumerate all prefixes $P$ (including empty) of length
   $0,\dots,N-1$ allowed by a given label's memory; for synthetic label pairs
   satisfying (D), assert that every feasible completion of label 2 has a
   completion of label 1 with
   $\bar c_{\text{full}}^{(1)}\le\bar c_{\text{full}}^{(2)}$,
   $E_{\text{full}}^{(1)}\le E_{\text{full}}^{(2)}$, and total load
   $\le Q_{\max}$.
3. For Lemma 3, for each $r\in\Omega_E$ compare
   $E^{\mathrm{f}}(r)$ from `_fine_cost_table()` at
   `dem_grid`-quantized suffix loads against `route_cost(r)`; assert
   $E^{\mathrm{f}}(r)\le c_r+10^{-9}$ and
   $\bar c^{\mathrm{f}}_r\le\bar c_r+10^{-9}$.
4. For Proposition 1, compute
   $\hat\mu$ by `exact_ng4_dp` (energy-unaware) and, when available, by the
   frontier kernel (`_kernel_v2` / `frontier_mu_numba`) with the fine-grid
   energy gate; assert in both cases
   $\hat\mu\le\min_{r\in\Omega_E}\bar c_r+10^{-9}$. If the test uses full
   memory ($ng$ = all customers) and no energy gate, also compare $\hat\mu$
   against the minimum reduced cost over all enumerated walks (the test kernel
   pattern in `tests/test_frontier_kernel.py`).
5. For Lemma 2/closure, assert every suffix state along a feasible route has
   $E_i\le E_{\mathrm{usable}}$; any recovered route with exact
   `route_cost > E_usable` must be rejected; any accepted column must satisfy
   exact battery and elementarity.
6. For Theorem B4, for random snapshots $(\pi,\Sigma)$ compute
   $\bar c^{\mathrm{F}}$ from the brute-force $\Omega_E$, verify
   $\hat\mu\le\bar c^{\mathrm{F}}$, and verify
   $Z_{\mathrm{RMP}}+K\min(0,\hat\mu)\le Z_{\mathrm{IP}}^*$ on small
   instances whose integer optimum is obtained by exhaustive set partitioning.

**Suggested recorded fields per instance:** `min_rc_exact`, `mu_hat_dp`,
`gap_mu_to_exact = mu_hat_dp - min_rc_exact` (must be $\le0$),
`max_energy_violation`, `recovered_route_valid`, `dominance_counterexamples`
(must be empty), and `floor_lower_bound_violations` (must be empty).
