# 04. Crank–Nicolson finite differences: truncation error, stability, the kink, Rannacher, PSOR

This note derives the finite-difference pricer: the log transform that gives constant coefficients, the Crank–Nicolson (CN)
stencil and its truncation error O(Δτ² + Δx²) (with the leading error term in closed form, including the part caused by
the payoff kink), von Neumann stability and why CN, while unconditionally stable, lets the kink produce oscillations,
Rannacher's implicit-Euler start-up that removes them, and the American problem as a linear complementarity problem (LCP)
solved by projected SOR (PSOR). Conventions (r, q, σ, T, theta as ∂V/∂t per year) are those of
[note 01](01-black-scholes.md). Each claim is checked numerically in
[notebook 04](../../notebooks/04-finite-difference.ipynb) (map in the last section). The code is
`cpp/src/finite_difference.cpp`, exposed as `optlib.fd_price` and `optlib.FDConfig`.

Notation: τ = T − t (time to expiry), x = ln S, ν = r − q − σ²/2, M = `n_space` intervals, N = `n_time` steps,
Δτ = T/N, R = `rannacher_steps`, λ = σ²Δτ/Δx² (the parabolic mesh ratio).

## 1. Log transform: constant coefficients

The Black–Scholes PDE in calendar time is V_t + ½σ²S²V_SS + (r − q)SV_S − rV = 0. With x = ln S the chain rule gives
S∂_S = ∂_x and S²∂_SS = ∂_xx − ∂_x, and with τ = T − t, V_t = −V_τ:

  V_τ = L V,   L = (σ²/2) ∂_xx + ν ∂_x − r,   ν = r − q − σ²/2,   V(0, x) = payoff(eˣ).

All coefficients are constant. On a uniform x-grid the discrete operator is therefore the same at every node, which is
what makes the Fourier (von Neumann) analysis below exact rather than local. A uniform grid in x is also a geometric
grid in S, denser where S is small, which is natural for a lognormal price.

Going back to S: Δ = V_S = V_x/S and Γ = V_SS = (V_xx − V_x)/S². With theta = ∂V/∂t = −V_τ, the PDE reads
−theta = (σ²/2)(S²Γ + SΔ) + νSΔ − rV. The notebook checks this identity on the closed-form Greeks at S = 95, K = 110,
T = 0.7, r = 5%, q = 2%, σ = 0.25 (residual below 10⁻¹⁰). It also checks the exact x-derivatives used in section 3
against the Greeks and against finite differences of the price (third and fourth derivatives to 10⁻⁴).

## 2. Grid and boundary conditions

**Grid.** x_j = ln S₀ + (j − M/2)Δx, j = 0…M, with M even. S₀ is the centre node exactly (`fd_price` stores S₀ itself
there), so the price is read off a node and never interpolated. The half-width is

  L = max(w σ√T, 0.5),   Δx = 2L/M,   w = `width_sd` (default 5).

Under the risk-neutral measure X_T − x₀ ~ N(νT, σ²T). For w = 5 the probability of ending outside the grid is
Φ(−5 − m) + Φ(−5 + m), with m = ν√T/σ. That is below 10⁻⁶ at the notebook's parameters. The floor 0.5 matters only
for tiny σ√T (for example T = 0.01, σ = 0.2: 5σ√T = 0.1). It keeps the grid wide enough for the boundary values to
be accurate and keeps Δx = 1/M from collapsing to zero with T.

**Dirichlet boundaries.** These are the discounted asymptotes, floored at 0:
* call: V(τ, x_0) = 0 and V(τ, x_M) = max(S_M e^{−qτ} − K e^{−rτ}, 0);
* put: V(τ, x_0) = max(K e^{−rτ} − S_0 e^{−qτ}, 0) and V(τ, x_M) = 0.

For American exercise, each boundary value is replaced by its maximum with the payoff. Because the boundary nodes sit
about w standard deviations out, the error they introduce decays like a Gaussian tail in w. At a fixed Δx (with M
scaled with w), the notebook measures how far the price moves against w = 8:
* w = 3 moves it by between 10⁻⁷ and 10⁻⁶;
* w = 4 moves it by between 10⁻¹² and 10⁻¹⁰;
* the default w = 5 moves it by less than 10⁻¹².

**Independent implementation.** A NumPy/SciPy re-implementation of exactly this scheme (banded solver, Python PSOR)
reproduces `fd_price` to 10⁻¹¹ for European options. That includes the floored half-width at T = 0.01 with S₀ = 100.37
and the upwinded stencil at σ = 10⁻⁶ (section 3). It reproduces American prices to 10⁻⁹ (PSOR tolerance).

## 3. The Crank–Nicolson stencil and its error

**Space.** Central differences give L_h V_j = a V_{j−1} + b V_j + c V_{j+1}, with

  α = σ²/(2Δx²),   β = ν/(2Δx),   a = α − β,   c = α + β,   b = −a − c − r.

These are used whenever α ≥ |β|, that is |ν|Δx ≤ σ², which keeps a, c ≥ 0 (the discrete maximum principle; section 6
needs a, c > 0). It holds by a wide margin at any reasonable σ (σ = 0.2, ν = 0.01: Δx ≤ 4). For near-zero σ the
convection term is upwinded instead: a = α + max(−ν, 0)/Δx and c = α + max(ν, 0)/Δx, still with b = −a − c − r. That
is first order in Δx but keeps a, c ≥ 0.

**Time.** This is the θ-scheme (I − θhL_h)V^{new} = (I + (1−θ)hL_h)V^{old}: θ = ½ is Crank–Nicolson, θ = 1 is
implicit Euler (IE). The boundary values at the new time are moved to the right-hand side. The interior system is
tridiagonal with constant coefficients (−θha, 1 − θhb, −θhc). The Thomas algorithm (Gaussian elimination without
pivoting) solves it in O(M) operations. It is stable here because the matrix is strictly diagonally dominant:
1 − θhb = 1 + θh(a + c + r) > θh(a + c).

**Truncation error (symbols).** Constant coefficients make the Fourier modes eᵏˣ eigenfunctions of both L and L_h:

  L_h eᵏˣ / eᵏˣ = 4α sinh²(kΔx/2) + 2β sinh(kΔx) − r = L(k) + Δx² (σ²k⁴/24 + νk³/6) + O(Δx⁴),

with L(k) = σ²k²/2 + νk − r. In operator form, L_h = L + Δx² D + O(Δx⁴) with D = (σ²/24)∂⁴ + (ν/6)∂³. Per time step,
the exact propagator is e^{z} (z = hL). CN replaces it by (1 + z/2)/(1 − z/2) = e^{z} + z³/12 + O(z⁴). IE replaces it
by 1/(1 − z) = e^{z} + z²/2 + O(z³). So the local truncation error is O(Δτ³ + ΔτΔx²) per step and the global error is
O(Δτ² + Δx²). The notebook checks the three expansions, including that the remainders scale as Δx⁴ (factor 16 per
halving) and as z⁴ and z³.

**Leading global error.** Write the error as e = U − V, with U the discrete and V the exact solution. It has three
parts, each derived from an exact solution of an error equation.

*Space.* The semi-discrete solution satisfies U_τ = L_h U, so e_τ = L e + Δx² D V. Because D commutes with L
(constant coefficients) and V_τ = LV, the function τ·DV solves this equation with zero initial value:
∂_τ(τ DV) = DV + τ D L V = DV + L(τ DV). Hence e_space = Δx² T D V at τ = T.

*Time.* Each CN step adds (Δτ³/12) L³V. Over T/Δτ steps this sums to +(T/12)Δτ² V_τττ (V_τττ = L³V). Each
Rannacher step (two IE half-steps of h = Δτ/2) adds 2·(h²/2)L²V = (Δτ²/4)L²V, carried forward by the exact solution
operator, so R steps add (R/4)Δτ² V_ττ.

*Kink.* The payoff is not smooth, so the space term above is not the whole story. Sampling it on the grid is
equivalent, at leading order, to evolving a slightly different initial value. Near the strike the payoff behaves like
J·(x − k)₊, with slope jump J = K in x. The Fourier transform of (x)₊ is −1/ξ², so sampling at spacing Δx adds the
aliased copies:

  Σ_{m≠0} −e^{2πimθ} / (ξ + 2πm/Δx)² → −Δx² Σ_{m≠0} e^{2πimθ}/(4π²m²) = −(Δx²/2) B₂(θ)   (ξ → 0).

Here θ ∈ [0, 1) is the position of ln K between nodes and B₂(θ) = θ² − θ + 1/6 is the Bernoulli polynomial from the
tree's odd/even law in [note 03](03-binomial.md). A constant in Fourier space is a point mass, so the grid behaves as if
the payoff carried an extra mass −(Δx²/2)B₂(θ)·J at the strike. Evolving it gives J·e^{−rT}·(density of X_T at ln K),
which equals K e^{−rT}φ(d₂)/(σ√T) = S²Γ. Hence e_kink = −(Δx²/2) B₂(θ) S²Γ. Altogether:

  e ≈ Δx² { T [ (σ²/24) V_xxxx + (ν/6) V_xxx ] − ½ B₂(θ) S²Γ } + Δτ² { (R/4) V_ττ + (T/12) V_τττ }.

The notebook evaluates this formula with exact x-derivatives of the Black–Scholes price, using Hermite polynomials, and
compares it with the measured error in 36 cases (call and put, K = 90, 100, 115, T = 0.5 and 2, three grids):
* with the strike on a node, it agrees to 0.1%;
* otherwise it agrees to 2%, or to 2·10⁻⁸ absolute where the error itself nearly vanishes.

On a fine space grid, where the time part dominates (3200 nodes, ATM, T = 0.5, N = 50 and 100):
* from R = 2 on, each further Rannacher step adds (Δτ²/4)V_ττ, to 0.2%;
* the full formula, including the + sign of the CN term, matches to 0.1% for R = 2, 3 and 4;
* with a single Rannacher step the formula is off by 2.6% (N = 50) and 1.1% (N = 100), because one step leaves part of
  the non-smooth start un-damped (section 5).

Consequences:
* **Second order.** When the strike is on a node at every size (ATM, since S₀ is the centre node), halving Δx and Δτ
  divides the error by exactly 4. The notebook fits a log–log slope of −2 (within 0.005) for M = 100 … 3200 with N =
  M/2, and every successive ratio lies in [3.9, 4.1] (`figures/04-convergence.png`).
* **Off-node strikes.** The error is still O(Δx²), but its constant moves with θ. As M changes, θ changes, and the
  error oscillates inside an O(Δx²) envelope, exactly like the tree's oscillation but two orders smaller. For K = 110 the
  notebook isolates the kink part of the error and checks that, divided by Δx², it equals −B₂(θ)S²Γ/2 to within 2% of
  its amplitude S²Γ/12. This is the right panel of the figure.
* **Grid placement.** Moving S₀ between nodes changes nothing but θ. Since B₂ ranges over [−1/12, 1/6], the kink term
  never exceeds Δx²S²Γ/12. It is largest when a node sits on the strike, and the error stays O(Δx²) uniformly in S₀.
  For T = 0.01 (half-width floored at 0.5, Δx = 1/400) and S₀ = 100 … 101 in steps of 0.05:
  * the formula predicts the error to 1% of that uniform bound;
  * the error stays within 1.02× the bound and below 5·10⁻³;
  * the largest error measured is 1.6·10⁻³, at θ = 0.

## 4. Von Neumann stability, and why the kink oscillates

For the mode e^{ijξ} (ξ ∈ [−π, π]) the discrete operator has symbol

  L̂(ξ) = a e^{−iξ} + b + c e^{iξ} = −(a + c)(1 − cos ξ) − r + i(c − a) sin ξ,

so Re L̂ ≤ −r ≤ 0 (r ≥ 0; with r < 0 the growth e^{|r|τ} is genuine). The θ-scheme multiplies the mode by
g(ξ) = (1 + (1−θ)z)/(1 − θz), z = Δτ L̂(ξ). For θ = ½, |1 + z/2| ≤ |1 − z/2| ⇔ Re z ≤ 0. So **CN is unconditionally
stable**, |g| ≤ 1 for every ξ and every Δτ, and so is IE. The notebook checks this over 2001 frequencies and Δτ from
10⁻⁵ to 10³.

**Not L-stable.** At the highest grid frequency ξ = π, z = −Δτ(4α + r) is real and large when λ is large:

  g_CN(π) = (1 − λ − rΔτ/2)/(1 + λ + rΔτ/2) → −1,   g_IE(π) (step Δτ/2) = 1/(1 + λ + rΔτ/2) → 0.

CN damps the stiffest modes less and less as λ grows, and flips their sign at every step. IE kills them; it is
L-stable. Smooth data has almost nothing in those modes. The payoff kink has a lot: its second difference is a discrete
delta, whose spectrum is flat up to ξ = π.

**Exact prediction of the discrete gamma.** Let W = V_xx − V_x, so that S²Γ = W. W solves the same PDE (L commutes
with ∂_x) with initial value payoff'' − payoff' = K δ(x − ln K) for a call or a put. On the grid, the second minus first
central difference of the sampled payoff is a discrete delta of mass K at the strike node, up to O(Δx²). Since the
discrete difference operators commute with the scheme, on an unbounded grid

  S² Γ_h(m) = (K/Δx) · (1/2π) ∫_{−π}^{π} G(ξ) e^{iξm} dξ,   G(ξ) = g_IE(ξ)^{2R} · g_CN(ξ)^{N−R},

at the node m steps from the strike. The modes near ξ = π carry the factor ≈ (−1)^{N−R}, so the error alternates in
sign from node to node and from one N to the next. The notebook studies a short-dated ATM call (T = 0.05) on 800 × 25
nodes, where λ = 51.2, g_CN(π) = −0.962 and g_IE(π) = 0.0192. (At the defaults, 400 × 200, and T = 0.05, λ = 1.6 and
g_CN(π) = −0.23, so 200 CN steps erase these modes by themselves.)
* The formula reproduces the library's gamma to 10⁻⁶ relative, with and without Rannacher, at the money and at several
  nodes around it.
* Without Rannacher the ATM gamma is 1.53 for N = 24, against the true 0.089: 17 times too large.
* Its error changes sign with the parity of N (+, −, +, − for N = 24 … 27).

## 5. Rannacher's start-up

Rannacher (1984) proposed replacing the first R time steps by 2R implicit-Euler half-steps (Δτ/2 each).

* **What it removes.** Each half-step multiplies the stiff modes by 1/(1 + λ + rΔτ/2). Four of them reduce the kink's
  high-frequency content by about λ⁻⁴ before CN ever sees it. After that the solution is smooth, and CN's poor damping
  of the stiff modes no longer matters.
* **What it costs.** IE is only first order per step, but it is used for a fixed number of steps, so its contribution
  is (R/4)Δτ² V_ττ (section 3), which is still O(Δτ²). Second order is kept. Giles and Carter (2006) show that two
  steps (four half-steps) are needed to recover second-order convergence of the Greeks, not just of the price.

Gamma on the grid nodes within K e^{±3σ√T}, for the T = 0.05 ATM call on 800 × 25 nodes (`figures/04-gamma-rannacher.png`).
The true gamma has a single local maximum. The FD gamma has:
* 5 local maxima without Rannacher;
* 2 with one Rannacher step;
* 1 with two steps (the default), and that profile is within 1% of the peak Black–Scholes gamma.

At the defaults (T = 0.05, λ = 1.6) even plain CN gives one maximum: the oscillation is a large-λ phenomenon.

The price shows the same thing. Take the family N = M/32 (λ grows as Δx shrinks), ATM call, T = 0.5:
* plain CN converges only at first order: errors −2.3·10⁻², −1.16·10⁻² and −5.8·10⁻³ for M = 1600, 3200 and 6400
  (ratios 2.0);
* with Rannacher the ratios are 4.0.

## 6. American exercise: an LCP solved by PSOR

**Continuous problem.** The value must dominate the payoff g, satisfy the PDE where it is not exercised, and in every
case satisfy V_τ − LV ≥ 0. As a linear complementarity problem:

  V − g ≥ 0,   V_τ − LV ≥ 0,   (V − g)(V_τ − LV) = 0.

**Discrete problem.** Each θ-step becomes A V = rhs, with A = tridiag(−θha, 1 − θhb, −θhc) and rhs = (I + (1−θ)hL_h)V^{old}
plus the boundary terms. The LCP version is

  A V − rhs ≥ 0,   V − g ≥ 0,   (V − g)ᵀ(A V − rhs) = 0.

**PSOR.** Sweep j = 1 … M−1 and set

  y_j = (rhs_j − A_{j,j−1}V_{j−1} − A_{j,j+1}V_{j+1})/A_{jj},   V_j ← max(g_j, V_j + ω(y_j − V_j)),

using the already-updated V_{j−1}. Stop when a sweep changes no value by more than `psor_tol`. If that has not
happened after `psor_max_iter` sweeps, throw `std::runtime_error` (Python `RuntimeError`). The sweeps start from the
unconstrained (Thomas) solution projected onto the payoff. That start is already exact deep in the continuation region,
and PSOR converges from any start anyway.

**Why PSOR converges.** Cryer's theorem (1971) says PSOR converges for 0 < ω < 2 when A is symmetric positive
definite. Our A is not symmetric (a ≠ c because of the convection term), but it is diagonally similar to a symmetric
matrix:
* With D = diag(ρʲ), ρ = √(a/c) (real because a, c > 0), the matrix D⁻¹AD has off-diagonal entries −θh√(ac) on both
  sides.
* It is strictly diagonally dominant with positive diagonal, since 1 + θh(a+c+r) > 2θh√(ac) by AM–GM. So it is
  symmetric positive definite.
* The LCP is invariant under this change of variables, V = DW. Positive diagonal scaling preserves both inequalities and
  the complementarity.
* A PSOR sweep on (D⁻¹AD, D⁻¹rhs, D⁻¹g) produces exactly D⁻¹ times the iterates of PSOR on (A, rhs, g): the update of
  row j is scaled by ρ⁻ʲ throughout.

Hence our PSOR converges for every ω ∈ (0, 2), which is why `fd_price` requires that range. The notebook checks, for the
defaults at T = 1, that a, c > 0, that D⁻¹AD is symmetric and positive definite, and that the computed LCP solution
satisfies complementarity to 10⁻¹².

**Rate.** For the linear part, the Jacobi iteration matrix of the symmetrized system has spectral radius

  ρ_J = 2θh√(ac) cos(π/M) / (1 + θh(a + c + r)),

which is about λ/(2 + λ) for θ = ½. Young's theory for this consistently ordered tridiagonal matrix gives the optimal
ω* = 2/(1 + √(1 − ρ_J²)) and, for ω ≤ ω*, an SOR contraction factor ρ_ω = [(ωρ_J + √(ω²ρ_J² − 4(ω−1)))/2]².
* Defaults, T = 1 (λ = 8): ρ_J = 0.80 (matching the eigenvalues to 10⁻¹⁰), ω* = 1.25, and ρ_{1.2} = 0.43. Young's
  formula agrees with the eigenvalues of the SOR matrix to 1%; those eigenvalues of a non-normal matrix are themselves
  only that accurate.
* 1600 × 800 grid (λ = 32): ρ_J = 0.941 and ω* = 1.495.

The default ω = 1.2 is safely below ω* in both cases.

**Stopping rule.** If the last sweep changed nothing by more than tol, the iterate is within about tol·ρ_ω/(1 − ρ_ω)
of the exact discrete LCP solution. In the notebook, one American-put step stopped at 10⁻¹⁰ lies within that bound of
the same PSOR run to 10⁻¹⁵. Over N steps these errors accumulate at most additively. This is why the tests compare
American and European prices to 10⁻⁶ when early exercise has no value.

**Results.**
* American put, K = 100, T = 1, S = 80 … 120: FD on 1600 × 800 nodes agrees with the N/N+1-averaged CRR tree at
  N = 5000 (note 03) within 2·10⁻³ everywhere. The largest difference measured is below 3·10⁻⁴
  (`figures/04-american-vs-tree.png`).
* An American call with q = 0 and an American put with r = 0 (q = 2%) equal the European FD price to 10⁻⁶ for
  K = 80, 100, 125 and T = 0.25, 2. The discrete continuation value stays above the payoff, so the projection never
  binds; note 03 gives the Jensen argument.
* American ≥ European on the 12-case grid.

## 7. Greeks and robustness

* **Delta and gamma.** Central differences at the S₀ node: V_x ≈ (V₊ − V₋)/(2Δx) and V_xx ≈ (V₊ − 2V₀ + V₋)/Δx²,
  then Δ = V_x/S₀ and Γ = (V_xx − V_x)/S₀² (section 1). Both are O(Δx²).
* **Theta.** Taken from the first two time steps with the second-order one-sided formula
  theta ≈ (−3V(t=0) + 4V(Δτ) − V(2Δτ))/(2Δτ), where V(t = kΔτ) is the solution at τ = T − kΔτ.
* **Accuracy.** On the 12-case grid at the defaults, the delta, gamma and theta errors are below 3·10⁻⁵, 4·10⁻⁶ and
  7·10⁻⁴ per year. Halving Δx and Δτ divides the ATM errors of all three by 4.0 ± 0.1.
* **Vega and rho** are NaN: the grid does not differentiate with respect to σ or r.
* **Exercise region.** Deep in the exercise region of an American put (S₀ = 70, K = 100) the price is exactly K − S₀
  and theta is exactly 0. The central differences of the linear payoff give exactly Δ = −sinh(Δx)/Δx and
  Γ = (sinh(Δx)/Δx − 4sinh²(Δx/2)/Δx²)/S₀ = Δx²/(12S₀)·(1 + O(Δx²)). These are not artefacts: they are the O(Δx²)
  difference errors on a function whose true gamma is 0.
* **Near-degenerate inputs.**
  * T = 10⁻⁶: σ√T = 2·10⁻⁴ is below Δx, so the grid cannot resolve the time value, but that time value is at most
    S σ√T φ(0) ≈ 8·10⁻³. The price is finite and within 10⁻² of Black–Scholes.
  * σ = 10⁻⁶: central differences would give a < 0 or c < 0, so the convection is upwinded (section 3). The price is
    within 10⁻² of the discounted forward intrinsic e^{−rT}(F − K)⁺.
* **Invalid input.** Odd or too small `n_space`, `n_time` < 2, `width_sd` ≤ 0, ω outside (0, 2), `psor_tol` ≤ 0,
  `psor_max_iter` = 0, and invalid option or market data all raise `ValueError` (C++ `std::invalid_argument`).

## Verified in notebook 04

[`notebooks/04-finite-difference.ipynb`](../../notebooks/04-finite-difference.ipynb) checks, with executed output:

| Claim | Section | Check in notebook |
|---|---|---|
| PDE in x; Δ = V_x/S, Γ = (V_xx − V_x)/S² | 1 | identity on BS Greeks to 1e−10 (S = 95, K = 110, T = 0.7, q = 2%, σ = 0.25); exact x-derivatives vs Greeks and finite differences (1e−4) |
| Probability outside ±5 sd below 1e−6; width insensitivity | 2 | Gaussian tail; price changes vs width 8 at fixed Δx: w = 3 in (1e−7, 1e−6), w = 4 in (1e−12, 1e−10), w = 5 below 1e−12 |
| Library implements the stated scheme (S₀ node, floor 0.5, boundaries, upwinding, Rannacher, PSOR) | 2, 3, 6 | independent NumPy implementation: European 1e−11 (incl. T = 0.01, σ = 1e−6), American 1e−9 |
| Symbol expansions of L_h, CN, IE | 3 | leading terms to 1%, remainders scale as Δx⁴ (×16), z⁴, z³ |
| Leading global error (space, kink B₂(θ), time incl. Rannacher) | 3 | 36 cases: 0.1% on a node, 2% (or 2e−8) otherwise |
| Rannacher term (R/4)Δτ²V_ττ, CN term +(T/12)Δτ²V_τττ; R = 1 residual | 3 | increments to 0.2%, full formula to 0.1% for R = 2–4; R = 1 off by 2.6% and 1.1% |
| Second order, slope −2 | 3 | slope −2 within 0.005; ratios in [3.9, 4.1] (`figures/04-convergence.png`) |
| Off-node error constant −B₂(θ)S²Γ/2 | 3 | K = 110, 72 grid sizes: within 2% of S²Γ/12 |
| Uniform O(Δx²) error in S₀, kink term ≤ Δx²S²Γ/12 | 3, 7 | T = 0.01, S₀ = 100 … 101: formula to 1% of the bound, error ≤ 1.02 × bound, worst 1.6e−3 < 5e−3 |
| Unconditional stability; CN not L-stable | 4 | max \|g\| ≤ 1 over ξ, Δτ ∈ [1e−5, 1e3]; g_CN(π) → −1, g_IE(π) → 0 |
| λ = 51.2, g_CN(π) = −0.962, g_IE(π) = 0.0192; defaults λ = 1.6, g = −0.23 | 4 | closed forms vs symbol, to the quoted digits |
| Fourier formula for the discrete gamma; 1.53 vs 0.089 (×17); sign alternates with N | 4 | library vs formula to 1e−6 relative, at and around the money, with and without Rannacher |
| Local maxima 5 / 2 / 1 for R = 0 / 1 / 2; 1 at the defaults; Rannacher profile within 1% of the peak BS gamma | 5 | gamma profile on nodes within K e^{±3σ√T} (`figures/04-gamma-rannacher.png`) |
| Plain CN first order at large λ (−2.3e−2, −1.16e−2, −5.8e−3); Rannacher second order | 5 | values to 2%, ratios in [1.9, 2.1] vs [3.9, 4.1] |
| Symmetrization D⁻¹AD SPD, so PSOR converges for ω ∈ (0, 2); LCP complementarity | 6 | symmetry to 1e−12, positive eigenvalues; complementarity 1e−12 |
| ρ_J = 0.80, ω* = 1.25, ρ_{1.2} = 0.43; 1600 × 800: 0.941, 1.495 | 6 | ρ_J vs eigenvalues 1e−10; Young vs SOR eigenvalues 1% |
| PSOR stopping error ≤ tol·ρ/(1 − ρ) | 6 | tol 1e−10 vs run to 1e−15 |
| American put vs tree within 2e−3 (measured < 3e−4) | 6 | S = 80 … 120 (`figures/04-american-vs-tree.png`) |
| American call q = 0, put r = 0 equal European; American ≥ European | 6 | 1e−6 over K, T grid |
| Greek errors < 3e−5, 4e−6, 7e−4; second order | 7 | 12-case grid; ATM ratios 4.0 ± 0.1 |
| Exercise region: price K − S₀, theta 0, Δ = −sinh(Δx)/Δx, Γ = Δx²/(12S₀)(1 + O(Δx²)) | 7 | exact to 1e−12; Γ vs Δx²/(12S₀) to 1e−4 |
| T = 1e−6 and σ = 1e−6 within 1e−2; errors raise | 7 | finite, bounds; RuntimeError for PSOR, ValueError for invalid inputs |
