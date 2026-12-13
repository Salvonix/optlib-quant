# 05. Greeks by bump-and-reprice: truncation, roundoff, the optimal step, common random numbers

Every pricer in the library can be turned into a Greek calculator by *bumping*: reprice with a perturbed input and difference.
This note derives the two competing errors of a finite difference, the step that balances them, and why the recipe needs care
for Monte Carlo (common random numbers) and for lattices and grids (strike alignment). Conventions (r, q, σ, T, theta as ∂V/∂t per
year, vega and rho per unit) are those of [note 01](01-black-scholes.md). Each claim is checked numerically in
[notebook 05](../../notebooks/05-greeks-and-bumping.ipynb) (map in the last section). The code is
`python/optlib/bumps.py`, exposed as `optlib.bump_greeks` and `optlib.optimal_h`.

Notation: f is a smooth function (the price as a function of one input), ε = 2.22·10⁻¹⁶ is machine epsilon (the spacing of doubles at 1; the unit roundoff is ε/2),
V = f(x) is the price at the base point.

## 1. What `bump_greeks` computes

`bump_greeks(pricer, spec, mkt, h=None)` takes any callable `(OptionSpec, MarketData) -> float`, builds new `OptionSpec` and `MarketData`
objects for each bump, and returns `delta, gamma, vega, theta, rho`:

  delta = (V(S+h) − V(S−h)) / 2h,   gamma = (V(S+h) − 2V(S) + V(S−h)) / h²,
  vega = (V(σ+h) − V(σ−h)) / 2h,   rho = (V(r+h) − V(r−h)) / 2h,   theta = −(V(T+h) − V(T−h)) / 2h.

Theta is ∂V/∂t, and calendar time t advances as T falls, so theta = −∂V/∂T. If T − h ≤ 0 the lower point does not exist and
the one-sided formula of section 6 is used. Default steps are `optimal_h(x, 1) = ε^{1/3} max(|x|, 1)` (delta, vega, rho, theta) and
`optimal_h(S, 2) = ε^{1/4} max(|S|, 1)` (gamma), derived in section 4. The dictionary `h` can override the steps `S`, `S_gamma`,
`sigma`, `r`, `T`.

## 2. Truncation error

Taylor expansion about x, with f‴ etc. at x:

  f(x ± h) = f ± h f′ + (h²/2) f″ ± (h³/6) f‴ + (h⁴/24) f⁗ ± …

Subtracting and adding,

  (f(x+h) − f(x−h)) / 2h = f′ + (h²/6) f‴ + O(h⁴),
  (f(x+h) − 2f(x) + f(x−h)) / h² = f″ + (h²/12) f⁗ + O(h⁴).

The odd terms cancel in the symmetric difference, which is why the error is O(h²) and not O(h). For Black–Scholes in S the
derivatives are explicit: f′ = Δ, f″ = Γ = e^{−qT} φ(d₁)/(Sσ√T), f‴ = Γ′, f⁗ = Γ″. Because ∂d₁/∂S = 1/(Sσ√T) and φ′(d) = −dφ(d),

  Γ′ = −Γ g,   g = (1 + d₁/(σ√T)) / S,   Γ″ = Γ (g² − g′),   g′ = 1/(Sσ√T)² − (1 + d₁/(σ√T))/S².

Take the call S = 95, K = 110, T = 0.7, r = 5%, q = 2%, σ = 25%. The notebook checks Γ′ = 2.5264·10⁻⁴ and Γ″ = −4.3353·10⁻⁵ against
differences of the closed-form Γ (relative 10⁻⁶ and 10⁻⁵). At h = 0.4, 0.2, 0.1 the measured error of the central difference
divided by (h²/6)Γ′, and of the second difference divided by (h²/12)Γ″, equals 1 to within 5·10⁻⁴ (it is 1.0000 to four digits).

## 3. Roundoff error

Each priced value carries an absolute error of at most ε|V|. The numerator of the central difference is a difference of two such values,
so it is wrong by up to 2ε|V| and the quotient by up to ε|V|/h. The numerator of the second difference involves three values with
weights 1, −2, 1, so it is wrong by up to 4ε|V| and the quotient by up to 4ε|V|/h². Roundoff grows as h shrinks: this is the cancellation of nearly equal numbers.
(The bound treats the price error as if it were ε|V|; the actual error of a library price is a small multiple of that.)

## 4. The U-shape and the optimal step

Adding the two,

  E₁(h) = (h²/6)|f‴| + ε|V|/h,   E₂(h) = (h²/12)|f⁗| + 4ε|V|/h².

Setting E₁′ = 0 gives h|f‴|/3 = ε|V|/h², hence

  **h*³ = 3ε|V|/|f‴|,   E₁(h*) = h*²|f‴|/2,**

(at the minimum ε|V|/h* = h*²|f‴|/3, so E₁ = h*²|f‴|(1/6 + 1/3)). Setting E₂′ = 0 gives h|f⁗|/6 = 8ε|V|/h³, hence

  **h*⁴ = 48ε|V|/|f⁗|,   E₂(h*) = h*²|f⁗|/6.**

If V and the derivatives are of order one on the scale of x, then h* ∝ ε^{1/3} for the first derivative and h* ∝ ε^{1/4} for the second;
the best achievable errors scale as ε^{2/3} and ε^{1/2}. A second derivative is intrinsically harder: it divides the roundoff by h² and so needs a larger step and gives a larger minimal error.
`optimal_h` uses exactly these exponents.

**Scale.** For Black–Scholes the price is homogeneous of degree one in (S, K); scaling both by λ multiplies V by λ and f‴ by λ⁻²,
so h* scales by λ. The notebook verifies h*(λS, λK) = λ h*(S, K) to 10⁻⁹ for λ = 0.01, 10, 1000. That is why
the step is proportional to |x|, and the floor 1 in `max(|x|, 1)` covers parameters (σ, r, T) whose natural scale is of order one and x near 0.
At the point above, the formula h* = (3ε|V|/|Γ′|)^{1/3} is 0.365 times ε^{1/3}S (asserted within 0.005): the default is of the right order, a few times larger than the model optimum.

**Measured, in double precision.** The notebook measures the RMS error of both differences over 120 spots in [90, 100] on a log grid of h from 10⁻⁹
to 10 (`figures/05-error-vs-h.png`). The log–log slopes are +2 (delta, right of the minimum), −1 (delta, left), +2 and −2 for gamma
(asserted within 0.01, 0.1, 0.01, 0.02): truncation ∝ h², roundoff ∝ 1/h and 1/h². The measured minimum lies within a factor 3 of h* and its depth is within a factor 0.3 to 5
of E(h*) (the model is a worst-case bound on roundoff, so it need not match exactly). The default `optimal_h` is within a factor 3 of h*, and its error is within a factor 3 of the
minimum on the grid.

**Scaling in the noise level.** ε cannot be varied, so the notebook injects a known noise: the price is rounded to a multiple of δ (uniform error, variance δ²/12).
Then the mean-square error is (h²a)² + c²/h² for delta, with a = rms(f‴)/6 and c² = δ²/24 (the two independent roundings, divided by 2h), minimised
at h*⁶ = c²/(2a²); and (h²a)² + c²/h⁴ for gamma, with a = rms(f⁗)/12 and c² = δ²/2 (the weights 1, −2, 1 give 6 times the variance), minimised at h*⁸ = c²/a².
Hence h* ∝ δ^{1/3} and h* ∝ δ^{1/4}. For δ = 10⁻⁶, 10⁻⁷, 10⁻⁸ the measured argmin (on a grid with 6% spacing) agrees with the formula within 15%, and the fitted exponents lie within 0.05 of 1/3 (delta) and within 0.03 of 1/4 (gamma).

## 5. All five Greeks at the defaults

Vega, rho and theta are first derivatives in σ, r, T with natural scale O(1): their steps are `optimal_h(·, 1)`, about 6·10⁻⁶. With the defaults the five Greeks of the call
and the put at the point of section 2 agree with the closed forms to relative 10⁻⁷ (gamma 10⁻⁵); the unit tests assert the same on the 12-case grid (calls and puts, K = 80, 100, 125, T = 0.25, 2).

## 6. Theta and the one-sided step at expiry

A central step in T needs T − h > 0. With the three points T, T+h, T+2h, the combination (−3V(T) + 4V(T+h) − V(T+2h))/2h removes the O(h) term:

  −3V + 4V(T+h) − V(T+2h) = 2h V′ + 0·h² V″ − (2/3) h³ V‴ + O(h⁴),

(the h² coefficients are 4/2 − 4/2 = 0; the h³ coefficients are 4/6 − 8/6), so this estimates V_T with error −(h²/3)V_TTT: second order. It is exact for quadratics in T.
`bump_greeks` returns its negative as theta whenever T − h ≤ 0. The notebook verifies, at T = 0.3 (put, K = 100, σ = 30%), that theta's error is +(h²/3)V_TTT with V_TTT = −θ″(T) taken from a second difference of the closed-form
theta: the ratio measured/predicted is 0.795, 0.887, 0.940, 0.969 for h = 0.04, 0.02, 0.01, 0.005, tending to 1 linearly (|ratio − 1| < 6h + 0.02 asserted: the next Taylor term is O(h) relative); halving h divides the error by 3.58 then 3.77 (tending to 4).
It also checks that `bump_greeks` applies the formula bit for bit when h ≥ T, that a quadratic V = 3T² + T gives theta = −(6T + 1) to 10⁻¹², and that at T = 10⁻³ with h = 10⁻² every Greek is finite.

## 7. Monte Carlo: common random numbers

Let V̂(S) be the MC estimate from n paths, with price standard error SE = σ_V/√n.

*Independent seeds* for the up and down prices: the errors are independent, so Var((V̂₊ − V̂₋)/2h) = 2SE²/(4h²), i.e.

  sd = SE / (√2 h).

The noise *grows* as h shrinks, the same 1/h as roundoff, but with a far larger amplitude than ε. For the ATM call (K = 100, T = 1, σ = 20%, n = 20000, h = 6.06·10⁻⁴) SE = 0.0984 and the
predicted sd is 114.9; the measured sd over 300 base seeds is 107.0 (asserted within 20%; a sample sd of 300 values has 4% error). With 120 base seeds at h = 0.05 and 0.5 it is 1.37 and 0.137: ten times the step, one tenth the noise (ratio 0.1 asserted within 0.03).

*Same seed*: the up and down estimates are evaluated on the same normals Z_i, so V̂₊ − V̂₋ = (1/n)Σ[payoff(S+h, Z_i) − payoff(S−h, Z_i)]. Each summand is, for small h, 2h times the pathwise derivative of the payoff along path i, and the difference quotient tends to the
pathwise-delta estimator, whose standard deviation sd(pathwise delta)/√n does not depend on h. This is `mc_greeks_se(...).delta` = 0.00406; the measured sd with common random numbers is 0.00410 (within 20%) and, at h = 0.05, 0.5, is 0.00383 and 0.00379 (flat, asserted within 40%).
The sd falls by a factor 26 100 against the independent case (predicted 28 300; asserted within 30%). The mean of the bumped estimates over the 300 replications is within 4 standard errors of the mean of the exact delta.

*Requirement for the user:* the `pricer` passed to `bump_greeks` must be deterministic given its inputs, i.e. it must use the same seed on every call. `bump_greeks` itself calls the pricer many times and does not touch seeds.

## 8. Why bumping a lattice or a grid is noisy

[Note 03](03-binomial.md) shows N(V_N − V) = a + b B₂(ξ_N) + o(1), with b = −2e^{−rT}Kσ√T φ(d₂), B₂(x) = x² − x + 1/6 and ξ_N the fractional position of the strike among the terminal nodes: ξ = ⌈j_c⌉ − j_c, j_c = (N + ln(K/S)/s)/2, s = σ√(T/N).
The tree's own Greeks (note 03, section 6) are built so that this oscillation largely cancels (delta and gamma errors of 4·10⁻⁵ and 1.5·10⁻⁵ at N = 2000, as stated there). Bumping the *root* S is different: the value as a function of S now carries the oscillation with S as its argument.

Moving S moves the strike through the nodes: dj_c/dS = −1/(2sS), so dξ/dS = 1/(2sS) within a cell, and one cell has width 2sS in S (the nodes are 2s apart in ln S). Within a cell B₂′ = 2ξ − 1 and B₂″ = 2, so for h much smaller than a cell

* **delta noise** = (b/N)(2ξ − 1)/(2sS), with size up to |b|/(2NsS) = |b|/(2σ√(TN)·S), of order N^{−1/2}, which is *larger* than the O(1/N) price error;
* **gamma noise** = (b/N)·2·(1/(2sS))² = b/(2σ²TS²), which does *not* decay with N (because Ns² = σ²T). The identity K e^{−rT}φ(d₂) = S e^{−qT}φ(d₁) turns this into exactly **−Γ**: the bumped gamma is zero.

The vanishing gamma has a simple cause. While the set of in-the-money terminal nodes does not change, the tree value Σ_j f_j(S e^{s(2j−N)} − K) is a *linear* function of S, so a second difference finds no curvature. Curvature is concentrated at the kinks, where a node crosses the strike,
spaced 2sS apart; a step much smaller than the spacing almost never straddles one. The argument applies equally to the averaged tree (an average of two functions linear in S is linear in S).

For a spot step spanning many cells, the spread of B₂ over a period is 1/4, so |delta noise| ≤ (|b|/N)(1/4)/(2h) = |b|/(8Nh): the same 1/h shape as roundoff, with ε|V| replaced by |b|/(8N), vastly larger than ε|V| ≈ 10⁻¹⁵. Summing with the truncation term,
the worst error is bounded by min(|b|/(8Nh) + h²|Γ′|/6, |b|/(2NsS)), and the bound has the same U shape as section 4 with a much higher floor. The step must therefore be at least of the order of a cell, not ε^{1/3}S.

Same reasoning for the finite-difference grid of [note 04](04-finite-difference.md): the grid is centred on ln S₀ with S₀ on a node, nodes scale with S₀, and the discrete solve is a linear map of the payoff vector and the (linear in S₀) boundary values, so the value is again piecewise linear in S₀ and gamma by tiny bumps is zero. The cell is S₀Δx.

**Measured** (call, K = 110, S = 100, T = 1, σ = 20%, raw tree, N = 1000…1040, b = −15.245):

* with h = 10⁻³ (8·10⁻⁴ of a cell, which is 1.25 at N = 1020) the delta error divided by the prediction (b/N)(2ξ − 1)/(2sS) is a regression of slope 0.998 (asserted within 0.001) and intercept 4·10⁻⁵ (asserted within 5·10⁻⁶); the largest error is 1.10·10⁻² (asserted within 1%) and is within 10% of |b|/(2NsS) (N = 1020);
* the bumped gamma error, for ξ ∈ (0.05, 0.95), equals b/(2σ²TS²) = −Γ to relative 2·10⁻³ at N = 250, 1000, 4000, so the bumped gamma is zero (|·| < 10⁻⁶ for those N in 1000…1040), also with `AverageNN1` (N = 1000…1011); the true gamma is 0.01906;
* with larger steps the worst delta error over N is 9.9·10⁻³, 4.5·10⁻³, 1.7·10⁻³, 4.9·10⁻⁴, 6.0·10⁻⁴ at h = 0.1, 0.3, 1, 3, 10 (asserted within 0.5%), always under min(bound, plateau) (`figures/05-lattice-noise.png`). It is below 2·10⁻³ from h = 1 (0.8 cell) on.

For the table of section 9 the lattice and grid are therefore bumped with `S: 1`, `S_gamma: 2` and `sigma`, `r`, `T`: 10⁻². The cell is 1.265 for the tree at N = 1000 and 0.5 for the grid (400 intervals), so these steps are 0.8–1.6 cells (tree) and 2–4 cells (grid).
At the default (tiny) step both return gamma = 0 (|·| < 10⁻⁶, against a true 0.01955).

## 9. Comparison across pricers

European put, K = 105, S = 100, T = 1, r = 5%, q = 2%, σ = 20%. Rows are the exact closed form and the bumped values for each pricer.

| | delta | gamma | vega | theta | rho |
|---|---|---|---|---|---|
| exact | −0.487734 | 0.019552 | 39.103554 | −2.004847 | −57.619528 |
| bs, default h | −0.487734 | 0.019552 | 39.103554 | −2.004847 | −57.619528 |
| mc, 400 000 paths, fixed seed | −0.487726 | 0.018492 | 39.090764 | −2.003706 | −57.616383 |
| tree, N = 1000, AverageNN1 | −0.487920 | 0.019448 | 39.130976 | −2.011725 | −57.628399 |
| fd, 400 × 200 | −0.487777 | 0.019511 | 39.103361 | −2.010974 | −57.623135 |

Tolerances: bs 10⁻⁷ relative (gamma 10⁻⁵); mc 4 times the standard deviation of the bumped Greek over 40 other seeds (the standard deviations are delta 5.7·10⁻⁴, gamma 1.5·10⁻³, vega 4.4·10⁻², theta 5.2·10⁻³, rho 4.9·10⁻²); tree and fd 1% relative (O(1/N) and O(Δx² + Δτ²), constants of order 1–10 at these sizes).

## Verified in notebook 05

[`notebooks/05-greeks-and-bumping.ipynb`](../../notebooks/05-greeks-and-bumping.ipynb) checks, with executed output:

| Claim | Section | Check in notebook |
|---|---|---|
| Γ′ = −Γg, Γ″ = Γ(g² − g′) | 2 | against differences of closed-form Γ, relative 10⁻⁶ and 10⁻⁵ |
| Central error (h²/6)f‴, second-difference error (h²/12)f⁗ | 2 | h = 0.4, 0.2, 0.1: ratio to the law within 5·10⁻⁴ (1.0000) |
| E₁, E₂ and their minimisers h*³ = 3ε\|V\|/\|f‴\|, h*⁴ = 48ε\|V\|/\|f⁗\| | 3, 4 | measured slopes +2, −1, +2, −2 (within 0.01, 0.1, 0.01, 0.02); argmin within ×3 of h*; depth within 0.3–5 × E(h*) |
| `optimal_h` near-optimal | 4 | within ×3 of h*, error within ×3 of the grid minimum |
| h* ∝ δ^{1/3}, δ^{1/4} for injected rounding noise | 4 | argmin vs formula within 15%; fitted exponents within 0.05 of 1/3 and 0.03 of 1/4 |
| h* homogeneous of degree one in (S, K) | 4 | λ = 0.01, 10, 1000 to 10⁻⁹; ratio to ε^{1/3}S is 0.365 ± 0.005 |
| All five Greeks at the defaults | 5 | call and put, relative 10⁻⁷ (gamma 10⁻⁵) |
| One-sided theta formula; error +(h²/3)V_TTT; second order; exact for quadratics; finite at T = 10⁻³ | 6 | identical to the formula to 10⁻¹³; ratios 0.795, 0.887, 0.940, 0.969 (±0.002) → 1; error ratios 3.58, 3.77 (±0.02); 10⁻¹² |
| Independent seeds: sd = SE/(√2 h); common seeds: sd = `mc_greeks_se`, flat in h | 7 | 300 base seeds, 20%: 107.0 vs 114.9, 0.00410 vs 0.00406 (quoted values within 0.5%); factor 26 100 vs 28 300 (30%) |
| Lattice delta noise (b/N)(2ξ − 1)/(2sS); gamma noise = −Γ; N-independent; averaging does not help | 8 | slope 0.998 ± 0.001, intercept 4e−5 ± 5e−6; gamma error = −Γ to 2·10⁻³ relative for N = 250, 1000, 4000, and bumped gamma < 1e−6 for N = 1000…1040 and AverageNN1; both only for ξ ∈ (0.05, 0.95), away from the wrap-around kink of B₂ |
| Noise bound min(\|b\|/(8Nh) + h²\|Γ′\|/6, \|b\|/(2NsS)) | 8 | worst delta error over N = 1000…1040 under the bound for h = 10⁻³ … 10 (`figures/05-lattice-noise.png`) |
| Tree/grid gamma at a tiny step is 0 | 8 | \|gamma\| < 10⁻⁶ for tree and grid |
| Analytic vs bumped table | 9 | bs 10⁻⁷/10⁻⁵, mc 4 sd over 40 seeds, tree and fd 1%; every table entry equals the printed one to 2·10⁻⁶ |
