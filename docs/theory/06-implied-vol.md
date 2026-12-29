# 06. Implied volatility: existence, Newton's method, safeguarding, and the wings

The Black–Scholes price is a function of σ that the market does not quote; the market quotes prices. *Implied volatility* is the
inverse: given a price c, find σ with C(σ) = c. This note shows that the inverse exists and is unique exactly inside the
no-arbitrage bounds, derives how fast and when Newton's method converges, shows how it fails and how a bracket repairs the failure,
and says where in the wings the problem stops being solvable in floating point. Conventions (r, q continuous, T in years, vega per unit)
are those of [note 01](01-black-scholes.md); American options use the lattice of [note 03](03-binomial.md). Every claim is checked in
[notebook 06](../../notebooks/06-implied-vol.ipynb) (map in the last section). The code is `cpp/src/implied_vol.cpp`, exposed as
`optlib.implied_vol` and `optlib.IVStatus`.

Notation. S, K, T, r, q, σ as in note 01 and w = σ√T. Discounted spot and strike: A = S e^{−qT}, B = K e^{−rT}. Forward
F = S e^{(r−q)T}, so A/B = F/K, and m = ln(F/K) = ln(A/B). Then

  d₁ = m/w + w/2,   d₂ = d₁ − w = m/w − w/2,   C = A N(d₁) − B N(d₂),   P = C − A + B (parity),

and vega V = ∂C/∂σ = A φ(d₁)√T > 0 (note 01, section 4). The put has the same vega and the same implied volatility as the call of the same
strike (parity contains no σ), so everything below is stated for the call.

## 1. The solver and its contract

`implied_vol(price, spec, S, r, q, tol = 1e-10, max_iter = 100, tree_steps = 500)` returns `IVResult{sigma, status, iterations}` and throws
`std::invalid_argument` (a `ValueError` in Python) for S, K, T ≤ 0, a non-finite price, tol ≤ 0, max_iter ≤ 0 or tree_steps = 0. Otherwise:

| status | meaning | sigma |
|---|---|---|
| `Ok` | root found, reproduces the price, and the price determines σ to about 10⁻⁸ (section 5) | the root, finite, in [10⁻⁴, 5] |
| `BelowIntrinsic` | price ≤ lower bound (section 2) | NaN |
| `AboveUpperBound` | price ≥ upper bound | NaN |
| `NoConvergence` | price inside the bounds but σ is outside [10⁻⁴, 5], or the price is too insensitive to σ, or the iteration budget ran out | NaN |

The solver never returns ∞, a negative σ, or an `Ok` whose σ fails the round trip. European options use a safeguarded Newton iteration
(sections 3–6), American options use Brent's method on the tree price (section 8).

## 2. Existence and uniqueness

**Theorem.** For fixed S, K, T, r, q the map σ ↦ C(σ) is a strictly increasing continuous bijection from (0, ∞) onto
(max(A − B, 0), A). For the put the range is (max(B − A, 0), B).

*Proof.* C is continuous, and C′(σ) = V > 0, so it is strictly increasing. It remains to compute the limits.

* σ → 0⁺ (w → 0). If m > 0 then d₁ = m/w + w/2 → +∞ and d₂ = m/w − w/2 → +∞, so N(d₁), N(d₂) → 1 and C → A − B > 0 (m > 0 means A > B).
  If m < 0 both d's → −∞ and C → 0, and A − B < 0. If m = 0 then d₁ = w/2 and d₂ = −w/2 both tend to 0 and C = A(N(w/2) − N(−w/2)) → 0 = A − B. In
  every case C → max(A − B, 0).
* σ → ∞ (w → ∞). d₁ = m/w + w/2 → +∞ and d₂ = m/w − w/2 → −∞, so C → A·1 − B·0 = A.

A continuous strictly increasing function maps (0, ∞) onto the open interval between its limits. ∎

For the put, P = C − A + B gives the range (max(A − B, 0) − A + B, A − A + B) = (max(B − A, 0), B). These are exactly the no-arbitrage
bounds: a call is worth at least its discounted intrinsic value max(A − B, 0) and at most A (the discounted stock), a put at least
max(B − A, 0) and at most B. So a price strictly inside the bounds has exactly one implied volatility, and a price on or outside them has none.
That is the origin of `BelowIntrinsic` (price ≤ lower, including equality, where σ would be 0) and `AboveUpperBound`. Note that the *discounted*
intrinsic value is the bound: at S = 100, K = 80, T = 1, r = 5%, q = 2% it is A − B = 21.92, above the undiscounted S − K = 20.

One consequence is used below: a bracket [σ_lo, σ_hi] contains the root exactly when C(σ_lo) < c < C(σ_hi), so a bracket can be validated with two price evaluations.

## 3. Newton's method: rate, inflection point, monotone convergence

Let f(σ) = C(σ) − c. Newton's iteration is σ_{n+1} = σ_n − f(σ_n)/V(σ_n).

**Quadratic convergence.** Let σ̂ be the root and e_n = σ_n − σ̂. Taylor expansion about σ̂ gives f(σ_n) = f′ e_n + (f″/2) e_n² + O(e_n³) and
f′(σ_n) = f′ + f″ e_n + O(e_n²), with f′ = V and f″ = ∂V/∂σ at σ̂. Then

  e_{n+1} = e_n − f(σ_n)/f′(σ_n) = [f′e_n + f″e_n² − f′e_n − (f″/2)e_n²] / (f′ + f″e_n) + O(e_n³) = (f″/2) e_n² / (f′ + f″e_n) + O(e_n³),

so e_{n+1}/e_n² → f″/(2f′): the number of correct digits doubles each step.

**The second derivative (vomma).** ∂d₁/∂σ = −m/(σ²√T) + √T/2 = (σ√T − d₁)/σ = −d₂/σ, using m/(σ√T) = d₁ − w/2. With φ′(x) = −xφ(x),

  ∂V/∂σ = A√T φ′(d₁) ∂d₁/∂σ = A√T φ(d₁) · d₁ d₂/σ = V d₁d₂/σ,

hence f″/(2f′) = d₁d₂/(2σ). Multiplying out d₁d₂ = (m/w)² − (w/2)²:

  d₁d₂ = (m² − σ⁴T²/4)/(σ²T).   (1)

**The inflection point.** By (1), d₁d₂ = 0 exactly at σ*² = 2|m|/T:

  σ* = √(2|m|/T);   price convex in σ on (0, σ*), concave on (σ*, ∞)   (m ≠ 0).

(d₁d₂ > 0 for σ < σ* and < 0 for σ > σ*.) At the forward, m = 0 and d₁d₂ = −w²/4 < 0 for every σ: the price is concave on all of (0, ∞).
Example: S = 100, K = 115, T = 0.7, r = 5%, q = 2% (so m = −0.1188) has σ* = 0.5825. Take the root σ̂ = 0.30 and start at σ₀ = 0.33. The errors are
e₀ = 0.03, e₁ = 2.509·10⁻⁴, e₂ = 2.179·10⁻⁸, and the ratios e₁/e₀² = 0.2788, e₂/e₁² = 0.3462 approach the predicted limit
d₁d₂/(2σ̂) = 0.3469 (already within 0.2% at e₁ = 2.5·10⁻⁴). The next error is predicted to be 0.347·e₂² = 1.65·10⁻¹⁶, which is below double-precision
rounding of σ, and the measured e₃ is rounding noise.

**Monotone convergence from σ\*.** *Lemma.* Let f be increasing with f″ of one sign on an interval containing σ₀ and the root, and f(σ₀)f″(σ₀) ≥ 0. Then
the Newton iterates converge monotonically to the root. *Proof (f″ > 0, f(σ₀) ≥ 0; the other case is the mirror image).* A convex function lies above its tangent, so the tangent
at x, T(y) = f(x) + f′(x)(y − x), satisfies T ≤ f. Its zero x⁺ then has f(x⁺) ≥ T(x⁺) = 0, so x⁺ ≥ σ̂. For any x ≥ σ̂ we have f(x) ≥ 0 and so x⁺ = x − f/f′ ≤ x.
The iterates decrease and stay ≥ σ̂, hence converge to a fixed point of the iteration, which is a zero of f. ∎ (For concave f the tangent lies above f, the zero is ≤ σ̂, and the iterates increase from the left.)

Starting at σ₀ = σ*: if σ̂ > σ*, the interval [σ*, σ̂] is in the concave region and f(σ*) < 0; if σ̂ < σ*, the interval [σ̂, σ*] is in the convex region and f(σ*) > 0. Either way
f f″ > 0 at the start, so Newton from σ* converges monotonically and never leaves (0, ∞) (this start is due to Manaster and Koehler). The notebook checks 40 cases (calls and puts, four
strike/maturity pairs with T ≠ 1, q ≠ 0, five roots σ̂ each, lying on both sides of σ*). The guarantee is about the direction, not the speed; see the "slow" counts in section 9.

## 4. Failure modes of plain Newton, and the safeguard

Started on the wrong side of the root, relative to the curvature, a step overshoots (it is the tangent that overshoots):

* *Convex side, σ₀ < σ̂.* The tangent lies below f, so x⁺ ≥ σ̂, and the step is f/V with V tiny when σ₀ is small and the strike is away from the forward. Example: call
  K = 160, T = 0.5, σ̂ = 0.3 (price 0.1499, V(σ̂) = 3.495). From σ₀ = 0.05 the vega is 3.8·10⁻³⁵, so σ₁ = 3.94·10³³; the vega there underflows to 0 and σ₂ is infinite.
* *Concave side, σ₀ > σ̂.* The tangent lies above f, so x⁺ ≤ σ̂, and the step can cross zero. Example: call K = 100, T = 0.5, σ̂ = 0.3 from σ₀ = 3 gives σ₁ = −0.898, where the price is not defined (`bs_price` rejects σ ≤ 0).

**The safeguard.** The solver keeps a bracket [lo, hi] = [10⁻⁴, 5] with f(lo) < 0 < f(hi) (checked with two evaluations, section 2) and updates it with the sign of f at every iterate. A Newton step is
taken only if (i) vega ≥ 10⁻⁸, (ii) the new point lies strictly inside (lo, hi), and (iii) its length is at most half the previous step. Otherwise the step is a bisection of the bracket. The consequences:

* The iterate is always inside a bracket that contains the root, so the iteration cannot produce ∞, NaN or σ ≤ 0 (these were the plain-Newton failures above).
* Every bisection halves the bracket. Pure bisection from [10⁻⁴, 5] to width 10⁻¹⁰ needs ⌈log₂(4.9999·10¹⁰)⌉ = 36 halvings, so the cost of the worst case is bounded by 36 bracket halvings plus any accepted Newton steps.
* Accepted Newton steps halve in length, so a run of them has length at most about log₂(5/10⁻¹⁰); in the quadratic regime they shrink much faster and the rule is never active.
* Termination is declared when a Newton step is shorter than `tol` or the bracket is narrower than `tol`.

With the Corrado–Miller start of section 6 the solver converges in about 6 iterations (measured 6, asserted within ±1) on the K = 160 example and about 3 on the K = 100 example above. This is a statement about the code's behaviour; the guaranteed
properties are the first two bullets.

## 5. Conditioning and the wings

An error δ in the price moves the root by δ/V to first order: f(σ̂ + Δσ) = V Δσ + O(Δσ²) = δ. In the example above (V = 3.495) a price error of 10⁻⁹ moves σ by 2.86·10⁻¹⁰, equal to δ/V.
The computed price has an error of a few units in the last place of the larger of the two terms A N(·) and B N(·), say 4εt with t the sum of the two terms and ε = 2.22·10⁻¹⁶. (The solver uses t rather than the target price because rounding acts on the terms being subtracted; for an out-of-the-money option the price is far smaller than t, so the price would understate the error, and t ≥ price always.) The resulting uncertainty in
σ is 4εt/V. This is small where V is not: if V > 10⁻⁶S then t ≈ S gives 4ε S/(10⁻⁶ S) = 8.9·10⁻¹⁰, below the 10⁻⁸ accuracy target. It is large for options deep in the money, where V → 0 but t ≈ S.
Example: call K = 50, T = 0.13, σ = 0.25, S = 100 has price 50.0643 and V = 1.05·10⁻¹²: 4εt/V ≈ 0.13, so the price does not determine σ at all. The solver evaluates 4εt/V at its candidate root and returns `NoConvergence`
(NaN) unless that is at most 10⁻⁸. A candidate that reproduces the price but fails this test is *not* returned as `Ok`: the price round trip cannot catch the problem, because σ̂ and σ price identically to rounding. At T = 0.1 the price equals the discounted intrinsic value in double precision, and the status is `BelowIntrinsic`. At T = 0.13 the price is within a bit or two of that value, so which of the two refusals comes back depends on the platform's `exp` and `erfc`: `NoConvergence` with MSVC, `BelowIntrinsic` with GCC on Linux. Either way no σ is returned.

For out-of-the-money options the price and the terms A N(·), B N(·) are tiny together, so 4εt/V stays small and σ is still resolved (the sweep below confirms it). Targets below the smallest
normal double (subnormals have fewer than 53 significant bits) are refused (`NoConvergence`). The wing sweep of 200 000 random draws (call or put, K/S ∈ [0.2, 5], T ∈ [0.005, 5], σ ∈ [0.02, 3], log-uniform) gave `Ok` in about 126 000 (126 470 measured, asserted within 1%), every `Ok` finite, positive and within 1.0·10⁻⁸ of the
generating σ (worst about 2.4·10⁻⁹, asserted between 10⁻⁹ and 5·10⁻⁹), and NaN with a non-Ok status in all other draws. The wing K/S = 3, T = 0.02, σ = 0.2 has d₂ ≈ −38.8 and a price that underflows to 0 in double precision: status `BelowIntrinsic`.

## 6. Initial guesses

Newton needs a start inside the basin where the bracket is not doing the work. Two closed-form guesses come from approximating C by its value near the forward.

**Brenner–Subrahmanyam (K = F).** Then m = 0, d₁ = w/2, d₂ = −w/2 and C = A(2N(w/2) − 1) = A erf(w/(2√2)). With z = w/(2√2),
erf(z) = (2/√π)(z − z³/3 + z⁵/10 − z⁷/42 + z⁹/216 − …), so

  σ_BS = √(2π/T) C/A has σ_BS/σ = 1 − w²/24 + w⁴/640 − w⁶/21504 + w⁸/884736 − …

and to leading order σ_BS = σ(1 − w²/24). For σ = 0.4, T = 2 (w = 0.566) the error is 1.32% (the leading term gives 1.33%). Away from the forward it is poor: at σ = 0.25, T = 0.5 the relative errors for K/S = 0.8, 0.9, 1.1, 1.25 are
+209.6%, +95.6%, −44.7%, −83.7%.

**Corrado–Miller.** With x = A − B and a = C − x/2,

  σ√T = √(2π)/(A + B) · [a + √(a² − x²/π)],

(a negative radicand is clamped to 0; for a put C = P + A − B). At K = F we have x = 0 and a = C, so it reduces to √(2π) 2C/(A + B) = σ_BS, the formula above. Off the forward it reduces the errors above to
−10.9%, −1.4%, −0.4%, −19.2%, an improvement in every one of the 8 call and put cases checked. The formula is used as given by its authors; what the solver relies on is only that it is a good start, because the bracket guarantees correctness whatever the start. The notebook
measures how often plain Newton from three different starts survives, over the grid of section 9.

## 7. Bounds and the discounted intrinsic value

All status codes in section 1 follow from section 2: lower = max(A − B, 0) (call) or max(B − A, 0) (put), upper = A (call) or B (put). A price in (lower, upper) but outside [C(10⁻⁴), C(5)] has its implied volatility outside the search bracket
and gets `NoConvergence` (σ = 6 at K = 100 and σ = 5·10⁻⁵ at the forward are checked). The equality cases price = lower and price = upper give `BelowIntrinsic` and `AboveUpperBound` because the range of C is open.

## 8. American options: Brent on the tree

There is no closed-form vega for the lattice price (`binomial_price` leaves vega NaN), so the American solver uses Brent's method: it keeps a sign-changing bracket and tries an inverse-quadratic-interpolation or secant step, falling back to bisection whenever the step is not
safely inside the bracket, so it converges whenever the function is continuous with a sign change, and faster than bisection where it is smooth. The function is g(σ) = V_tree(σ) − c with the `AverageNN1` tree of note 03, section 4, and `tree_steps` steps (default 500).

**The tree must be asked for a valid σ.** In the CRR tree u = e^{σ√Δt}, d = 1/u and p = (e^{(r−q)Δt} − d)/(u − d). Then p < 1 ⇔ e^{(r−q)Δt} < u ⇔ (r−q)Δt < σ√Δt, and p > 0 ⇔ d < e^{(r−q)Δt} ⇔ −σ√Δt < (r−q)Δt, so

  p ∈ (0, 1) ⇔ σ > |r − q|√Δt,   Δt = T/N.

`binomial_price` throws `std::invalid_argument` outside this range. The solver does not catch the exception as its mechanism: it *brackets* σ instead, with the lower end max(10⁻⁴, 1.01 |r − q|√(T/N)). The N-step tree has the larger Δt of the two trees averaged by `AverageNN1` (N and N+1 steps), so the
floor keeps both valid and the search never evaluates an invalid tree. (A `catch` remains as a last resort and maps to `NoConvergence`.) For r − q = 0.03, T = 1, N = 500 the floor is 1.342·10⁻³, and a tree at 0.99 times it throws while one at 1.01 times it does not. If the target lies below the tree price at the floor
(for example r = 0, q = 0.1, S = K = 100, T = 1, where even at the floor σ the put is worth 9.516 and the target 5 cannot be reached) the status is `NoConvergence`.

**Uniqueness is only partial.** The American price is non-decreasing in σ (the value function is convex in S and a larger σ is a mean-preserving spread; this is a standard comparison result, which the notebook checks on the tree instead of proving it here). It is *flat* at the intrinsic value while
immediate exercise is optimal everywhere: for the put K = 110, T = 1 the tree price is exactly 10.0000 = K − S at σ = 0.02, 0.05, 0.08, 0.1, and strictly increasing from σ = 0.15 (10.9778) on. So a target equal to the intrinsic value does not identify σ, and the solver reports `BelowIntrinsic` for any target ≤ max(K − S, 0)
(put) or max(S − K, 0) (call), and `AboveUpperBound` for target ≥ K (put) or S (call).

**Results.** Put round trips (K = 90, 100, 110; σ = 0.15, 0.3, 0.5; T = 1; n = 500) recover σ to better than 10⁻¹⁰ with about 7 to 14 Brent iterations (measured; asserted between 5 and 16 with median at most 8; K = 110, σ = 0.3: price 16.3204, 7 ± 1 iterations). The inversion is of the *tree's* price, so its error
is the lattice error of note 03 (O(1/N)) in the price, not an additional solver error. Because the American price is at least the European price at the same σ and both increase with σ, reproducing the same price needs a *larger* σ in the European model: the European implied vol of the
American price 16.3204 is 0.3166 against 0.3000.

## 9. Round-trip accuracy over (moneyness, T)

775 cells: K/S at 31 log-spaced values in [0.5, 2], T at 25 log-spaced values in [0.02, 3], calls with σ = 0.25. The solver returns `Ok` in about 677, `BelowIntrinsic` in about 56 and `NoConvergence` in about 42 (measured; the counts are asserted within bands of ±15, ±10, ±10, because borderline cells can move with the platform's libm). All 98 are in-the-money, short-dated calls (K/S < 0.84; the `BelowIntrinsic` ones have K/S < 0.76): the price equals the
discounted intrinsic value in double precision, or the fringe where 4εt/V exceeds 10⁻⁸ (section 5). On the 677 `Ok` cells the largest error is below 10⁻⁹ (3.04·10⁻¹⁰ with MSVC, 5.15·10⁻¹⁰ and 5.79·10⁻¹⁰ with two GCC builds on Linux: the worst cell depends on rounding), the mean iteration count is about 9.6 (9.557 with MSVC, 9.73 on GitHub's Ubuntu runner; asserted ±0.5), about 585 cells need at most 12 iterations (±50) and about 73 need 37 or 38, about the 36 halvings of pure bisection (asserted: 50 to 100 slow cells, median at least 36); the maximum is between 36 and 44 (38 with MSVC and with a local GCC build, 41 on GitHub's Ubuntu runner: the extra Newton steps depend on rounding). At the forward (K = F, 24 cases) the count is 2 to 5 (asserted at most 7).
The 73 slow cells are all far out of the money (K/S ≥ 1.26): the Corrado–Miller start is more than twice the root 0.25, the root lies in the convex region where vega is exponentially small, and Newton from the right
is monotone (section 3) but only linearly convergent, with steps that mostly fail the halving test, so the solver mostly bisects.

![round-trip error and iterations](../../figures/06-roundtrip-heatmap.png)

Plain Newton on the same 677 cells (stop at a step below 10⁻¹⁰, at most 100 iterations; "diverged" means an iterate leaves (0, 1000) or vega underflows to 0):

| start | converged | diverged | slow (> 100 iterations) |
|---|---|---|---|
| fixed σ₀ = 0.2 | 559 | 118 | 0 |
| Corrado–Miller | 660 | 0 | 17 |
| σ* | 659 | 0 | 18 |

(Counts are the measured values; the notebook asserts bands: diverged 118 ± 15, slow ≤ 5 for the fixed start; slow 17 ± 8 and 18 ± 8 for the other two; 0 diverged for σ* is exact by the section 3 lemma; for the Corrado–Miller start, which the lemma does not cover, 0 diverged is measured and asserted ≤ 5.) σ* never leaves the domain (section 3); the Corrado–Miller start did not leave it on this grid either, but both are slow in about 17–18 cells: the convergence is monotone but only linear while V is tiny at the root. The safeguarded solver converges on all 677 with at most about 38 iterations.

## Verified in notebook 06

[`notebooks/06-implied-vol.ipynb`](../../notebooks/06-implied-vol.ipynb) checks, with executed output:

| Claim | Section | Check in notebook |
|---|---|---|
| Limits of C and P as σ → 0 and ∞ (K = 115 and K = 85, T = 0.7) | 2 | prices at σ = 0.01 and 100 equal the bounds to 10⁻¹² and 10⁻¹⁰ |
| Strict monotonicity; vega > 0 | 2 | 400 σ values in [0.15, 3], call and put, two strikes |
| Same σ for call and put; parity | 2 | agree to 10⁻¹⁰; (C − P) = A − B to 10⁻¹² |
| Inverse exists across σ ∈ [0.05, 3] | 2 | 40 values × call/put, error < 10⁻⁸ |
| Vomma V d₁d₂/σ; (1); σ* = 0.5825, m = −0.1188 | 3 | finite differences to 10⁻⁶; identity to 10⁻¹²; σ* to 5·10⁻⁵; d₁d₂ root of brentq to 10⁻¹²; sign flip of the second difference |
| m = 0: d₁d₂ = −w²/4 | 3 | four σ values, 10⁻¹² |
| Quadratic convergence: e₁ = 2.509·10⁻⁴, e₂ = 2.179·10⁻⁸, ratios 0.2788, 0.3462 → 0.3469, predicted e₃ = 1.65·10⁻¹⁶ | 3 | e₁, e₂ to 5·10⁻⁸, 5·10⁻¹²; ratios to 5·10⁻⁵; ratio/limit within 0.5%; e₃ < 10⁻¹⁴ |
| Monotone convergence from σ* | 3 | 40 cases (call/put, four (K, T), five σ̂), direction correct for all, final error < 10⁻⁹ |
| Plain Newton failure: vega(0.05) = 3.8·10⁻³⁵, σ₁ = 3.94·10³³ then ∞; σ₁ = −0.898 and `ValueError` | 4 | log₁₀ vega to 0.005; 3.93·10³³ < σ₁ < 3.95·10³³; σ₁ to 5·10⁻⁴; exception cell raises if none |
| Safeguarded solver: about 6 and 3 iterations; 36 halvings | 4 | ±1 band on each count; ⌈log₂((5 − 10⁻⁴)/10⁻¹⁰)⌉ = 36 |
| Conditioning: Δσ = δ/V (2.86·10⁻¹⁰); 4ε/10⁻⁶ = 8.9·10⁻¹⁰ | 5 | relative 10⁻³ and 5·10⁻¹³; 5·10⁻¹² |
| Deep in-the-money refusal: price 50.0643, V = 1.05·10⁻¹², 4εt/V = 0.127; T = 0.1 gives `BelowIntrinsic` | 5 | statuses (at T = 0.13 either refusal, depending on the platform); price to 5·10⁻⁵, log₁₀ V to 0.005, 4εt/V to 5·10⁻⁴ |
| Wing K/S = 3, T = 0.02, σ = 0.2: d₂ ≈ −38.8, price 0, `BelowIntrinsic`; subnormal target gives `NoConvergence` | 5 (and 7) | d₂ to 0.05; price exactly 0.0; statuses |
| Wing sweep: about 126 470 `Ok` of 200 000, worst error about 2.4·10⁻⁹, never inf/negative, NaN otherwise | 5 | count within 1% (libm-sensitive borderline draws); worst between 10⁻⁹ and 5·10⁻⁹ and < 10⁻⁸ |
| σ_BS/σ = 1 − w²/24 + w⁴/640 − w⁶/21504 + w⁸/884736; 1.32% at w = 0.566 | 6 | three (σ, T) with K = F, to w¹⁰/10⁷; 1.32% to 5·10⁻⁵ |
| Corrado–Miller reduces to σ_BS at K = F; errors of both guesses at K/S = 0.8, 0.9, 1.1, 1.25 | 6 | 10⁻¹²; all eight values to 5·10⁻⁵; CM better in all 8 |
| Bounds A − B = 21.92 (not 20); status codes; σ outside the bracket gives `NoConvergence`; 0 price gives `BelowIntrinsic` | 7 | statuses, NaN iff non-Ok, A − B to 5·10⁻⁵ |
| p ∈ (0,1) ⇔ σ > \|r − q\|√Δt: floor 1.342·10⁻³; throws at 0.99×, not at 1.01× | 8 | 5·10⁻⁷; exception cell raises if none |
| Unreachable target (r = 0, q = 0.1) gives `NoConvergence`; tree price 9.516 at the floor | 8 | status, NaN; 5·10⁻⁴ |
| Tree price flat at 10 for σ ≤ 0.1, strictly increasing from 0.15 (10.9778); target 10 gives `BelowIntrinsic` | 8 | 10⁻¹²; 60-point grid; 5·10⁻⁴ |
| American round trips: worst < 10⁻¹⁰; iterations 7 to 14 (median 7); K = 110 case: price 16.3204, 7 iterations | 8 | nine cases; min ≥ 5, max ≤ 16, median ≤ 8; 7 ± 1; price 5·10⁻⁵ |
| European IV of the American price = 0.3166 > 0.3000 | 8 | 5·10⁻⁵ |
| Heatmap: 775 / 677 / 56 / 42; max error < 10⁻⁹ (3.04·10⁻¹⁰ MSVC, 5.15–5.79·10⁻¹⁰ GCC); mean iterations 9.557 (9.72 on GitHub's runner); max 38 (41 on GitHub's runner); 73 cells at 37–38 (K/S ≥ 1.26, start more than twice the root); 585 at ≤ 12; non-Ok only for K/S < 0.84 (BelowIntrinsic < 0.76); 2–5 iterations at the forward | 9 | 775 exact (construction); others in bands (±25/±15/±15; below 10⁻⁹; 9.6 ± 0.5; 36–44; 50–100 slow cells with median ≥ 36; ±50; ≤ 7) because borderline cells can shift with the libm; every figure is printed before the checks; inequalities as stated (`figures/06-roundtrip-heatmap.png`) |
| Plain Newton from fixed, Corrado–Miller and σ* starts | 9 | bands around 559/118/0, 660/0/17, 659/0/18 (diverged ±15, slow ±8; σ* diverged exactly 0 by the lemma, Corrado–Miller diverged ≤ 5) |
