# 03. The Cox–Ross–Rubinstein binomial tree: convergence, oscillation, smoothing, American exercise

This note derives the CRR tree from moment matching, proves that its price converges to Black–Scholes,
explains the characteristic odd/even oscillation of the error (it is the position of the strike between
final nodes), shows what averaging N and N+1 and Richardson extrapolation do and do not remove, and
derives the American recursion, the cases where early exercise has no value, and the exercise boundary.
Conventions (r, q, σ, T, theta as ∂V/∂t per year) are those of [note 01](01-black-scholes.md); the
closed form the tree is compared with is derived there. Each claim is checked numerically in
[notebook 03](../../notebooks/03-binomial.ipynb) (map in the last section). The code is
`cpp/src/binomial.cpp`, exposed as `optlib.binomial_price`, `optlib.exercise_boundary`,
`optlib.TreeConfig` and `optlib.TreeSmoothing` (values `None_`, `AverageNN1`, `Richardson`;
`None` is a Python keyword).

Notation: N steps, Δt = T/N, μ = r − q, s = σ√Δt.

## 1. Parameters by moment matching

Over one step the stock is multiplied by u (up) or d (down), with risk-neutral probability p of up.
The exact lognormal step R = S_{t+Δt}/S_t has

  𝔼R = e^{μΔt},   Var R = e^{2μΔt}(e^{σ²Δt} − 1).

Three unknowns (u, d, p) and two moment conditions; CRR close the system with the **recombination
condition** ud = 1, so that an up move followed by a down move returns to the starting price and the
tree has N + 1 nodes at step N rather than 2^N. Put u = e^{s}, d = e^{−s}.

* **Mean (exact).** p u + (1−p) d = e^{μΔt} gives p = (e^{μΔt} − d)/(u − d). Then 1 − p = (u − e^{μΔt})/(u − d).
* **Variance (to O(Δt²)).** With m = e^{μΔt}, Var R_tree = (u−d)² p(1−p) = (m − d)(u − m) = (u + d)m − 1 − m².
  Since u + d = 2 cosh s = 2 + σ²Δt + O(Δt²) and m = 1 + μΔt + O(Δt²), this equals σ²Δt + O(Δt²), as does the
  lognormal variance. The *relative* variance error is therefore O(Δt) per step (for σ = 0.2, μ = 0.03 it is
  −0.069 Δt).
* **Expansion of p.** Using e^{μΔt} − d = μΔt + s − s²/2 + O(Δt^{3/2}) and u − d = 2s + O(Δt^{3/2}),

    p = ½ + ½ (μ/σ − σ/2) √Δt + O(Δt^{3/2}),   so   2p − 1 = (μ/σ − σ/2)√Δt + o(√Δt).

* **Admissible range.** p ∈ (0, 1) ⇔ d < e^{μΔt} < u ⇔ |μ|Δt < s ⇔ |μ|√Δt < σ ⇔ **N > T μ²/σ²**. Outside this range
  the "probability" is negative or exceeds 1 and the tree has arbitrage; `binomial_price` throws
  `std::invalid_argument` (a `ValueError` in Python) with a message containing "probability". Example: σ = 0.05, r = 0.30, q = 0, T = 1
  needs N > 36.

## 2. Convergence to Black–Scholes

**The tree is an expectation over a binomial.** Backward induction V_{i,j} = e^{−rΔt}(p V_{i+1,j+1} + (1−p) V_{i+1,j}),
applied N times from the payoff, gives by induction

  V_N = e^{−rT} Σ_{j=0}^{N} C(N,j) p^j (1−p)^{N−j} g( S e^{s(2j−N)} ),

i.e. V_N = e^{−rT} 𝔼[g(S_N)] with ln(S_N/S) = s(2B − N), B ~ Binomial(N, p). A sum of N independent
±s steps with mean (2p−1)s each.

**Moments of the log-price (exact).**

  mean = N s (2p − 1),   variance = 4 s² N p(1−p) = σ²T (1 − (2p−1)²).

By the expansion of 2p − 1, N s (2p−1) = (σT/√Δt)(2p−1) → (μ − σ²/2) T and the variance → σ²T, the mean and variance of
ln(S_T/S) under the risk-neutral measure (note 01, section 2). Both errors are O(1/N): the variance error
is −σ²T² (μ/σ − σ/2)² / N to leading order (since (2p−1)² ≈ (μ/σ − σ/2)² T/N).

**Central limit theorem.** The summands s(2b_k − 1) (b_k Bernoulli) are bounded by s → 0, so Lindeberg's condition holds trivially for the
triangular array, and ln(S_N/S) converges in law to N((μ − σ²/2)T, σ²T). The payoffs have linear growth and
sup_N 𝔼[S_N²] < ∞ (𝔼S_N² = S² (p u² + (1−p)d²)^N, and the one-step second moment
p u² + (1−p)d² = (u+d)m − 1 equals e^{(2μ+σ²)Δt}(1 + O(Δt²)), so the N-th power stays bounded), so the family g(S_N) is uniformly integrable and 𝔼g(S_N) → 𝔼g(S_T). Hence **V_N → V_BS**.

**Two different rates.** The distribution function of a lattice variable jumps; the Kolmogorov distance
to the normal limit is not better than half the largest jump, which is 1/√(2πN):

  sup_x |P(ln S_N ≤ x) − Φ(·)| ≈ 1/√(2πN).

The *price* converges faster, as O(1/N), because the payoff is Lipschitz and an expectation integrates the distribution
error against a payoff whose only roughness is the kink (section 3). The O(1/N) rate and its structure are the subject of
sections 3 to 5.

## 3. The odd/even oscillation: where the strike sits between nodes

The terminal nodes are S e^{s(2j−N)}, spaced 2s apart in ln S. The strike corresponds to the fractional index

  j_c = ½ ( N + ln(K/S)/s ),   s = σ√(T/N).

Let j* = ⌈j_c⌉ be the first node index at or above the strike and

  **ξ_N = j* − j_c ∈ [0, 1)**,

the distance from the strike up to the next node as a fraction of the node spacing. Take a call, V_N = e^{−rT} Σ_j f_j g_j with
f_j the binomial probabilities. Near the kink g_j = K e^{2s(j−j_c)} − K ≈ 2sK (j − j_c) for j ≥ j*, and 0 below (the smooth
curvature corrections contribute only non-oscillating terms of order 1/N). Compare the sum with the
integral of the same piecewise-linear function F(y) = f(y)(y − j_c)⁺ of the continuous index y, where f is the smooth
density interpolating the probabilities. By the Euler–Maclaurin formula, starting the sum at j* = j_c + ξ,

  Σ_{j ≥ j*} F(j) = ∫_{j*}^∞ F + F(j*)/2 − F′(j*)/12 + …,

with F(j*) = f ξ and F′(j*) ≈ f, while ∫_{j_c}^{j*} F = f ξ²/2. Therefore

  Σ_j F(j) − ∫ F = f ( ξ/2 − 1/12 − ξ²/2 ) = −(f/2) B₂(ξ),   B₂(x) = x² − x + 1/6,

the second Bernoulli polynomial. The payoff slope per index is 2sK, and f at the strike index is the density of a
Binomial(N, p), standard deviation ≈ √N/2, evaluated at the standardized strike −d₂ (the strike has risk-neutral exceedance probability N(d₂)):
f ≈ 2φ(d₂)/√N. Multiplying out (s f = 2σ√T φ(d₂)/N):

  **N (V_N − V_BS) = a + b B₂(ξ_N) + o(1),   b = −2 e^{−rT} K σ√T φ(d₂),**

where φ is the standard normal density and d₂ as in note 01. The coefficient a is a smooth (non-oscillating) constant that this note does not derive; it is
fitted in the notebook. Facts that follow:

* The error is **O(1/N)** with an oscillating factor B₂(ξ_N), which takes values in [−1/12, 1/6] and averages to 0 over
  ξ ∈ [0, 1). The raw error is therefore bounded by (|b|/6 + |a|)/N. For the 110-strike call of the notebook
  b = −15.2 and a = 0.35; over N = 2000…2199 the largest raw error is 1.0·10⁻³, inside the bound |b|/(6N) ≈ 1.3·10⁻³ (a offsets part of
  the negative excursion at ξ = 0).
* ξ_{N+1} − ξ_N ≈ ½ − ln(K/S)/(4σ√(TN)) (mod 1) (j_c rises by ½ + ln(K/S)/(4σ√(TN)) per added step, and ξ = ⌈j_c⌉ − j_c): consecutive N put the strike alternately near a node and between nodes, the "odd/even"
  sawtooth. At the money, ln(K/S) = 0, j_c = N/2 and ξ_N = 0 for even N and ½ for odd N exactly.
* A put differs from a call by C − P = S e^{−qT} − K e^{−rT}, which the tree satisfies exactly (it is an exactly
  martingale pricing model), so the call and put errors are identical.

## 4. Averaging N and N+1

Because ξ_{N+1} ≈ ξ_N + ½ (mod 1), averaging V_N and V_{N+1} averages B₂(ξ) with B₂(ξ + ½). The duplication identity

  B₂(x) + B₂(x + ½) = ½ B₂(2x)

gives ½(B₂(ξ) + B₂(ξ+½)) = ¼ B₂(2ξ). The spread (max − min) of B₂ is 1/6 − (−1/12) = 1/4; that of B₂(2x)/4 is 1/16. **Averaging
reduces the oscillation amplitude by a factor 4** (the notebook measures 3.9, within 0.1). At the money ξ alternates between 0 and ½ and
the averaged oscillation is the *constant* ½(B₂(0) + B₂(½)) = 1/24: it disappears entirely
and only the smooth term remains, N(A_N − V) = a + b/24 (rms error 4.8·10⁻⁵ against a raw 1.9·10⁻³ over N = 1000…1039 in the notebook).
The smooth part a/N is untouched. `TreeSmoothing.AverageNN1` returns ½(V_N + V_{N+1}) for the price and for each Greek.

## 5. Richardson extrapolation

If N(V_N − V) = a + b B₂(ξ_N), then 2 V_{2N} − V_N has error

  2(a + b B₂(ξ_{2N}))/(2N) − (a + b B₂(ξ_N))/N = b (B₂(ξ_{2N}) − B₂(ξ_N))/N.

The smooth term a cancels, but the oscillation does not: ξ_{2N} and ξ_N are unrelated positions, so the extrapolated error is of the
size of the raw error, and often larger (rms 1.3·10⁻³ against 1.2·10⁻³ for the raw tree over N = 1000…1039, K = 110). **Plain Richardson on
the raw tree does not help.** Applied to the averaged values A_N = ½(V_N + V_{N+1}) it is different: with Ā_N the averaged B₂,

  2 A_{2N} − A_N has error b (Ā_{2N} − Ā_N)/N,

so after averaging has damped the oscillation, Richardson removes the remaining smooth term. `TreeSmoothing.Richardson` is this
combination 2 A_{2N} − A_N (four trees: N, N+1, 2N, 2N+1). At the money Ā is constant, the error is O(N^{−3/2}) or smaller, and the
notebook finds 1.1·10⁻⁶ against 4.8·10⁻⁵ for averaging alone. Away from the money the oscillation b(Ā_{2N} − Ā_N)/N remains and the result is about as
accurate as averaging alone (rms 3.4·10⁻⁴ against 3.8·10⁻⁴ for K = 110). The measured error versus N has slope ≈ −1 for all four variants (−0.99 raw, −1.09 averaged, −1.01 raw Richardson, −1.15 Richardson of averages; all within 0.2 of −1, the smoothed ones slightly steeper because their leading constant is partly cancelled) (the figure `figures/03-convergence.png`).

## 6. Lattice Greeks

With ud = 1 the middle node at step 2 is S itself. Write V_{i,j} for the node values (V_{i,j} includes early exercise in the American case):

  delta = (V_{1,1} − V_{1,0}) / (S u − S d),
  gamma = [ (V_{2,2} − V_{2,1})/(S u² − S) − (V_{2,1} − V_{2,0})/(S − S d²) ] / ( ½ (S u² − S d²) ),
  theta = (V_{2,1} − V_{0,0}) / (2Δt).

Delta is the slope between the two step-1 nodes, gamma is the change of the slopes over the two step-2 intervals divided by
the distance between their midpoints, and theta is the change of value from time 0 to time 2Δt at the same S, per year, which is
∂V/∂t because the tree's own t advances (note 01 convention). Each node value is the value of a shorter tree with the *same* Δt
(e.g. V_{1,1} is the price of an (N−1)-step tree of maturity T − Δt started at S u), so the three formulas can be recomputed from `binomial_price`
calls; the notebook does this to 10⁻¹⁰. **Vega and rho are NaN**: they are derivatives with respect to parameters that
change the tree itself, and are not read off one lattice.

Accuracy at N = 2000 on the 12-case grid: delta 4·10⁻⁵, gamma 1.5·10⁻⁵, theta 3·10⁻³ (largest errors). Theta looks dangerous, since
dividing by 2Δt = O(1/N) could turn the O(1/N) oscillation into O(1). It does not: the (N−2)-step tree over T − 2Δt has the same s,
so its strike index is exactly j_c − 1 and its ξ is the same as that of the N-step tree; the oscillating errors of V_{2,1} and V_{0,0} have
the same ξ and nearly cancel in the difference, leaving an O(1/N) error that still oscillates a little but whose amplitude does not grow.

## 7. American exercise

**Optimal stopping.** The American value is sup_τ 𝔼[e^{−rτ} g(S_τ)] over stopping times. In the tree, which is a finite probability space, dynamic
programming gives it exactly:

  V_{i,j} = max( g(S_{i,j}),  e^{−rΔt}( p V_{i+1,j+1} + (1−p) V_{i+1,j} ) ),

(value is the larger of exercising now and continuing), and the optimal rule is to exercise at the first node where the
first term wins. Immediate consequences: **American ≥ European** (the max only adds value) and American ≥ intrinsic.

**When early exercise is worthless.** In the tree, 𝔼[S_{i+1}] = e^{μΔt} S_i exactly (the mean-matching condition).

* *Call with q = 0 (and r ≥ 0).* Suppose V_{i+1} ≥ g_{i+1}. By Jensen with the convex payoff, the continuation value is
  at least e^{−rΔt}(e^{rΔt}S − K)⁺ = (S − K e^{−rΔt})⁺ ≥ (S − K)⁺, so exercise never strictly wins; by induction from expiry the American and European
  trees agree to rounding.
* *Put with r = 0 (and q ≥ 0).* The continuation value is at least (K − 𝔼S_{i+1})⁺ = (K − S e^{−qΔt})⁺ ≥ (K − S)⁺. Same conclusion.
* The converse cases have a premium: a call with q > 0 (the holder forgoes dividends) and a put with r > 0 (the holder forgoes interest on
  K). For a put with q = 0 the premium is 0 at r = 0 and increases with r (notebook: from 0 at r = 0 to 3.0 at r = 10% for K = 110, T = 1, σ = 0.2).

**Exercise boundary.** For a put the exercise region at time t is {S ≤ S*(t)}; S*(t) increases with t and approaches K as t → T
(for r ≥ q): the nearer the expiry, the less time value there is to sacrifice. For a call with q > 0 the region is {S ≥ S*(t)} with
S*(t) decreasing in t, above K. `exercise_boundary` returns (t, S*) pairs: at each time step the highest (put) or lowest (call) node where intrinsic value exceeds
the continuation value by more than rounding noise. Two lattice effects: the boundary is a *staircase* (it is a node price, so it moves in jumps of
about 2sS), and because nodes at consecutive steps interleave (offset by half a spacing in ln S), the raw nodal boundary zigzags by one node.
The function removes that artifact by taking the running maximum (put) or minimum (call) in t, which enforces the monotonicity
the continuous boundary has. The notebook checks that the returned curve is exactly this envelope of an independent computation and that
it differs from the raw nodal boundary by at most one node spacing. Times at which no node is exercised are omitted (so the result is empty when
early exercise has no value, e.g. a call with q = 0). `exercise_boundary` throws for a European option.

## Verified in notebook 03

[`notebooks/03-binomial.ipynb`](../../notebooks/03-binomial.ipynb) checks, with executed output:

| Claim | Section | Check in notebook |
|---|---|---|
| Mean matched exactly, ud = 1, variance error O(Δt) | 1 | mean identity to 1e−15; relative variance error / Δt settles at −0.0692 |
| 2p − 1 expansion | 1 | error / √Δt converges |
| p ∈ (0,1) iff N > Tμ²/σ² | 1 | ValueError with "probability" for N ≤ 35, finite price for N ≥ 37 (σ = 0.05, r = 0.3) |
| Exact mean and variance of ln S_N; O(1/N) errors | 2 | against `scipy.stats.binom` moments to 1e−10; scaled errors settle; variance constant −σ²T²(μ/σ−σ/2)² (checked at T = 2) |
| Kolmogorov distance ≈ 1/√(2πN) | 2 | √N · distance → 0.399 |
| Tree equals independent NumPy implementation; exact put-call parity | 2 | 12-case grid, European and American, 1e−10 |
| N(V_N − V) = a + b B₂(ξ_N), with the stated b | 3 | least-squares fit over 120 values of N, b within 1% of the formula, residual 2% of b |
| ATM ξ_N ∈ {0, ½}; call error = put error | 3 | exact check over N = 50…119; 1e−10 |
| Duplication identity; averaging cuts the spread by 4 | 4 | identity to 1e−14; spreads 1/4 → 1/16; measured ratio 3.9 |
| ATM averaged oscillation vanishes | 4 | spread of N·error: 3.79 raw, 0.006 averaged |
| Raw Richardson error b(B₂(ξ_{2N}) − B₂(ξ_N))/N, not smaller than raw | 5 | law matches the measured error to 1–2%; rms ≥ 0.9 × raw |
| Averaged Richardson error b(Ā_{2N} − Ā_N)/N; ATM gain | 5 | law matches; ATM rms < 0.1 × averaging; off-ATM within 0.4–1.1 × |
| Error vs N: slope ≈ −1 for all variants (within 0.2; raw and raw Richardson within 0.1) | 5 | N = 10 … 4900, sup error over 24 consecutive N, fitted slopes (`figures/03-convergence.png`, `figures/03-oscillation.png`) |
| Greeks equal finite differences of shorter trees | 6 | 1e−10, European and American; vega, rho NaN |
| Delta, gamma, theta accuracy; theta ξ cancellation | 6 | N = 2000 grid errors; identical ξ for N and N−2; theta error decays with N |
| American ≥ European ≥ …, call q = 0 and put r = 0 equal European | 7 | 1e−12 over a parameter grid; premiums positive for the converse cases |
| Premium zero at r = 0 and increasing in r | 7 | r = 0…10% (`figures/03-early-exercise-premium.png`) |
| Boundary monotone, below (above) K, approaches K; envelope of the raw nodal boundary | 7 | against an independent NumPy boundary; ≤ one node spacing (`figures/03-exercise-boundary.png`) |
| Deep ITM start exercises at once | 7 | S₀ = 70 gives K − S₀ and the boundary starts at t = 0 |
| Invalid inputs raise | 1, 7 | n_steps = 0, T = 0, p ∉ (0,1) incl. smoothing, European `exercise_boundary` |
