# 02. Monte Carlo: estimator, variance reduction, and pathwise / likelihood-ratio Greeks

This note derives the Monte Carlo (MC) price estimator for a European option, its error bar, the two
variance-reduction devices implemented in `optlib` (antithetic variates and a control variate), and
the two ways the implementation estimates Greeks: the **pathwise** method (delta, vega) and the
**likelihood-ratio** method (gamma). It explains why pathwise fails for gamma. Conventions (r, q, σ,
T, vega per unit, theta as ∂V/∂t) are those of [note 01](01-black-scholes.md), which also gives the
closed form the MC output is compared with. Each claim is checked numerically in
[notebook 02](../../notebooks/02-monte-carlo.ipynb) (map in the last section). The code is
`cpp/src/monte_carlo.cpp`, exposed as `optlib.mc_price`, `optlib.mc_greeks_se` and `optlib.MCConfig`.

## 1. The estimator and its error bar

By risk-neutral valuation (note 01, section 2) the price of a European payoff g is

  V = e^{−rT} 𝔼[g(S_T)],   S_T = S exp( (r − q − ½σ²) T + σ√T Z ),   Z ~ N(0, 1).

The terminal law is sampled **exactly**: there is no time-stepping, hence no discretization bias.
(The factor (r − q − ½σ²) comes from Itô on ln S; note 01, section 2.) Write X = e^{−rT} g(S_T),
draw n independent copies X₁, …, X_n and set

  V̂ = (1/n) Σ Xᵢ.

* **Unbiased:** 𝔼[V̂] = V.
* **Variance:** Var V̂ = σ_X²/n, with σ_X² = Var X finite because a call payoff grows linearly in
  S_T and S_T has all moments.
* **Central limit theorem:** (V̂ − V)/(σ_X/√n) → N(0, 1) as n → ∞. Replacing σ_X by the sample standard
  deviation s (consistent, Slutsky) gives the **standard error**

  SE = s/√n,   s² = (1/(n−1)) Σ (Xᵢ − V̂)²,

  and V̂ ± 2 SE is an approximate 95.4% confidence interval. This is the `std_error` field.
* **Rate.** SE ∝ n^{−1/2}: quadrupling n halves the error, so a log–log plot of error versus n has
  slope −½, independent of the problem's dimension and smoothness. This is slow, which is why
  variance reduction (reducing σ_X by a constant factor) is worth having.

Estimator quality is judged by the *variance*, so every technique below is analysed through the
variance of the per-sample quantity that is averaged.

## 2. Antithetic variates

Z and −Z have the same law, so S_T(Z) and S_T(−Z) are both valid draws. Let f(Z) = e^{−rT} g(S_T(Z))
and form the **pair average**

  Pᵢ = ½ ( f(Zᵢ) + f(−Zᵢ) ),   V̂_anti = (1/m) Σ Pᵢ with m = n/2 pairs (n paths in total).

The pairs are independent of each other; the two members of a pair are *not*. With σ² = Var f(Z) =
Var f(−Z) and ρ = Corr( f(Z), f(−Z) ),

  Var Pᵢ = ¼ (σ² + σ² + 2ρσ²) = (1 + ρ) σ² / 2,

and therefore, for n = 2m paths,

  **Var V̂_anti = Var P / m = (1 + ρ) σ² / n**,   versus   Var V̂_plain = σ²/n.

The variance is reduced by the factor **(1 + ρ)**, at essentially the same cost (the exponential
and payoff are evaluated 2m = n times either way; only the normal draws are halved).

**Sign of ρ for monotone payoffs.** If f is nondecreasing (a call), then h(z) = f(−z) is
nonincreasing. For a nondecreasing a and a nonincreasing b, Chebyshev's association inequality gives
Cov(a(Z), b(Z)) ≤ 0 (proof: with Z′ an independent copy, (a(Z)−a(Z′))(b(Z)−b(Z′)) ≤ 0 pointwise, so its
expectation 2 Cov(a(Z), b(Z)) is ≤ 0). Hence ρ ≤ 0 and antithetic sampling never increases variance for
a call or a put (the put payoff is nonincreasing, same argument). The reduction is largest when the
payoff is nearly linear in Z (then ρ ≈ −1) and smaller for a payoff with a strong kink such as an
out-of-the-money option, where f(Z) and f(−Z) are mostly one-sided zeros.

**Pitfall that the implementation avoids.** The 2m values f(±Zᵢ) are *not* independent, so the naive
standard error s_f/√n computed as if all n of them were i.i.d. is wrong: with ρ < 0 it is too large
(it estimates σ²/n instead of (1 + ρ)σ²/n), throwing away the gain in the reported error bar. The
correct error bar treats the m **pair averages** as the i.i.d. sample: SE = s_P/√m. `n_paths` therefore means total paths and must be even; the standard error
is computed from the pair averages.

## 3. Control variate

Let Y be a random variable with a **known** mean 𝔼Y that is correlated with X. For any constant β the
quantity

  X(β) = X − β (Y − 𝔼Y)

has the same mean as X, and

  Var X(β) = σ_X² + β² σ_Y² − 2β Cov(X, Y).

This is a parabola in β, minimized at

  **β\* = Cov(X, Y) / σ_Y²**,   with   **Var X(β\*) = σ_X² (1 − ρ²)**,   ρ = Corr(X, Y).

(Substitute β\*: σ_X² + Cov²/σ_Y² − 2Cov²/σ_Y² = σ_X² − Cov²/σ_Y² = σ_X²(1 − ρ²).) The variance
reduction factor is (1 − ρ²): a control with |ρ| = 0.9 removes 81% of the variance.

**The control used by `optlib`.** Y = e^{−rT} S_T. Its mean is known exactly: by the martingale
property (note 01, section 2), 𝔼[S_T] = S e^{(r−q)T}, so

  𝔼[Y] = S e^{−qT}.

For a call, X = e^{−rT}(S_T − K)⁺ is strongly (positively) correlated with Y; for a put the correlation
is negative, which is no problem since β\* then has the opposite sign.

**β is estimated from the same sample.** In practice β\* is unknown; the implementation uses the
sample version β̂ = Ĉov(X, Y)/V̂ar(Y) (the OLS slope of X on Y). Then

  V̂_cv = X̄ − β̂ (Ȳ − 𝔼Y).

Using the same sample makes V̂_cv a nonlinear function of the data (a ratio-type estimator), so it is
not exactly unbiased; the bias is small against the per-sample SE (measured −0.086 SE at 200 paths,
over 3000 seeds, asserted in the notebook). The standard error is computed
from the per-sample values Aᵢ = Xᵢ − β̂ (Yᵢ − 𝔼Y). In-sample these have variance exactly
s_X² (1 − ρ̂²), where ρ̂ is the sample correlation, which is the quantity the notebook compares to the
measured SE ratio.

**Combination with antithetic sampling.** If both are enabled, X and Y above are the *pair averages*
P_X = ½(f(Z) + f(−Z)) and P_Y = ½ e^{−rT}(S_T(Z) + S_T(−Z)). Both are even functions of Z (P_Y is
proportional to cosh(σ√T Z)): antithetic sampling removes the odd part of each, and the control variate then
removes the part of the even payoff that is explained by cosh. The two reductions compose multiplicatively
on the *pair* statistics,

  Var V̂_both = (1 + ρ_anti) (1 − ρ_P²) σ²/n,   ρ_P = Corr(P_X, P_Y),

where ρ_P is **not** the correlation ρ of X with Y (it is the correlation of their even parts), so the
combined gain is not the product of the two separate gains and has to be measured with the pair
correlation; the notebook does so.

**Scope.** The control variate acts on the **price only**. The Greek estimators (sections 4 and 5)
are plain MC (antithetic if enabled), and `mc_greeks_se` reports their errors; a call to `mc_price`
returns the same Greeks whether or not `control_variate` is set.

## 4. Pathwise Greeks (delta, vega)

Write S_T = S exp( (r − q − ½σ²)T + σ√T Z ) and V = e^{−rT} 𝔼[g(S_T)] where the *law of Z does not
depend on the parameters*. If g is differentiable almost everywhere and Lipschitz (so the interchange
of derivative and expectation is justified by dominated convergence), then for a parameter θ

  ∂V/∂θ = e^{−rT} 𝔼[ g′(S_T) · ∂S_T/∂θ ].

Differentiating ln S_T = ln S + (r − q − ½σ²)T + σ√T Z:

* ∂S_T/∂S = S_T / S,
* ∂S_T/∂σ = S_T ( −σT + √T Z ) = S_T ( √T Z − σT ).

The payoffs have g′(s) = 1{s > K} for the call and g′(s) = −1{s < K} for the put (the kink at K has
probability zero). With ε = +1 for a call and −1 for a put and ITM = {ε(S_T − K) > 0}:

  **Δ = e^{−rT} 𝔼[ ε 1_{ITM} S_T / S ]**,
  **𝒱 = e^{−rT} 𝔼[ ε 1_{ITM} S_T ( √T Z − σT ) ]**.

Check (call delta): 𝔼[S_T 1_{S_T>K}] = S e^{(r−q)T} N(d₁) from note 01, section 2, so Δ = e^{−qT} N(d₁),
the closed form. The estimators are unbiased, and each per-sample value is an
i.i.d. average whose standard error is computed as in section 1 (on pair averages under antithetic
sampling).

Each pathwise per-sample value has finite variance (all moments of S_T and Z exist), so the CLT of
section 1 applies; the vega factor (√T Z − σT) is unbounded, so the variance is finite but not bounded
by a multiple of S_T.

## 5. Why pathwise fails for gamma, and the likelihood-ratio method

Differentiating the pathwise delta once more requires g″. Here g′ is a **step** (call: 1{s > K}), so
g″ = δ(s − K), a Dirac mass. Along any sampled path S_T ≠ K with probability one, so the pathwise
estimate of 𝔼[g″(S_T)(S_T/S)²] is **identically zero** on every sample, whereas the true gamma is
strictly positive. The interchange of derivative and expectation is invalid because the
pathwise function S ↦ g(S_T(S)) is piecewise linear (second derivative 0 almost everywhere), yet its
*expectation* is smooth: the averaging over Z smooths the kink and all the curvature of V sits in
the vanishing set of paths that land on the kink. (Finite-difference "bump and reprice with common
random numbers" suffers from the same cause: its variance is O(1/h) because only the O(h) fraction of
paths within h of K contribute, each with weight 1/h².)

**Likelihood ratio.** Move the parameter dependence from the payoff into the *density*. With
p(s; S) the density of S_T,

  V(S) = e^{−rT} ∫ g(s) p(s; S) ds,   so   Γ = ∂²V/∂S² = e^{−rT} ∫ g(s) ∂²p(s; S)/∂S² ds
    = e^{−rT} 𝔼[ g(S_T) · (∂²p/∂S²)/p ].

This needs only that p be smooth in S (it is), never a derivative of g; it therefore works for any
payoff. For the lognormal density, with z = ( ln(s/S) − (r − q − ½σ²)T ) / (σ√T) (the Z that generated s),

  p(s; S) = φ(z) / (s σ√T),   ∂z/∂S = −1/(Sσ√T).

Then ln p = −z²/2 − ln(sσ√T) − ½ ln 2π, so

  ∂ ln p/∂S = −z · ∂z/∂S = z / (Sσ√T),
  ∂² ln p/∂S² = (∂z/∂S)/(Sσ√T) − z/(S²σ√T) = −1/(S²σ²T) − z/(S²σ√T).

Since (∂²p/∂S²)/p = ∂² ln p/∂S² + (∂ ln p/∂S)²,

  **w_Γ(Z) = (Z² − 1)/(S²σ²T) − Z/(S²σ√T),   Γ = e^{−rT} 𝔼[ g(S_T) w_Γ(Z) ].**

(The same computation gives the LR delta weight Z/(Sσ√T), not implemented because pathwise delta has
lower variance.) The estimator is unbiased for any payoff. (The weight is a score-type quantity, so 𝔼[w_Γ] = 0: the
density integrates to 1 for every S, hence ∫ ∂²p/∂S² ds = 0.)

**Cost.** The weight is O(1/(S²σ²T)) in magnitude. For an at-the-money option the payoff on the paths
that matter is O(Sσ√T), so a per-sample value is O(1/(Sσ√T)), the same order as Γ itself: the
*relative* error stays O(1)/√n but the *absolute* SE grows like T^{−1/2}. For an out-of-the-money strike
the relative error also grows as T → 0, because fewer paths finish in the money. The likelihood-ratio
gamma therefore has a much larger variance than pathwise delta and vega, which is the price of its
generality and the reason gamma gets its own standard error from `mc_greeks_se`. In the implementation the
per-path contribution is e^{−rT} g(S_T) w_Γ(Z); out-of-the-money paths contribute zero (the payoff factor
vanishes), so only in-the-money paths are evaluated. Under antithetic sampling the pair average
(contribution(Z) + contribution(−Z))/2 is used and the error is computed on pair averages.

## 6. Standard errors of the Greeks

Delta, gamma and vega are each an average of per-sample values (path or pair average), so each has the
section 1 standard error s/√m with its own s. `mc_price` returns the three Greeks;
`mc_greeks_se` returns their three standard errors, from the same sample (same seed and
configuration). No control variate is applied to the Greeks (section 3, scope).

## Verified in notebook 02

[`notebooks/02-monte-carlo.ipynb`](../../notebooks/02-monte-carlo.ipynb) checks, with executed output:

| Claim | Section | Check in notebook |
|---|---|---|
| Error ∝ n^{−1/2} | 1 | log–log fit of RMS error and mean SE over many seeds, slope −½ ± 0.05 (`figures/02-convergence.png`) |
| SE is a valid error bar (CLT) | 1 | over many seeds, ~68% / ~95% of errors lie within 1 / 2 SE, for plain, antithetic and control-variate |
| Pair averaging and its SE | 2 | independent NumPy reconstruction of price and SE from the same normals, agreement to 1e−10 |
| Antithetic variance factor (1 + ρ) | 2 | measured SE² ratio vs. 1 + ρ̂ from the sample; ρ̂ ≤ 0 for call and put |
| 𝔼[Y] = S e^{−qT} | 3 | sample mean of Y within 4 SE |
| Optimal β and factor (1 − ρ²) | 3 | variance parabola minimized at β̂; SE² ratio equals 1 − ρ̂² to 1e−9 |
| Combined factor (1 + ρ)(1 − ρ_P²) | 3 | measured SE² ratio with both flags vs. prediction from pair correlations, 5% |
| Control variate is price-only | 3 | Greeks identical with the flag on/off |
| Pathwise derivatives of S_T | 4 | finite differences of S_T in S and σ with Z fixed |
| Pathwise delta, vega unbiased | 4 | reconstruction from Z; within 2 SE of closed form |
| Pathwise gamma is identically zero; CRN bump variance ∝ 1/h | 5 | second-derivative estimator is 0 on all samples vs. Γ > 0; support shrinks and per-path std grows by √10 per decade of h |
| LR weight = (∂²p/∂S²)/p | 5 | finite differences of the lognormal density |
| LR gamma unbiased | 5 | within 4 SE of closed form (and 2 SE coverage), calls and puts |
| LR cost as T → 0 | 5 | SE·√T constant (ATM), relative SE bounded (ATM) and growing (OTM) |
| Greek SEs valid under antithetic and CV | 6 | coverage over many seeds for delta, gamma, vega |
