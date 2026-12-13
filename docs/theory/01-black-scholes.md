# 01. Black–Scholes: replication, risk-neutral valuation, and the Greeks

This note derives the Black–Scholes–Merton price of a European option on an asset paying a
continuous dividend yield, derives every Greek in closed form, and states the no-arbitrage
relations the implementation relies on. Each claim is checked numerically in
[notebook 01](../../notebooks/01-black-scholes.ipynb) (see the last section for the map). The code
is `cpp/src/black_scholes.cpp`, exposed in Python as `optlib.bs_price`.

## 0. Conventions (used by every note and every pricer in `optlib`)

| Symbol | Meaning |
|---|---|
| S | spot price of the underlying |
| K | strike |
| T | time to expiry **in years** (the remaining life, T = expiry − t) |
| r | continuously compounded risk-free rate |
| q | continuous dividend yield (the asset pays q S dt in cash over [t, t+dt]) |
| σ | annualized volatility of log-returns |

* **Theta is ∂V/∂t per year**, where V is viewed as a function of calendar time t at fixed expiry
  date, so the remaining life T = expiry − t *decreases* as t grows. Hence θ = ∂V/∂t = −∂V/∂T.
  For a typical long option θ < 0 (time decay). Divide by 365 for "per day".
* **Vega is ∂V/∂σ per unit of σ** (not per volatility point); divide by 100 for "per 1%".
* **Rho is ∂V/∂r per unit of r** (not per 1%); divide by 100 for "per 1%".
* Delta = ∂V/∂S and gamma = ∂²V/∂S².
* A Greek that a method cannot supply is `NaN`; deterministic methods report `std_error = 0`.
* Notation: φ(x) = e^{−x²/2}/√(2π), N(x) = ∫_{−∞}^x φ.

## 1. The model and the replicating portfolio

Assume that under the real-world measure the underlying follows geometric Brownian motion

  dS = μ S dt + σ S dW,

with constant μ, σ, r, q, and frictionless trading with continuous rebalancing. Let V(S, t) be the
value of a derivative paying a function of S at expiry, and suppose V is C^{2,1}.

**Itô.** With dS² = σ²S² dt (since dW² = dt, dt dW = dt² = 0):

  dV = V_t dt + V_S dS + ½ σ² S² V_SS dt.

**Self-financing hedge.** Form Π = V − ΔS: short Δ shares against one derivative. A holder of the
asset receives the dividend q S dt, so a *short* position pays it. The (self-financing) change in
the portfolio value over dt is therefore

  dΠ = dV − Δ (dS + q S dt)
     = (V_t + ½σ²S²V_SS − qΔS) dt + (V_S − Δ) dS.

The only random term is (V_S − Δ) dS. Choose **Δ = V_S** at every instant; the portfolio is then
locally riskless: dΠ = (V_t + ½σ²S²V_SS − q S V_S) dt, with no dW term. A locally riskless portfolio
must earn the risk-free rate, otherwise there is an arbitrage (borrow at r and hold Π, or the
reverse):

  dΠ = r Π dt = r (V − S V_S) dt.

Equating the two expressions and collecting terms:

  **V_t + ½ σ² S² V_SS + (r − q) S V_S − r V = 0,   V(S, expiry) = payoff(S).**   (PDE)

Observations that the derivation makes explicit:

* μ has disappeared: the hedge removes all exposure to the direction of the stock, so preferences
  and expected returns do not enter the price.
* In terms of the remaining life τ = T (so ∂/∂t = −∂/∂τ) the PDE reads
  −V_τ + ½σ²S²V_SS + (r−q) S V_S − rV = 0 with the payoff as an *initial* condition at τ = 0.
* The PDE is linear, so prices of calls and puts are related by linear combinations of solutions
  (this is how parity arises, section 5).

## 2. Solution by risk-neutral expectation

The PDE is a backward Kolmogorov equation. By the **Feynman–Kac theorem**, its solution with
terminal condition g(S_T) is

  V(S, t) = e^{−rT} 𝔼^ℚ[ g(S_T) | S_t = S ],

where under the measure ℚ the stock follows dS = (r − q) S dt + σ S dW^ℚ. (The generator of that
diffusion is ½σ²S²∂_SS + (r−q)S∂_S, which is the differential operator in the PDE; the −rV term is
the discount.) Equivalently, under ℚ the discounted total-return asset e^{qt}S_t e^{−rt} is a martingale, which is
why **𝔼^ℚ[S_T] = S e^{(r−q)T}**.

Solving the SDE with Itô applied to ln S:

  S_T = S exp( (r − q − ½σ²) T + σ √T Z ),   Z ~ N(0, 1).

**European call.** g(S_T) = (S_T − K)⁺, and S_T > K exactly when Z > −d₂ where

  d₂ := [ ln(S/K) + (r − q − ½σ²) T ] / (σ√T).

Split e^{−rT}𝔼[(S_T − K) 1_{S_T>K}] into two pieces.

*Second piece.* 𝔼[1_{S_T>K}] = ℙ(Z > −d₂) = N(d₂).

*First piece.* Substituting S_T:

  𝔼[S_T 1_{S_T>K}] = S e^{(r−q−σ²/2)T} ∫_{−d₂}^{∞} e^{σ√T z} φ(z) dz.

Complete the square: e^{σ√T z} φ(z) = e^{σ²T/2} φ(z − σ√T). So the integral is
e^{σ²T/2} ∫_{−d₂}^∞ φ(z − σ√T) dz = e^{σ²T/2} N(d₂ + σ√T), and therefore

  𝔼[S_T 1_{S_T>K}] = S e^{(r−q)T} N(d₁),   d₁ := d₂ + σ√T = [ ln(S/K) + (r − q + ½σ²) T ] / (σ√T).

(The same manipulation is a change of measure: under the stock-numéraire measure, Z shifts by σ√T.)

Multiply by e^{−rT}:

  **C = S e^{−qT} N(d₁) − K e^{−rT} N(d₂).**

**European put.** By the identical computation with Z < −d₂ (or by parity, section 5):

  **P = K e^{−rT} N(−d₂) − S e^{−qT} N(−d₁).**

*Interpretation.* N(d₂) is the ℚ-probability of finishing in the money; S e^{−qT} N(d₁) is the value
of the stock leg (the "asset-or-nothing" option), K e^{−rT}N(d₂) the discounted strike leg
("cash-or-nothing").

**Check that C solves the PDE.** This follows from Feynman–Kac, but the Greeks below also give a
direct algebraic confirmation (section 4.5), which the notebook tests to roundoff.

## 3. A key identity

Because d₁² − d₂² = (d₁ − d₂)(d₁ + d₂) = σ√T · 2[ln(S/K) + (r−q)T]/(σ√T) = 2 ln(S/K) + 2(r−q)T,

  φ(d₂)/φ(d₁) = exp((d₁² − d₂²)/2) = (S/K) e^{(r−q)T},

that is

  **S e^{−qT} φ(d₁) = K e^{−rT} φ(d₂).**   (ID)

(ID) is what makes the "obvious" Greeks so simple: the terms produced by differentiating N(d₁) and
N(d₂) with respect to the inputs nearly cancel. We will also use the elementary derivatives

  ∂d₁/∂S = ∂d₂/∂S = 1/(Sσ√T),   d₁ − d₂ = σ√T.

## 4. The Greeks in closed form

Write C = S e^{−qT}N(d₁) − K e^{−rT}N(d₂). The chain rule gives, for any parameter x,

  ∂C/∂x = (explicit terms) + S e^{−qT}φ(d₁) ∂d₁/∂x − K e^{−rT}φ(d₂) ∂d₂/∂x.

Using (ID) the last two terms combine to **S e^{−qT}φ(d₁) · ∂(d₁ − d₂)/∂x**. This is the structure
behind every derivation below.

### 4.1 Delta
x = S: the explicit term is e^{−qT}N(d₁), and ∂(d₁ − d₂)/∂S = 0. So

  **Δ_C = e^{−qT} N(d₁),   Δ_P = Δ_C − e^{−qT} = −e^{−qT} N(−d₁).**

### 4.2 Gamma
Differentiate Δ_C = e^{−qT}N(d₁) once more: ∂Δ/∂S = e^{−qT} φ(d₁) · 1/(Sσ√T). Put and call have the
same gamma, because Δ_C − Δ_P is constant in S:

  **Γ = e^{−qT} φ(d₁) / (S σ √T).**

### 4.3 Vega
x = σ: there is no explicit σ-dependence, and ∂(d₁ − d₂)/∂σ = √T. So

  **𝒱 = S e^{−qT} φ(d₁) √T**   (per unit of σ; the same for call and put).

### 4.4 Rho
x = r: the explicit term is +KTe^{−rT}N(d₂) (from d/dr of −Ke^{−rT}), and ∂(d₁ − d₂)/∂r = 0. So

  **ρ_C = K T e^{−rT} N(d₂),   ρ_P = −K T e^{−rT} N(−d₂).**

(Rho for a put is the call's rho minus KTe^{−rT}, the derivative of the parity constant.)

### 4.5 Theta
θ = ∂C/∂t = −∂C/∂T. With x = T: the explicit terms are −q S e^{−qT}N(d₁) + r K e^{−rT}N(d₂),
and ∂(d₁ − d₂)/∂T = σ/(2√T). So ∂C/∂T = −qSe^{−qT}N(d₁) + rKe^{−rT}N(d₂) + Se^{−qT}φ(d₁)σ/(2√T)
and

  **θ_C = − S e^{−qT} φ(d₁) σ / (2√T) − r K e^{−rT} N(d₂) + q S e^{−qT} N(d₁),**

  **θ_P = − S e^{−qT} φ(d₁) σ / (2√T) + r K e^{−rT} N(−d₂) − q S e^{−qT} N(−d₁).**

**Algebraic check against the PDE.** Plug Δ, Γ, θ into θ + (r−q)SΔ + ½σ²S²Γ − rC:

* ½σ²S²Γ = ½ σ S e^{−qT}φ(d₁)/√T, which cancels the first term of θ_C;
* the remaining terms are −rKe^{−rT}N(d₂) + qSe^{−qT}N(d₁) + (r−q)Se^{−qT}N(d₁) − r(Se^{−qT}N(d₁) − Ke^{−rT}N(d₂)) = 0.

So **θ + (r−q) S Δ + ½ σ² S² Γ = r V**, the "Greek form" of the PDE. Rearranged, θ + ½σ²S²Γ = r(V − SΔ) + qSΔ: for a delta-hedged position the time decay
and the gamma term offset each other up to the financing and dividend carry. This is the trade-off
that drives note 08.

### 4.6 Summary (code in `bs_price`)

| Greek | Call | Put |
|---|---|---|
| Δ | e^{−qT} N(d₁) | −e^{−qT} N(−d₁) |
| Γ | e^{−qT} φ(d₁)/(Sσ√T) | same |
| 𝒱 | S e^{−qT} φ(d₁) √T | same |
| θ | −S e^{−qT}φ(d₁)σ/(2√T) − rKe^{−rT}N(d₂) + qSe^{−qT}N(d₁) | −S e^{−qT}φ(d₁)σ/(2√T) + rKe^{−rT}N(−d₂) − qSe^{−qT}N(−d₁) |
| ρ | KTe^{−rT}N(d₂) | −KTe^{−rT}N(−d₂) |

## 5. Put–call parity by no-arbitrage

Consider, at time t, a portfolio long one European call and short one European put, same strike K and
expiry. At expiry its payoff is (S_T − K)⁺ − (K − S_T)⁺ = S_T − K, **whatever S_T is**. The same payoff
is delivered by holding e^{−qT} shares (reinvesting dividends buys the rest, ending with exactly one
share at T) and borrowing K e^{−rT} (repaid as K at T). Two portfolios with identical payoffs in every
state must have identical value today; otherwise buy the cheap one and sell the expensive one for a
riskless profit. Hence

  **C − P = S e^{−qT} − K e^{−rT}.**   (parity)

This is *model-free*: it uses only the absence of arbitrage and holds for European options under any
dynamics. Direct consequences (all used as tests):

* Δ_C − Δ_P = e^{−qT} (differentiate in S); Γ and 𝒱 are equal for call and put (the right side is linear in S and does not depend on σ);
* ρ_C − ρ_P = K T e^{−rT} (differentiate in r);
* θ_C − θ_P = −∂_T(Se^{−qT} − Ke^{−rT}) = q S e^{−qT} − r K e^{−rT}.

Parity also checks the formulas of section 2 directly: N(d) + N(−d) = 1 turns C − P into
Se^{−qT}(N(d₁) + N(−d₁)) − Ke^{−rT}(N(d₂) + N(−d₂)) = Se^{−qT} − Ke^{−rT}.

Parity does **not** hold for American options (it becomes an inequality, S − K ≤ C_A − P_A ≤ S − K e^{−rT}
for q = 0); this is why `bs_price` rejects `ExerciseStyle::American`.

## 6. Limits and numerical behaviour

* **T → 0 or σ → 0.** Then σ√T → 0 and d₁, d₂ → ±∞ according to the sign of
  ln(S e^{−qT}) − ln(K e^{−rT}), the log of the discounted-forward moneyness. The price tends to the
  discounted intrinsic value max(S e^{−qT} − K e^{−rT}, 0) (call), Δ → 0 or e^{−qT}, and Γ, 𝒱 → 0
  except at the money, where Γ = O(1/(σ√T)) diverges as the kink in the payoff is approached. The
  implementation computes d₁ with σ√T > 0 (guaranteed by `validate`), and `norm_cdf` uses `erfc`, so
  the far tails (N(−40) ≈ 0) are exact zeros, not NaNs. Even for an expiry of 10⁻⁶ years or a
  volatility of 10⁻⁶, the price and all Greeks come out finite, with the price within 10⁻³ of the
  discounted intrinsic value away from the money (checked in the notebook and in
  `cpp/tests/test_black_scholes.cpp`).
* **Large S/K, S → ∞:** call → Se^{−qT} − Ke^{−rT}, Δ → e^{−qT}.
* **Monotonicity in σ:** 𝒱 > 0 for all inputs, so C is strictly increasing in σ; this is the
  existence-and-uniqueness fact behind implied volatility (note 06).
  In floating point the price is flat at rounding level where 𝒱 underflows (deep out of the money
  at small σ); the notebook checks strict increase of price and 𝒱 > 0 for σ ≥ 0.1 on a σ grid.
* **Accuracy.** All pieces are single closed-form evaluations; the error is a few ulps amplified by
  the conditioning of the subtraction in C = (…) − (…). The tests demand 1e−12 relative agreement with
  reference values.

## Verified in notebook 01

[`notebooks/01-black-scholes.ipynb`](../../notebooks/01-black-scholes.ipynb) checks, with executed output:

| Claim | Section | Check in notebook |
|---|---|---|
| Price/Greek reference values (base case, Hull) | 2, 4 | table of reference vs. computed, max error |
| Lognormal integral = closed form | 2 | numerical quadrature of the risk-neutral integral; Monte Carlo with `NormalRng` within 4 SE |
| Identity (ID) | 3 | residual over a grid |
| Greeks are the derivatives of the price | 4 | central differences of `bs_price` |
| Greek form of the PDE | 4.5 | residual θ + (r−q)SΔ + ½σ²S²Γ − rV over a grid |
| Parity and its Greek corollaries | 5 | residual heatmap (`figures/01-parity-residual.png`) |
| Shape of the Greeks | 4 | `figures/01-greeks-vs-S.png` |
| Limits | 6 | prices at T = 10⁻⁶ and σ = 10⁻⁶ against intrinsic; Γ, 𝒱 → 0 and Δ → 0 or e^{−qT} away from the money; the S → ∞ limits; monotonicity of price and vega over a σ grid |
| American parity inequality | 5 | `binomial_price` American at q = 0 on a 1000-step tree |
| E[S_T] = S e^{(r−q)T} | 2 | Monte Carlo mean within 4 SE |
