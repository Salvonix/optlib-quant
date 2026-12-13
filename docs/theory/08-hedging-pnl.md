# 08. Delta hedging: the P&L is realized versus implied volatility, weighted by gamma

An option sold at an implied volatility σᵢ and delta-hedged does not make or lose money because the stock goes up or down. It makes or
loses money because the stock's *realized* volatility σᵣ differs from σᵢ, and only where and when the option has gamma. This note derives
that statement from Itô's lemma and the Black–Scholes PDE, gives its discrete-time version, contrasts hedging at the implied and at the
realized volatility, derives the error of hedging at finitely many dates, and shows why two paths with the same realized volatility can
end with opposite P&L. Conventions (r, q continuous, T in years, θ = ∂V/∂t per year, vega per unit) are those of
[note 01](01-black-scholes.md). Each claim is checked numerically in [notebook 08](../../notebooks/08-hedging-pnl.ipynb) (map in the last
section). The code is `python/optlib/hedging.py`, exposed as `optlib.bs_vec`, `optlib.simulate_gbm` and `optlib.delta_hedge`.

Notation: V(t, S; σ) is the Black–Scholes value of the option at vol σ, with Δ = V_S, Γ = V_SS, θ = V_t. Subscripts i, r, h mean "evaluated
at σᵢ, σᵣ, σ_h" (implied, realized, hedging vol). τ = T − t is the remaining life. All numbers below are for a call with S₀ = 100,
K = 105, T = 0.5, r = 4%, q = 1.3% (an SPY-like dividend yield), σᵢ = 20%, real-world drift μ = 9%, 252 rebalancing dates and 20 000
paths, unless stated otherwise.

## 1. The trade and its accounting

At t = 0 we **sell** one option for the premium Vᵢ(0, S₀) and put the premium in cash. At each rebalancing date we hold Δ_h(t, S_t)
shares, buying or selling them against cash. The cash earns r. The shares pay the dividend yield q, which is reinvested in the stock:
Δ shares at the start of a step of length δt are Δ e^{qδt} shares at its end. At T we pay the option's payoff out of the portfolio. The
**P&L** is the terminal value of the portfolio, discounted to 0:

  pnl = e^{−rT} (cash_T + shares_T · S_T − payoff(S_T)).

The portfolio is self-financing: after the premium, no money is added or taken out. A short option makes money when σᵣ < σᵢ, as
derived next. `delta_hedge(paths, K, T, r, q, sigma_implied, sigma_hedge)` computes `pnl` per path. It is vectorized over paths and
loops only over the dates.

## 2. Continuous hedging at the implied vol: the gamma–theta argument

Let the stock follow dS = μS dt + σᵣS dW under the real-world measure, with any drift μ. Hedge continuously with Δ = Δᵢ. Mark the option
at σᵢ and define the marked value of the position

  Π_t = B_t + Δ_t S_t − Vᵢ(t, S_t),   Π₀ = 0,

where B is the cash. Self-financing means the portfolio of cash and shares changes only through the share price, the dividend and the
interest: d(B + ΔS) = Δ dS + qΔS dt + rB dt. Itô's lemma for the option, with the *realized* quadratic variation (dS)² = σᵣ²S² dt, gives

  dVᵢ = θᵢ dt + Δᵢ dS + ½ Γᵢ σᵣ² S² dt.

The dS terms cancel (that is what delta hedging is for), and

  dΠ = qΔS dt + rB dt − θᵢ dt − ½ Γᵢ σᵣ² S² dt.

Now use the PDE at σᵢ in Greek form (note 01, section 4.5): θᵢ = rVᵢ − (r − q)SΔ − ½σᵢ²S²Γᵢ. Substituting,

  dΠ = qΔS dt + rB dt − rVᵢ dt + (r − q)SΔ dt + ½σᵢ²S²Γᵢ dt − ½σᵣ²S²Γᵢ dt
     = r(B + ΔS − Vᵢ) dt + ½ Γᵢ S² (σᵢ² − σᵣ²) dt
     = r Π dt + ½ Γᵢ S² (σᵢ² − σᵣ²) dt.

So d(e^{−rt}Π) = ½ e^{−rt} Γᵢ S² (σᵢ² − σᵣ²) dt, with no dW term. Since Vᵢ(T, S) is the payoff, Π_T is the terminal value of the
portfolio, and

  **pnl = ½ ∫₀ᵀ e^{−rt} Γᵢ(t, S_t) S_t² (σᵢ² − σᵣ²) dt.**

* **Sign.** Γ > 0 for a call or a put, so the short option gains when σᵣ < σᵢ and loses when σᵣ > σᵢ. Each instant it collects the
  time decay priced at σᵢ (the −θ and carry terms, which add to ½σᵢ²S²Γ) and pays the convexity ½σᵣ²S²Γ that the stock actually
  delivers. A long option has the opposite sign.
* **Drift.** μ does not appear. With σᵣ = σᵢ the P&L is 0 on every path, whatever μ is. When σᵣ ≠ σᵢ the drift matters only through where
  it sends the spot, that is through the weight Γ S² along the path.
* **Dividends.** The term qΔS dt (the dividends on the hedge) cancels the −qSΔ inside (r − q)SΔ. A hedger who forgot to collect them
  would lose ∫₀ᵀ e^{−rt} qΔS dt. On the discrete grid the loss is exactly Σ_k e^{−r t_{k+1}} Δ_k (e^{qδt} − 1) S_{k+1}.
* **Rates.** The factor e^{−rt} comes from discounting a P&L made at t back to 0. It is why `gamma_pnl` below discounts each step.

The notebook (with σᵢ = 0.20) measures mean P&L **+1.41, 0.00, −1.42** for σᵣ = 0.15, 0.20, 0.25. The means of the right-hand side
evaluated along the same paths are equal to these to 0.005 and agree with them within 4 standard errors (SE). The standard deviations of
the P&L are 0.53, 0.32 and 0.74. With σᵣ = σᵢ the mean is 0 within 4 SE at μ = 9%, μ = r and μ = −10%. A dividend-blind hedger
loses **0.311** on average, which is 120 SE; the continuous-time size q∫e^{−rt}SΔ dt agrees with it to 1%.

## 3. Discrete hedging: the pathwise formula

Rebalance at t_k = kδt, k = 0, …, N − 1, with δt = T/N, and write x_k = ln(S_{k+1}/S_k), δS = S_{k+1} − S_k. Rebalancing at t_k does
not change Π, so the discounted P&L is the sum of the one-step changes of e^{−rt}Π. Over (t_k, t_{k+1}] the cash grows by e^{rδt}, the
Δ_k shares become Δ_k e^{qδt} shares, and the option mark moves from V_k to V_{k+1}:

  e^{−r t_{k+1}} Π_{k+1} − e^{−r t_k} Π_k = e^{−r t_k} [ Δ_k (e^{(q−r)δt} S_{k+1} − S_k) − (e^{−rδt} V_{k+1} − V_k) ].

Expand both brackets. Since δS = O(δt^{1/2}), Taylor gives V_{k+1} = V + θδt + ΔδS + ½ΓδS² + O(δt^{3/2}) and e^{(q−r)δt}S_{k+1} − S_k =
δS + (q − r)Sδt + O(δt^{3/2}). The ΔδS terms cancel, and the PDE turns −θ + rV − (r − q)SΔ into ½σᵢ²S²Γ, so each step contributes

  ½ e^{−r t_k} Γ_k (σᵢ² S_k² δt − δS²) + O(δt^{3/2}).

Finally δS = S_k(e^{x_k} − 1) = S_k(x_k + x_k²/2 + …), so δS² = S_k² x_k² + O(δt^{3/2}). Summing over steps,

  **pnl ≈ gamma_pnl = ½ Σ_k e^{−r t_k} Γ_k S_k² (σᵢ² δt − x_k²) = ½ Σ_k e^{−r t_k} Γ_k S_k² (σᵢ² − x_k²/δt) δt.**

This is the formula `delta_hedge` returns as `gamma_pnl` (Γ at the hedging vol, which here is σᵢ). The continuous P&L of section 2 is
recovered by replacing each squared return x_k² by its expectation σᵣ²δt. The difference between the two is a sum of terms
½e^{−rt}ΓS²(σᵣ²δt − x_k²), each with mean zero given the past: that is the **hedging error** of section 5.

The agreement is pathwise, not only in mean. The correlation of `pnl` and `gamma_pnl` over 20 000 paths is **0.998, 0.991, 0.995** for
σᵣ = 0.15, 0.20, 0.25 (`figures/08-pathwise-scatter.png`). The residual pnl − gamma_pnl collects the third- and higher-order Taylor terms.
On the same Brownian paths observed on 25 … 1600 dates its standard deviation falls with a log–log slope of about **−0.72**. That is
faster than the hedging error (slope −½) but slower than the O(δt) a smooth expansion would suggest. A heuristic explanation, not
derived here: in the last few steps before expiry, near the strike, the move over one step is not small compared with the scale Sσ√τ
on which Γ varies, so the expansion is poor there.

## 4. Hedging at another vol: realized-delta hedging locks in V(σᵢ) − V(σᵣ)

Now hedge with Δ_h at an arbitrary vol σ_h while the premium received is still Vᵢ. Mark the position at σ_h:
Π^h_t = B_t + Δ_h S_t − V_h(t, S_t), so Π^h₀ = Vᵢ(0) − V_h(0) (the cash starts at the premium Vᵢ). The algebra of section 2 with σ_h in
place of σᵢ gives d(e^{−rt}Π^h) = ½ e^{−rt} Γ_h S² (σ_h² − σᵣ²) dt. Since V_h(T) is also the payoff,

  **pnl = Vᵢ(0, S₀) − V_h(0, S₀) + ½ ∫₀ᵀ e^{−rt} Γ_h S² (σ_h² − σᵣ²) dt.**

The discrete version is `gamma_pnl` with Γ_h and σ_h plus the constant Vᵢ − V_h. Two cases:

* **Implied-vol delta (σ_h = σᵢ):** the constant vanishes and the P&L is the path-dependent integral of section 2.
* **Realized-vol delta (σ_h = σᵣ):** the integral vanishes and the P&L is **Vᵢ(0) − Vᵣ(0)**, known at inception and the same on every
  path, up to the discrete hedging error. The hedge replicates the option priced at σᵣ, while the buyer paid for it at σᵢ. The catch
  is that σᵣ is not known in advance.

Measured with daily hedging: Vᵢ − Vᵣ = **+1.366** for σᵣ = 0.15 and **−1.387** for σᵣ = 0.25. The realized-delta means are **+1.362**
and **−1.393**, within 4 SE. Their standard deviations are **0.23** and **0.40**, against 0.53 and 0.74 for the implied-delta hedge.
What is left is the discrete hedging error of section 5. Section 5 derives √(π/4)·σᵣ·vegaᵣ/√N at the money and for small σ√T;
applying it to this 5% out-of-the-money call with σ√T up to 0.18 extends the law beyond its derivation, and that is why the
measured ratios are 1.02 to 1.04 rather than 1 (the notebook allows 10%).
The figure `figures/08-headline.png` shows both families of distributions.

**The two means differ, and why.** Both hedges receive the same premium and owe the same payoff, so their P&Ls differ only by the gains on
the extra shares Δᵢ − Δᵣ. On the grid, exactly,

  pnl_imp − pnl_rea = Σ_k e^{−r t_{k+1}} (Δᵢ − Δᵣ)_k (e^{qδt} S_{k+1} − e^{rδt} S_k).

Given S_k, the bracket has mean S_k(e^{(μ+q)δt} − e^{rδt}). This is proportional to the stock's excess return μ + q − r (price drift
plus dividend yield, minus the rate). Under the risk-neutral drift μ = r − q the gap has mean zero, so

  E^{Q,σᵣ}[ ½ ∫₀ᵀ e^{−rt} Γᵢ S² (σᵢ² − σᵣ²) dt ] = V(σᵢ) − V(σᵣ),

where the expectation is risk-neutral with volatility σᵣ. The notebook checks this with μ = r − q: the gap's mean is within 4 SE of 0,
and the implied-delta mean is within 4 SE of Vᵢ − Vᵣ. With μ = 9% the implied-delta hedger also earns the risk premium on its residual
stock position Δᵢ − Δᵣ. The measured mean gaps are **+0.050** (σᵣ = 0.15) and **−0.030** (σᵣ = 0.25). The sign is that of
(Δᵢ − Δᵣ)(μ + q − r). For a call, ∂Δ/∂σ = −e^{−qτ}φ(d₁)d₂/σ (because ∂d₁/∂σ = −d₂/σ), which is positive when d₂ < 0. This
out-of-the-money call has d₂ < 0 at inception, so with σᵣ < σᵢ the implied-delta hedger holds more stock (Δᵢ > Δᵣ) and gains from the
premium.

## 5. Rebalancing frequency: std ≈ √(π/4) · σ · vega / √N

Take σᵣ = σᵢ = σ, so the P&L is the pure hedging error. By section 3, to leading order

  pnl ≈ Σ_k ε_k,   ε_k = ½ e^{−r t_k} Γ_k S_k² (σ²δt − x_k²).

Given the past, x_k is normal with variance σ²δt and a mean of order δt. So E[ε_k | past] = O(δt²) and the ε_k are uncorrelated to leading
order: their variances add. For a normal x with mean 0, Var(x²) = 2σ⁴δt², so

  Var(pnl) ≈ Σ_k ¼ E[e^{−2r t_k} Γ_k² S_k⁴] · 2σ⁴δt² ≈ ½ σ⁴ δt ∫₀ᵀ E[Γ² S⁴] dt   (discounting neglected).

To evaluate the integral at the money (K = S₀), neglect rates and the drift of ln S and use small σ√T: Γ S² = S e^{−qτ} φ(d₁)/(σ√τ) with
d₁ ≈ y/(σ√τ), y = ln(S_t/K) ~ N(0, σ²t), and S ≈ K in the prefactor. Then

  E[(Γ S² σ)²] ≈ (K²/τ) E[φ(y/(σ√τ))²] = (K²/(2πτ)) E[e^{−y²/(σ²τ)}] = (K²/(2πτ)) (1 + 2t/τ)^{−1/2} = K² / (2π √(τ(2T − τ))),

using E[e^{−a y²}] = (1 + 2aVar(y))^{−1/2} for a normal y with mean 0, and t = T − τ. Spot at a fixed point K would give a non-integrable
1/τ. Averaging over where the spot is at time t removes the singularity. With τ = 2Tu,

  ∫₀ᵀ dτ / √(τ(2T − τ)) = ∫₀^{1/2} du / √(u(1 − u)) = [2 arcsin √u]₀^{1/2} = π/2,

so Var(pnl) ≈ ½ σ² δt · (K²/2π) · (π/2) = σ²K²T/(8N). In the same approximation the ATM vega is K√T φ(0) = K√T/√(2π), so
K²T = 2π vega², and

  **std(pnl) ≈ √(π/4) · σ · vega / √N.**

For the same formula see e.g. Kamal & Derman (1999); the derivation here is self-contained and does not rely on it. The constant √(π/4) ≈ 0.886 comes from the time profile of the hedging error: Γ is large near
expiry, but only in a window of width σ√τ around the strike.

At the money (K = 100, T = 0.25, r = 4%, q = 1.3%, σ = 0.2, vega = 19.75), with the same 10 000 Brownian paths observed on N = 25 … 1600
dates (`figures/08-frequency.png`), the measured std divided by the formula is within **0.04** of 1 for every N and within **0.01** for
N ≥ 400. The log–log slope over N ≥ 100 is **−0.49**, and std(4N)/std(N) lies between **0.50 and 0.51**. The neglected terms (rates,
the drift of ln S, σ√T = 0.1) are of relative order a few percent.

## 6. Same realized volatility, different P&L: where the variance happens

Write the continuous P&L of section 2 with an instantaneous realized variance σ_t² (any process):

  pnl = ∫₀ᵀ w_t (σᵢ² − σ_t²) dt,   w_t = ½ e^{−rt} Γᵢ(t, S_t) S_t² ≥ 0.

Realized volatility measures only the unweighted total ∫σ_t² dt. The P&L weighs each moment's variance by the dollar gamma w_t. That
weight is largest near the strike and grows toward expiry like 1/√τ at the money, while far from the strike it decays like
φ(ln(S/K)/(σ√τ)). So the same total variance can give either sign:

* **Constructed pair.** 252 daily returns of size 0.5σᵢ√δt in the first half and √1.75·σᵢ√δt in the second, with alternating signs so
  the spot stays at the strike K = S₀ = 100. The same returns in reverse order give the second path. Both have realized variance exactly
  σᵢ²T and both end at S₀. The path with the variance late, where w is large, gives **pnl = −1.21** (gamma_pnl −1.39). The path with the
  variance early gives **+1.77** (gamma_pnl +1.51).
* **Simulated pair.** Among the 20 000 paths with σᵣ = σᵢ, about 1 700 have realized vol within 0.001 of 0.20. Their P&L still has
  standard deviation **0.16**, against 0.32 over all paths: fixing the realized vol only halves the standard deviation. The lowest and
  highest of them end at **−0.86** and **+0.81**. For both, more than half of the final gamma P&L is made in the last 10 trading days
  (`figures/08-path-dependence.png`).

This is why an option book hedged at the implied vol is a bet on realized variance weighted by dollar gamma, not a pure bet on realized
volatility.

## Verified in notebook 08

[`notebooks/08-hedging-pnl.ipynb`](../../notebooks/08-hedging-pnl.ipynb) checks, with executed output:

| Claim | Section | Check in notebook |
|---|---|---|
| `bs_vec` equals the library pricer; PDE in Greek form at the base point | 1, 2 | 10⁻¹² (price), 10⁻¹³ (delta), 10⁻¹⁴ (gamma); residual 10⁻¹² |
| Sign of the short-option P&L; mean = mean of ½∫e^{−rt}ΓS²(σᵢ² − σᵣ²)dt | 2 | signs at 4 SE; difference within 4 SE; quoted means, stds to 0.005 |
| No dependence on μ when σᵣ = σᵢ | 2 | mean within 4 SE at μ = 9%, r, −10% |
| Dividends on the hedge | 2 | blind hedger: exact identity to 10⁻¹⁰, mean −0.311 ± 0.0005, < −20 SE; continuous size within 1% |
| Pathwise pnl ≈ gamma_pnl | 3 | corr > 0.99, quoted 0.998, 0.991, 0.995 to 5·10⁻⁴ |
| Residual of higher order | 3 | std decreasing in N; slope −0.72 ± 0.05 |
| Realized-delta hedge locks in Vᵢ − Vᵣ | 4 | mean within 4 SE; quoted values to 5·10⁻⁴, stds to 0.005; std/law within 10%, in [1.015, 1.045] |
| Gap identity, risk-neutral mean, risk premium, sign via ∂Δ/∂σ | 4 | identity to 10⁻¹⁰; μ = r − q: gap and mean within 4 SE; μ = 9%: gap > 4 SE, +0.050 and −0.030 to 5·10⁻⁴; d₂ < 0 and vanna formula to 10⁻⁶ |
| std ≈ √(π/4)σ vega/√N | 5 | vega 19.75; ratio within 0.04 (all N), 0.01 (N ≥ 400); slope −0.49 (within 0.02 of −½); std(4N)/std(N) in [0.50, 0.51] |
| Same realized vol, different P&L | 6 | constructed: realized vol 0.2 to 10⁻¹², pnl −1.21, +1.77, gamma_pnl −1.39, +1.51 (0.005); simulated: 1 600–1 900 paths, std 0.16 vs 0.32, −0.86, +0.81, last 10 steps > half |
