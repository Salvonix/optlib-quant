# 07. The SPY smile: forwards from parity, the smile, and the American gap

Black–Scholes assigns one volatility to every option; the market does not. Inverting the formula quote by quote gives an *implied volatility* that
depends on strike and expiry, and the picture of that dependence is the smile. This note builds the smile from a real option chain: it
extracts the forward and the discount factor of each expiry from put–call parity (so that r and q need not be guessed), explains why only
out-of-the-money quotes are used, measures how far the American exercise right distorts an implied volatility read as European, and says what the
skew means for the risk-neutral distribution of the index. Conventions (r, q continuous, T in years) are those of [note 01](01-black-scholes.md);
the implied-volatility solver and its European and American contracts are in [note 06](06-implied-vol.md); early exercise on the lattice is
in [note 03](03-binomial.md). Every number below is asserted in [notebook 07](../../notebooks/07-spy-smile.ipynb) (map in the last section). The code is
`python/optlib/data.py` and `python/optlib/smile.py`; the download is `scripts/fetch_spy.py`.

Notation. F = S e^{(r−q)T} is the forward, DF = e^{−rT} the discount factor, k = ln(K/F) the log-moneyness, w = σ√T.

## 1. The snapshot

`scripts/fetch_spy.py` downloads the SPY chains for the expiries 7 to 365 days out (the only network call in the project), cleans them and writes
`data/spy_chain_<date>.csv`. Notebooks and tests read that file. The snapshot used here has

* `asof` = 2026-12-11 (the date of the last daily bar) and spot S = 705.29 (that bar's close was missing, so the vendor's last price is used);
* 5443 quotes over 21 expiries, from T = 0.0192 to T = 0.8027, with T = calendar days / 365 measured from `asof` to the expiry date (all quotes are read as of the 16:00 close).

The download happened on a weekend, so the quotes are those left by Friday's close; many are stale or one-sided. The cleaning keeps a quote only if

1. bid > 0 and ask ≥ bid (no zero bids, no crossed markets) and neither is missing;
2. open interest > 0;
3. the relative spread (ask − bid)/mid is at most 0.25, with mid = (bid + ask)/2.

The thresholds are parameters of `clean_chain`. They remove quotes that carry no information (a zero bid says nothing about the price), but they cannot
remove a quote that is tight, non-crossed and simply wrong, which is why section 2 adds a robust step.

## 2. Parity: the forward and the discount factor

**Parity.** A European call minus a European put with the same strike and expiry pays S_T − K at T whatever S_T is, so its price is the value of that
payoff: C − P = DF (F − K) = DF·F − DF·K. This contains no volatility and no model (note 01 derives it from replication). It is a straight line in K, with slope −DF and intercept DF·F.

**Regression.** For each expiry take the n = 20 strikes nearest the spot that are quoted as both a call and a put, and fit the line y_i = C_i − P_i = a + b K_i by least squares.
Then DF = −b and F = a/DF, and with the spot

  r = −ln(DF)/T,   q = r − ln(F/S)/T,

which makes S e^{(r−q)T} = F and e^{−rT} = DF exactly. No dividend or interest-rate assumption enters; r and q here are the numbers
that reproduce the market's forward and discount factor inside the Black–Scholes formula. Section 3 uses them to price every strike of the expiry.

**Precision of the regression.** With e_i of variance s², n strikes and S_xx = Σ(K_i − K̄)², least squares gives

  Var(b) = s²/S_xx,   Var(a) = s² (1/n + K̄²/S_xx).

(The slope is b = Σ(K_i − K̄) y_i / S_xx, a linear combination of the y_i with weights (K_i − K̄)/S_xx whose squares sum to 1/S_xx; the intercept is ȳ − b K̄, and ȳ and b are uncorrelated, which gives the
second formula.) A simulation with 20 strikes spaced 5 apart around 500, s = 0.05 and 4000 draws reproduces both standard deviations to within 5%. On the SPY chains, with s the residual standard deviation of the fit,

| expiry | T | SE(DF) | SE(r) ≈ SE(DF)/(DF·T) |
|---|---|---|---|
| 2026-12-18 | 0.0192 | 0.0031 | 0.1562 |
| 2027-03-19 | 0.2685 | 0.0032 | 0.0116 |
| 2027-09-17 | 0.7671 | 0.0021 | 0.0027 |

The dollar noise of the fit is about the same at all expiries, but r divides it by T. For the shortest expiry the implied r is uncertain by 16 percentage points
and means nothing individually; for expiries beyond T = 0.1 it is determined to about a percentage point.
The implied r should not be read as an interest rate. Parity holds for European options only, and SPY options are American. For an American put P_Am = P_Eu + (early-exercise premium), a premium that grows with K, so C − P decreases faster in K than DF (F − K): the fitted slope is steeper than −DF, the fitted DF is too large and the implied r too small. This is checked on a synthetic American chain priced on the tree at the known r = 4%, q = 1.2%, σ = 0.19, S = 705.29 (strikes 600 to 810):

| T | strikes used | F error | fitted DF (true) | implied r (true 0.04) |
|---|---|---|---|---|
| 0.2685 | 20 nearest | −0.5968 | 1.0020 (0.98932) | −0.0074 |
| 0.7671 | 20 nearest | −2.026 | 0.99568 (0.96978) | 0.0056 |
| 0.7671 | 4 nearest | −1.890 | 0.99505 | — |

F is still recovered to 0.3%, but DF is biased towards and past 1 and r is biased low by several percentage points. Using only the 4 strikes nearest the spot lowers the fitted DF slightly (1.0020 to 1.0012 at T = 0.2685) and does not remove the bias, because the premium is already present at the money. This reproduces the direction of the SPY fit (DF biased towards 1, r biased low), not its size: the synthetic implied r is −0.0074 and +0.0056, against a SPY median of −0.0138 over the 13 expiries with T ≥ 0.1 (median implied q −0.0469, median carry r − q 0.0350, a plausible carry with an implausible split), and the SPY fit has DF > 1 at T = 0.77 where the synthetic one does not. Stale quotes, discrete dividends and borrow costs may also move the fit; the experiment isolates the American premium and does not test the others. Because F is well recovered, the log-moneyness ln(K/F) is reliable; the DF bias instead scales every European price by 1 + ε and so moves the at-the-money implied vol by a relative ε (next paragraph). In the synthetic American chain the fitted DF is 1.3% too large at T = 0.2685 and 2.7% too large at T = 0.7671, so the at-the-money implied vol would be off by about 1.3% and 2.7% of its level.

**What a DF error costs.** Since C = DF·[F N(d₁) − K N(d₂)] and d₁, d₂ depend on F, K, σ and T only, an error in DF multiplies every price by the same factor. At the money C = DF·F·(2N(w/2) − 1), whose elasticity
in σ is w φ(w/2)/(2N(w/2) − 1) = 1 − w²/12 + …, so a relative error ε in DF is a relative error of about ε in the at-the-money implied vol: a 0.3% DF error moves 0.2000 to 0.2006.

**Robustness.** A few stale quotes get through the cleaning, and a single wrong point near the money tilts the line. Before the final fit, points whose
residual exceeds 4 robust standard deviations (1.4826 × the median absolute deviation, floored at 10⁻⁶ dollars) are dropped and the line is refitted, until nothing more is dropped. For the 2027-06-30
expiry, plain least squares on the 20 nearest strikes returns DF = 0.8328 and F = 721.36, which is inconsistent with the neighbouring expiries; the trimmed fit returns DF = 0.9974 and F = 718.72.
Plain least squares (`trim=False`) is available; on exact synthetic data both recover F and DF to 10⁻⁶ (unit tests).

## 3. The smile and the term structure

**Out of the money only.** For each expiry the smile uses puts with K < F and calls with K ≥ F, priced from the implied (F, DF), and the European implied volatility of note 06.
There are three reasons.

1. *For a European option the call and the put at one strike have the same implied volatility* (note 06, notation and section 2: parity contains no σ, and the vegas are equal), so using both sides of a strike adds nothing; one has to choose.
2. *The in-the-money quote is the out-of-the-money quote plus an intrinsic value:* C = DF (F − K) + P. The intrinsic part carries no volatility information, but it carries the quote's noise (and, for an American option, the early-exercise premium).
3. *The American premium is concentrated in the money* (section 5: for puts the American implied vol is below the European one by 8.18 vol points at ln(K/F) = +0.2 and by 0.07 at −0.2). Out-of-the-money quotes are therefore almost European.

There are 2859 out-of-the-money quotes; essentially all of them have a European IV (a quote whose status is not `Ok`, for instance one beyond the conditioning bound of note 06, section 5, gets NaN; the notebook allows up to 5% of them).

**Shape.** The notebook plots the smile for six expiries against ln(K/F) (`figures/07-smile-term-structure.png`). The implied volatility falls as the strike rises, steeply on the put side and flatter beyond the forward;
the at-the-money volatility (interpolated at ln(K/F) = 0) is 0.2171 at T = 0.0192 and then 0.1884 to 0.1954 for all expiries with T ≥ 0.1, so the term structure of the at-the-money vol is almost flat.
The slope of a line fitted on |ln(K/F)| < 0.1 is −0.725 at T = 0.0767 and −0.3235 at T = 0.7671, decreasing in magnitude with every plotted expiry. Empirically the product slope × √T is nearly constant: between −0.2939 and −0.2631 for the expiries beyond T = 0.19.
(This 1/√T scaling is an observation of this snapshot, not a derived property.) A negative slope is the equity skew: out-of-the-money puts, the cost of insuring against a crash, are priced with more volatility than out-of-the-money calls.

## 4. What the skew says about the distribution

**Breeden–Litzenberger.** For a call, C(K) = DF·E_Q[(S_T − K)⁺] with Q the risk-neutral measure. Differentiating under the expectation, ∂C/∂K = −DF·Q(S_T > K) and ∂²C/∂K² = DF·f(K), with f the Q-density of S_T. So
the density is e^{rT} ∂²C/∂K² and the cumulative probability is Q(S_T < K) = e^{rT} ∂P/∂K (use P = C − DF(F − K)). For flat Black–Scholes these are the lognormal law, checked numerically at S = 100, r = 4%, q = 1.3%, T = 0.5, σ = 0.2 with K = 80, 95, 112, 130.

**The skew term.** If the volatility depends on the strike, P(K) = P_BS(K, σ(K)) and the chain rule adds a vega term:

  Q(S_T < K) = N(−d₂) + e^{rT}·vega(K)·σ′(K),   vega = S e^{−qT} φ(d₁) √T > 0.

With σ′ < 0 the cumulative probability is lowered below N(−d₂): probability is moved from the bulk below K to the right of it. The identity is checked against a difference quotient for the skew σ(K) = 0.2 − 0.002 (K − 100) at K = 90 and 110.

**The SPY density.** Fitting a quadratic in ln(K/F) to the 49 quotes with ln(K/F) in (−0.25, 0.12) at the expiry T = 0.3452 and applying the formulas by finite differences gives a positive density on that range. Comparison with the lognormal density with the same at-the-money vol (0.1910):

| Q(S_T < F e^{m}) | m = −0.20 | −0.15 | −0.10 | +0.05 |
|---|---|---|---|---|
| from the smile | 0.0719 | 0.1077 | 0.1659 | 0.6162 |
| lognormal, flat ATM vol | 0.0424 | 0.1004 | 0.2021 | 0.6918 |

The smile puts more probability in the far left tail (0.0719 against 0.0424 below F e^{−0.20}) and less in the middle region, and the mode of the density of ln S_T moves from ln(K/F) = −0.006 (lognormal) to 0.062. A long left tail with a mode above the forward is a
negatively skewed distribution; the price of insurance against a large fall is what a crash premium means. The two Breeden–Litzenberger formulas agree on the data: the integral of the density over ln(K/F) ∈ [−0.15, −0.10] equals the difference of the cumulative probabilities to 3·10⁻³ (the difference quotient and the second difference have different step sizes).
The fit is a smooth stand-in for the quotes; it is not guaranteed free of butterfly arbitrage outside the range of the data, which is why it is evaluated only inside.

## 5. European versus American implied volatility

SPY options are American, and the solver of note 06 can read a quote as American (Brent on the lattice of note 03, with the parity-implied r and q) or as European. The difference of the two implied vols is the error made by treating an American quote as European.

**Model.** The early-exercise premium of a put is concentrated in the money (it is the value of being able to collect the strike early, and it vanishes as the option goes far out of the money; note 03, section 7). Pricing American options on the CRR tree (N = 500, averaging of N and N+1)
at σ = 0.2, S = 100, r = 4%, q = 1.3%, T = 0.5, at strikes K = F e^{m}, and reading the prices as European, gives

| m = ln(K/F) | −0.2 | −0.1 | 0 | +0.1 | +0.2 |
|---|---|---|---|---|---|
| put, σ_Am − σ_Eu | −0.0007 | −0.0017 | −0.0053 | −0.0203 | −0.0818 |

The gap is negative everywhere: the American vol is lower, because an American price is higher than the European price at the same vol. (The put premium itself is 1.2527 at m = +0.2 and 0.0062 at m = −0.2.) The American call gap is below 10⁻⁴ at all five strikes here, because q < r gives no incentive to exercise calls early. The ratio of the gaps at m = +0.2 and −0.2 exceeds 100 in magnitude.

**SPY.** Each out-of-the-money quote of six expiries is read both ways, with the implied (r, q) of its expiry; the American IV uses N = 500 and is computed only for these expiries (the tree search is the expensive step).
Near the money the American implied vol of a put is below the European one (an American price is higher, so a given price corresponds to a lower volatility). With the implied rates the most negative gap σ_Am − σ_Eu is −0.0069 (0.69 vol points) at ln(K/F) = −0.0062, the nearest-the-money put of the longest plotted expiry, and calls differ by at most 0.0002.
The gap is largest for the puts nearest the forward and decays into the wings, and its largest magnitude per expiry grows with T (0.0011 at T = 0.0767 to 0.0069 at T = 0.7671).

**Premium versus lattice error.** At T = 0.7671 the implied rates are r = −0.0056 and q = −0.0406: the carry r − q is positive, so a put has an incentive to be exercised early, and the early-exercise premium (American minus European on the same tree at the European IV) reaches 1.6984, a hundred times the lattice error of the European tree price against Black–Scholes (at most 0.0119).
So the gap is an exercise effect and not a discretisation artefact. **Circularity.** The (r, q) used for the American IV come from a parity regression that the American premium itself biases (section 2), so the American-minus-European gap is not an independent measurement. Its sensitivity to r is therefore reported. Holding the parity-implied F of the T = 0.7671 expiry fixed and setting r to 0, 2% and 4% (q adjusting so the forward is unchanged), the most negative gap over the 185 quotes is −0.0072, −0.0084 and −0.0096 respectively, against −0.0069 at the implied r = −0.0056. The claim that rests on this is the range: near the money an American put's implied volatility is 0.7 to 1.0 vol points below its European one for plausible r, growing in magnitude with r as the exercise incentive does.

## 6. What the snapshot cannot say

* All quotes are Friday's close read on a weekend; many are stale. Stale quotes show up as spikes in the smile (visible in the figure) and as the outliers that the robust fit removes.
* SPY pays discrete dividends; the continuous yield q is an average. The parity-implied q absorbs the difference between the two.
* The implied r is poorly determined at short expiries (section 2) and should not be compared with a money-market rate.
* The density of section 4 is derived from a quadratic fit to one expiry and is meant to illustrate what the skew does, not to estimate the distribution.

## Verified in notebook 07

| Note section | Claim | Notebook section |
|---|---|---|
| 1 | asof, spot, 5443 quotes, 21 expiries, T range; cleaning rules hold; cleaning is idempotent | 1 |
| 2 | parity at S = 500, K ≠ F; regression recovers F and DF; Var(b), Var(a) | 2 |
| 2 | implied r and q per expiry; medians; SE(DF), SE(r); relative DF error ≈ relative ATM vol error; trimming | 2 |
| 2 | American premium biases DF towards 1 and r low, F recovered to 0.3% (synthetic American chain) | 2 |
| 3 | six smiles; 2859 quotes; ATM IV values; skew slopes and the slope × √T band | 3 |
| 4 | ∂C/∂K and ∂²C/∂K² against the lognormal law; the skew term; tail probabilities, mode, consistency of the two formulas | 4 |
| 5 | American premium and IV gap by moneyness; measured gap on SPY; sensitivity of the gap to r; premium against lattice error | 5 |

Figures: `figures/07-parity-regression.png`, `figures/07-smile-term-structure.png`, `figures/07-density.png`, `figures/07-iv-gap.png`.
