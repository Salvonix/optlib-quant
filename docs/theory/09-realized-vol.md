# 09. Realized volatility from bars: five estimators, their biases and their efficiency

How volatile was a stock over the last n bars? The textbook answer uses closes only. A bar also records its open, high and low, and the
range from low to high carries much more information about volatility than one close-to-close return: the same accuracy needs several
times fewer bars. This note defines five estimators, states their exact properties, derives the efficiency of the simplest range
estimator, and explains three ways the range estimators go wrong in practice: discrete observation, drift, and overnight gaps. Each claim
is checked in [notebook 09](../../notebooks/09-realized-vol.ipynb) (map in the last section). The code is
`cpp/include/optlib/realized_vol.hpp`, exposed in Python as `optlib.realized_variance`, `optlib.realized_vol` and `optlib.RVEstimator`.

Notation, for bar i: Oᵢ, Hᵢ, Lᵢ, Cᵢ its open, high, low, close; o = ln(Oᵢ/Cᵢ₋₁) the gap since the previous close; u = ln(H/O),
d = ln(L/O), c = ln(C/O) the high, low and close relative to the open (so u ≥ max(0, c) and d ≤ min(0, c)). The model is a geometric
Brownian motion with volatility σ per bar (σ² per bar is what every estimator targets) and drift μ per bar.

## 1. The five estimators

| Estimator | Variance per bar | Bars needed |
|---|---|---|
| Close-to-close | sample variance of ln(Cᵢ/Cᵢ₋₁), mean removed | 3 |
| Parkinson (1980) | (1/n) Σ (ln H/L)² / (4 ln 2) | 1 |
| Garman–Klass (1980) | (1/n) Σ [½ (ln H/L)² − (2 ln 2 − 1) c²] | 1 |
| Rogers–Satchell (1991) | (1/n) Σ [u(u − c) + d(d − c)] | 1 |
| Yang–Zhang (2000) | V_o + k V_c + (1 − k) V_RS over bars 2..n | 3 |

Yang–Zhang combines the sample variance of the gaps V_o, the sample variance of the open-to-close returns V_c and the Rogers–Satchell
mean V_RS, with k = 0.34 / (1.34 + (m + 1)/(m − 1)) and m = n − 1 the number of bars that have a previous close; Yang and Zhang chose
k to minimize the variance of the estimate. The annualized volatility is √(variance per bar × bars per year): 252 for daily bars,
252 × 390 for 1-minute bars of a US session.

All five are non-negative: for Garman–Klass, (ln H/L)² ≥ c², so each term is at least (½ − 0.386) c² ≥ 0; for Rogers–Satchell, u ≥ c
and d ≤ c make both products non-negative. All five are unchanged when every price is multiplied by the same factor, because they use
only ratios of prices.

## 2. Why the range helps: Parkinson's efficiency

For a driftless Brownian motion with variance σ² over the bar, the range R = ln(H/L) has moments E[R²] = 4 ln 2 · σ² and
E[R⁴] = 9ζ(3) σ⁴ (Feller 1951), with ζ(3) ≈ 1.2021. So R²/(4 ln 2) is unbiased for σ², with variance

  Var(R² / 4 ln 2) = (9ζ(3) − 16 ln² 2) / (16 ln² 2) · σ⁴ ≈ 0.407 σ⁴.

One squared close-to-close return r² has variance 2σ⁴. The ratio, the **efficiency** of Parkinson against close-to-close, is
2 / 0.407 ≈ **4.91**: one bar's range is worth about five close-to-close returns. Garman and Klass add the open-to-close return with
the weight that minimizes the variance, which gives about 7.4. Rogers–Satchell gives up some efficiency (about 6) in exchange for no
drift bias (section 4). These are continuous-monitoring values; measured ones differ a little (section 3).

## 3. Discrete observation: the range estimators are biased low

The high and low of a bar are the extremes of the prices actually traded. If the path is seen at m points in the bar, the observed
range is shorter than the true one: the maximum of a random walk observed at m steps falls short of the continuous maximum by about
0.5826 σ/√m (Broadie, Glasserman and Kou 1997). The range estimators are therefore **biased low**, by an amount that shrinks like
**1/√m**. Close-to-close uses no extremes and is unbiased whatever m is.

Measured on bars with 1% volatility per bar (400 samples of 50 bars):

| Steps per bar m | 10 | 30 | 100 | 300 | 1 000 |
|---|---|---|---|---|---|
| Parkinson | −33% | −22% | −12% | −7% | −4% |
| Garman–Klass, Rogers–Satchell | −46 to −48% | −30% | −17% | −9 to −10% | −6% |
| Close-to-close | within ±1% | | | | |

The fitted slope of log |bias| against log m is −0.47 for all three range estimators (theory −½). In practice m is the number of trades
in a bar. A liquid stock trades thousands of times in a day, so daily ranges from an exchange are nearly continuous. A daily range rebuilt
from 390 one-minute bars is also fine, because each minute's high and low are themselves the extremes of many trades. A range taken
from closes sampled every minute would be biased by roughly 7–10%.

Discreteness also lowers the variance of the range estimates, so measured efficiencies are slightly higher than the continuous ones:
with 1 000 steps per bar, Parkinson **5.2** (theory 4.91), Garman–Klass **8.0**, Rogers–Satchell **6.3**, Yang–Zhang **7.3**. The
ranking Garman–Klass > Rogers–Satchell > Parkinson > 1 holds.

## 4. Drift: Parkinson and Garman–Klass mistake a trend for volatility

A straight line from 100 to 101 in one bar has no volatility at all. Its range is 1%, so Parkinson reports a variance of
ln(1.01)²/(4 ln 2) and Garman–Klass (½ − 0.386)·ln(1.01)²: both mistake the trend for noise. Rogers–Satchell reports exactly 0, because
u = c and d = 0 for a bar that only rises (and symmetrically for one that only falls). Rogers and Satchell show it is unbiased under any
constant drift, not only on straight lines. Close-to-close removes the sample mean, so a constant drift does not affect it either.

With a drift of 1% per bar, the size of the volatility per bar (a strongly trending day seen minute by minute), the measured means rise
by **+39%** (Parkinson) and **+14%** (Garman–Klass), while Rogers–Satchell, close-to-close and Yang–Zhang change by less than 1%.

## 5. Overnight gaps: only close-to-close and Yang–Zhang see them

The range estimators look inside each bar only. The move between one bar's close and the next bar's open (overnight for daily bars) is
invisible to them. With gaps whose variance is a quarter of the intraday variance, the total variance per period is 1.25 σ², and the
range estimators measure about 0.8 of it (0.76 measured, the rest being the discreteness bias of section 3). Close-to-close and
Yang–Zhang include the gap: measured 1.00 and 0.96 of the total. Yang–Zhang does so with much less noise: its efficiency against
close-to-close is **7.5** here, because it measures the gap and the intraday part separately and uses the range for the latter.

A flat bar (open = high = low = close) separated by gaps makes the point exactly: every range estimator gives 0, and Yang–Zhang equals
close-to-close.

## 6. Which one to use

* Daily bars with overnight gaps: **Yang–Zhang**. It sees the gaps, is drift-independent in its intraday part, and is the most
  efficient of the gap-aware estimators.
* Intraday bars (no gaps within a session) on a trending day: **Rogers–Satchell**, which ignores the trend.
* No trend and no gaps: **Garman–Klass**, the most efficient.
* Comparing implied with realized volatility: annualize both the same way, and remember that the range estimators measure only the
  trading hours of each bar.

## Verified in notebook 09

[`notebooks/09-realized-vol.ipynb`](../../notebooks/09-realized-vol.ipynb) checks, with executed output (every figure is printed
before it is checked):

| Claim | Section | Check in notebook |
|---|---|---|
| The bindings implement the formulas | 1 | five estimators against numpy on 60 random bars, relative difference below 10⁻¹² |
| Pure drift, gaps only, scale invariance | 1, 4, 5 | exact: Rogers–Satchell, close-to-close, Yang–Zhang below 10⁻¹⁵ on a straight line; Parkinson and Garman–Klass equal their formulas to 10⁻¹²; range estimators 0 and Yang–Zhang = close-to-close on flat bars; scaling by 7 changes nothing (10⁻¹⁰) |
| Close-to-close is unbiased at any m; range estimators biased low, shrinking like 1/√m | 3 | close-to-close within 4 standard errors at every m; range biases negative and shrinking; log-log slope in (−0.6, −0.4), measured −0.47; below 6% at m = 1 000 (`figures/09-discretization.png`) |
| Parkinson's efficiency is 4.91; the measured ranking | 2, 3 | formula to 0.005; measured in bands: Parkinson (4.3, 6.0), Garman–Klass (6.0, 9.5), Rogers–Satchell (5.0, 8.5), Yang–Zhang (5.0, 9.5); GK > RS > P > 1 |
| Drift biases Parkinson and Garman–Klass up, not Rogers–Satchell | 4 | ratios with/without drift: Parkinson > 1.2, Garman–Klass > 1.05, Rogers–Satchell and close-to-close within 0.02 of 1 |
| Gaps are seen only by close-to-close and Yang–Zhang | 5 | range estimators between 0.70 and 0.82 of the total; close-to-close within 0.05 of 1, Yang–Zhang within 0.06; Yang–Zhang efficiency against close-to-close above 1.5 |

The C++ tests (`cpp/tests/test_realized_vol.cpp`) check the same exact properties, hand-computed values on three bars, input errors,
and that all five estimators are within 10% of the true variance on 2 000 bars of 2 000 steps, with the range estimators below it.
