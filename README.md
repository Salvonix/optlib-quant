# optlib

[![CI](https://github.com/Salvonix/optlib-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/Salvonix/optlib-quant/actions/workflows/ci.yml)

A C++ options-pricing library with Python bindings (pybind11). It prices European and American options
by Black-Scholes, Monte Carlo, a CRR binomial tree and a Crank-Nicolson finite-difference grid, computes the
Greeks analytically and by bump-and-reprice, inverts prices to implied volatility, and estimates realized volatility from OHLC bars
(close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang). The emphasis is on
the mathematics: each result is derived in a theory note (`docs/theory/`) and then confirmed numerically in a
notebook that asserts the claims, including the convergence rates, the error constants and the failure modes of each method.
The notebooks run on a committed snapshot of the SPY option chain, so the real-data figures are reproducible offline.

## Headline: delta-hedging P&L is realized versus implied volatility

![Distribution of delta-hedged P&L for a short call, hedged at the implied and at the realized volatility](figures/08-headline.png)

A call is sold at an implied volatility of 20% and delta-hedged daily; the stock then realizes 15%, 20% or 25%. The mean discounted P&L is
+1.41, 0.00 and -1.42, which matches the gamma-weighted formula 1/2 * integral of e^{-rt} Gamma S^2 (sigma_i^2 - sigma_r^2) dt evaluated along the same paths.
Hedging at the realized volatility instead of the implied one locks in the price difference (+1.362 against +1.366 for sigma_r = 0.15,
-1.393 against -1.387 for 0.25) and cuts the standard deviation from 0.53 to 0.23 and from 0.74 to 0.40. The P&L is not a function of realized
volatility alone: two paths with the same realized volatility, both ending at the starting price, end at -1.21 and +1.77, depending on when the variance arrives.
Derivation and checks: [note 08](docs/theory/08-hedging-pnl.md), [notebook 08](notebooks/08-hedging-pnl.ipynb).

## Convergence

![Pricing error of the finite-difference grid against grid size, with a fitted slope of -2](figures/04-convergence.png)

The Crank-Nicolson grid converges at second order (fitted log-log slope -2 within 0.005). The binomial tree converges at first order
with a sawtooth error that the notes derive, and Monte Carlo at order -1/2 with a standard error that is a valid error bar.
See [`figures/03-convergence.png`](figures/03-convergence.png) and [`figures/02-convergence.png`](figures/02-convergence.png).

## Notes and notebooks, in reading order

| # | Topic | What the note derives and the notebook confirms |
|---|---|---|
| 01 | [Black-Scholes](docs/theory/01-black-scholes.md) / [nb](notebooks/01-black-scholes.ipynb) | Replication and risk-neutral valuation; every Greek in closed form; put-call parity; the Greeks satisfy the PDE; the limits as T or sigma goes to 0. |
| 02 | [Monte Carlo](docs/theory/02-monte-carlo.md) / [nb](notebooks/02-monte-carlo.ipynb) | Error falls as n^(-1/2) (slope -1/2 +/- 0.05) and the SE covers ~68% / ~95% at 1 / 2 SE; antithetic factor (1 + rho) and control-variate factor (1 - rho^2); pathwise delta and vega unbiased, pathwise gamma identically zero, likelihood-ratio gamma unbiased. |
| 03 | [Binomial tree](docs/theory/03-binomial.md) / [nb](notebooks/03-binomial.ipynb) | CRR error is O(1/N) with an oscillating term fitted to a Bernoulli polynomial in the lattice offset; averaging and Richardson extrapolation; American exercise boundary; error slope about -1 for every variant. |
| 04 | [Finite differences](docs/theory/04-finite-difference.md) / [nb](notebooks/04-finite-difference.ipynb) | Crank-Nicolson truncation error including the kink term; unconditional stability but no L-stability; Rannacher start-up removes gamma oscillations (5 / 2 / 1 local maxima for 0 / 1 / 2 steps); PSOR for American puts, within 2e-3 of the tree; second-order slope -2. |
| 05 | [Greeks by bumping](docs/theory/05-greeks-and-bumping.md) / [nb](notebooks/05-greeks-and-bumping.ipynb) | Truncation plus roundoff gives the optimal step h* (h*^3 = 3 eps \|V\| / \|f'''\| for the central difference); common random numbers for Monte Carlo; why lattice and grid gamma cannot be bumped at a small step. |
| 06 | [Implied volatility](docs/theory/06-implied-vol.md) / [nb](notebooks/06-implied-vol.ipynb) | Existence and uniqueness; Newton converges monotonically from the sigma* start and diverges from a bad one (vega(0.05) = 3.8e-35); the safeguarded solver; wings where vega is ~0 return a status instead of a wrong value; round trip over a grid of 677 converged cells with worst error below 1e-9 (3.04e-10 with MSVC, 5.2e-10 to 5.8e-10 with GCC). |
| 07 | [The SPY smile](docs/theory/07-spy-smile.md) / [nb](notebooks/07-spy-smile.ipynb) | Forward and discount factor from put-call parity regression on 5443 quotes over 21 expiries; the smile and term structure; the skew as a risk-neutral density; the American-minus-European implied-vol gap (0.7 to 1.0 vol points near the money for puts). |
| 08 | [Delta-hedging P&L](docs/theory/08-hedging-pnl.md) / [nb](notebooks/08-hedging-pnl.ipynb) | P&L equals the gamma-weighted difference of implied and realized variance; hedging at the realized vol; the discrete-hedging error std ~ sqrt(pi/4) sigma vega / sqrt(N); path dependence. |
| 09 | [Realized volatility](docs/theory/09-realized-vol.md) / [nb](notebooks/09-realized-vol.ipynb) | Five estimators from OHLC bars; Parkinson's efficiency 4.91 from the moments of the range, measured 5.2 / 8.0 / 6.3 / 7.3 for Parkinson / Garman-Klass / Rogers-Satchell / Yang-Zhang; range estimators biased low like 1/sqrt(steps per bar) (slope -0.47); drift inflates Parkinson by 39% and Garman-Klass by 14% at 1% per bar while Rogers-Satchell stays within 1%; only close-to-close and Yang-Zhang see overnight gaps. |

## Build and test

Requires a C++ compiler (Visual Studio 2022 or newer), CMake 4 or newer, and Python 3.11 or newer.

C++ library and tests (Windows, Visual Studio generator, which is multi-config):

```
cmake -S . -B build -DOPTLIB_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

To compile C++ from scratch: 

```
Remove-Item build -Recurse -Force
cmake -S . -B build -DOPTLIB_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The C++ test build fetches doctest with CMake FetchContent, so it needs network access the first time it is configured.

On Linux or macOS with a single-config generator, drop `-C Release` and `--config Release` (or pass `-DCMAKE_BUILD_TYPE=Release`).

Python package, tests and notebooks:

```
pip install -e ".[dev]"
pytest -q
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

On Windows with a non-ASCII user path, set `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` and pass `--progress-bar off` to pip.
Each notebook asserts the claims of its note, so a notebook that runs to the end has passed its checks.

The SPY option chain is a committed snapshot (`data/spy_chain_2026-12-11.csv`); notebooks and tests never touch the network.
`python scripts/fetch_spy.py` downloads a fresh chain with yfinance and writes a new dated CSV.

CI (`.github/workflows/ci.yml`) runs on every push and pull request: the C++ tests on Linux (GCC) and Windows (MSVC), again under AddressSanitizer and UBSan, the pytest suite on Python 3.11 and 3.13, and every notebook, so each theory note's claims are re-checked on a second compiler and C library. Where a result depends on floating-point rounding (which refusal a deep in-the-money implied-vol case returns, or the exact worst error over a grid), the notebooks assert the band and the notes give both platforms' values.

## Layout

```
cpp/include/optlib/   public headers: types, math, rng, black_scholes, monte_carlo,
                      binomial, finite_difference, implied_vol, realized_vol
cpp/src/              implementations
cpp/tests/            C++ unit tests (run through ctest)
bindings/module.cpp   pybind11 module
python/optlib/        Python layer: bumps, data, smile, hedging
tests/                pytest suite
notebooks/            one executed notebook per note, outputs committed
docs/theory/          the nine theory notes
figures/              figures produced by the notebooks
data/                 SPY option-chain snapshot
scripts/fetch_spy.py  refreshes the snapshot
```

## Conventions

* r (rate) and q (dividend yield) are continuous; T is in years; sigma is annualized.
* Theta is the derivative of the value with respect to calendar time, per year (T decreases as t advances).
* Vega and rho are per unit (a change of 1.0 in sigma or r), not per 1%.
* A Greek that a method cannot provide is NaN; `std_error` is 0 for deterministic methods.
* Invalid inputs (T <= 0, sigma <= 0, S <= 0, K <= 0) raise `ValueError` in Python.
* Normals come from the library's own generator (mt19937_64 with an inverse-CDF transform), not `std::normal_distribution`, so streams are reproducible across platforms: the uniforms are bit-exact, and the normals are equal to within floating-point rounding (pinned by golden values in the tests).
