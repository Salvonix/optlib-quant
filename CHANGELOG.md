# Changelog

## v0.2.0 (2026-12-29)

- **Realized volatility from OHLC bars**: close-to-close, Parkinson, Garman-Klass, Rogers-Satchell and Yang-Zhang
  (`optlib.realized_variance`, `optlib.realized_vol`, `optlib.RVEstimator`; C++ `optlib/realized_vol.hpp`), with
  [note 09](docs/theory/09-realized-vol.md) and [notebook 09](notebooks/09-realized-vol.ipynb): efficiency, the bias
  from discrete observation, drift and overnight gaps.
- CI on Linux and Windows: C++ tests (also under AddressSanitizer and UBSan), pytest on Python 3.11 and 3.13, and
  every notebook. Notebook checks that depended on one platform's floating-point rounding now assert bands, with the
  values measured on each platform in the notes.

## v0.1.1

- Export the CMake target `optlib::optlib`; doctest 2.4.12 for CMake 4.

## v0.1.0

- Black-Scholes, Monte Carlo, CRR binomial tree, Crank-Nicolson finite differences, Greeks by bumping, implied
  volatility, the SPY smile and delta-hedging P&L, each with a theory note and an asserting notebook.
