#pragma once
#include <span>

namespace optlib {

// One bar of prices (any period: a minute, a day). All four must be positive, with
// low <= min(open, close) and high >= max(open, close).
struct OHLC {
  double open;
  double high;
  double low;
  double close;
};

// Estimators of the variance of log returns from bars (docs/theory/09-realized-vol.md).
//  CloseToClose   : sample variance of ln(C_i / C_{i-1}) (mean removed); n-1 returns from n bars.
//  Parkinson      : mean of ln(H/L)^2 / (4 ln 2). Uses the range only.
//  GarmanKlass    : mean of 1/2 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2.
//  RogersSatchell : mean of ln(H/C) ln(H/O) + ln(L/C) ln(L/O). Unbiased under any constant drift.
//  YangZhang      : V_open + k V_close + (1 - k) V_RS over bars 2..n, with V_open the sample variance of
//                   ln(O_i / C_{i-1}) (the gap since the previous close), V_close that of ln(C_i / O_i),
//                   V_RS the Rogers-Satchell mean and k = 0.34 / (1.34 + (m + 1) / (m - 1)), m = n - 1.
// The range-based ones (Parkinson, GarmanKlass, RogersSatchell) see only what happens inside each bar,
// not the gap between a close and the next open; CloseToClose and YangZhang include it.
enum class RVEstimator { CloseToClose, Parkinson, GarmanKlass, RogersSatchell, YangZhang };

// Variance of log returns per bar.
// Throws std::invalid_argument for a non-finite or non-positive price, a bar whose high/low do not bound
// its open and close, or too few bars: 3 for CloseToClose and YangZhang (they need two returns and remove
// the mean), 1 for the others.
double realized_variance(std::span<const OHLC> bars, RVEstimator estimator);

// Annualized volatility: sqrt(realized_variance * periods_per_year), with periods_per_year the number
// of bars in a year (252 for daily bars, 252 * 390 for 1-minute bars of a US session).
// Throws std::invalid_argument as realized_variance, or for periods_per_year <= 0.
double realized_vol(std::span<const OHLC> bars, RVEstimator estimator, double periods_per_year);

}  // namespace optlib
