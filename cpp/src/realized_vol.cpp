#include "optlib/realized_vol.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace optlib {
namespace {

void check_bars(std::span<const OHLC> bars, std::size_t min_bars, const char* name) {
  if (bars.size() < min_bars)
    throw std::invalid_argument(std::string("realized_variance: ") + name + " needs at least " +
                                std::to_string(min_bars) + " bars");
  for (std::size_t i = 0; i < bars.size(); ++i) {
    const OHLC& b = bars[i];
    const bool finite_positive = std::isfinite(b.open) && std::isfinite(b.high) && std::isfinite(b.low) &&
                                 std::isfinite(b.close) && b.open > 0 && b.high > 0 && b.low > 0 && b.close > 0;
    if (!finite_positive)
      throw std::invalid_argument("realized_variance: bar " + std::to_string(i) + " has a non-positive price");
    if (b.high < std::max(b.open, b.close) || b.low > std::min(b.open, b.close))
      throw std::invalid_argument("realized_variance: bar " + std::to_string(i) +
                                  " has a high/low that does not bound its open and close");
  }
}

// Unbiased sample variance (n - 1 in the denominator).
double sample_variance(const std::vector<double>& x) {
  double mean = 0.0;
  for (double v : x) mean += v;
  mean /= static_cast<double>(x.size());
  double s = 0.0;
  for (double v : x) s += (v - mean) * (v - mean);
  return s / static_cast<double>(x.size() - 1);
}

double rs_term(const OHLC& b) {
  const double u = std::log(b.high / b.open), d = std::log(b.low / b.open), c = std::log(b.close / b.open);
  return u * (u - c) + d * (d - c);
}

}  // namespace

double realized_variance(std::span<const OHLC> bars, RVEstimator estimator) {
  const double ln2 = std::numbers::ln2;
  switch (estimator) {
    case RVEstimator::CloseToClose: {
      check_bars(bars, 3, "CloseToClose");
      std::vector<double> r;
      r.reserve(bars.size() - 1);
      for (std::size_t i = 1; i < bars.size(); ++i) r.push_back(std::log(bars[i].close / bars[i - 1].close));
      return sample_variance(r);
    }
    case RVEstimator::Parkinson: {
      check_bars(bars, 1, "Parkinson");
      double s = 0.0;
      for (const OHLC& b : bars) {
        const double hl = std::log(b.high / b.low);
        s += hl * hl;
      }
      return s / (4.0 * ln2 * static_cast<double>(bars.size()));
    }
    case RVEstimator::GarmanKlass: {
      check_bars(bars, 1, "GarmanKlass");
      double s = 0.0;
      for (const OHLC& b : bars) {
        const double hl = std::log(b.high / b.low), co = std::log(b.close / b.open);
        s += 0.5 * hl * hl - (2.0 * ln2 - 1.0) * co * co;
      }
      return s / static_cast<double>(bars.size());
    }
    case RVEstimator::RogersSatchell: {
      check_bars(bars, 1, "RogersSatchell");
      double s = 0.0;
      for (const OHLC& b : bars) s += rs_term(b);
      return s / static_cast<double>(bars.size());
    }
    case RVEstimator::YangZhang: {
      check_bars(bars, 3, "YangZhang");
      const std::size_t m = bars.size() - 1;  // periods with a previous close
      std::vector<double> gap, body;
      gap.reserve(m);
      body.reserve(m);
      double rs = 0.0;
      for (std::size_t i = 1; i < bars.size(); ++i) {
        gap.push_back(std::log(bars[i].open / bars[i - 1].close));
        body.push_back(std::log(bars[i].close / bars[i].open));
        rs += rs_term(bars[i]);
      }
      const double md = static_cast<double>(m);
      const double k = 0.34 / (1.34 + (md + 1.0) / (md - 1.0));
      return sample_variance(gap) + k * sample_variance(body) + (1.0 - k) * rs / md;
    }
  }
  throw std::invalid_argument("realized_variance: unknown estimator");
}

double realized_vol(std::span<const OHLC> bars, RVEstimator estimator, double periods_per_year) {
  if (!(periods_per_year > 0.0) || !std::isfinite(periods_per_year))
    throw std::invalid_argument("realized_vol: periods_per_year must be positive");
  // A range-based estimate can come out slightly negative only through rounding (GarmanKlass on bars
  // with a tiny range); clamp at zero rather than return NaN.
  return std::sqrt(std::max(0.0, realized_variance(bars, estimator)) * periods_per_year);
}

}  // namespace optlib
