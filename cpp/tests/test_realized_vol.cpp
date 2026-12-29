#include <doctest/doctest.h>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "optlib/realized_vol.hpp"
#include "optlib/rng.hpp"

using namespace optlib;

namespace {

const RVEstimator kAll[] = {RVEstimator::CloseToClose, RVEstimator::Parkinson, RVEstimator::GarmanKlass,
                            RVEstimator::RogersSatchell, RVEstimator::YangZhang};

std::vector<OHLC> three_bars() {
  return {{100.0, 102.0, 99.0, 101.0}, {101.0, 103.0, 100.0, 102.0}, {102.5, 104.0, 101.0, 103.0}};
}

// GBM bars observed at n_sub points each (plus the open), consecutive (each opens at the previous close).
std::vector<OHLC> gbm_bars(std::size_t n, std::size_t n_sub, double sigma_per_bar, std::uint64_t seed) {
  NormalRng rng(seed);
  const double sd = sigma_per_bar / std::sqrt(static_cast<double>(n_sub));
  const double drift = -0.5 * sd * sd;
  std::vector<OHLC> bars;
  double x = std::log(100.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double open = x;
    double hi = x, lo = x;
    for (std::size_t k = 0; k < n_sub; ++k) {
      x += drift + sd * rng.next();
      hi = std::max(hi, x);
      lo = std::min(lo, x);
    }
    bars.push_back({std::exp(open), std::exp(hi), std::exp(lo), std::exp(x)});
  }
  return bars;
}

}  // namespace

TEST_CASE("realized_variance: values computed by hand on three bars") {
  // Reference values from the formulas in realized_vol.hpp, evaluated independently in Python.
  const auto bars = three_bars();
  CHECK(realized_variance(bars, RVEstimator::CloseToClose) == doctest::Approx(4.619671154837499e-09).epsilon(1e-9));
  CHECK(realized_variance(bars, RVEstimator::Parkinson) == doctest::Approx(3.1519009145213376e-04).epsilon(1e-12));
  CHECK(realized_variance(bars, RVEstimator::GarmanKlass) == doctest::Approx(4.086493306683755e-04).epsilon(1e-12));
  CHECK(realized_variance(bars, RVEstimator::RogersSatchell) ==
        doctest::Approx(4.046346552674933e-04).epsilon(1e-12));
  CHECK(realized_variance(bars, RVEstimator::YangZhang) == doctest::Approx(3.89791185837064e-04).epsilon(1e-12));
}

TEST_CASE("realized_vol annualizes the variance per bar") {
  const auto bars = three_bars();
  for (RVEstimator e : kAll)
    CHECK(realized_vol(bars, e, 252.0) == doctest::Approx(std::sqrt(realized_variance(bars, e) * 252.0)));
}

TEST_CASE("every estimator is unchanged when all prices are scaled") {
  auto scaled = three_bars();
  for (OHLC& b : scaled) b = {3.7 * b.open, 3.7 * b.high, 3.7 * b.low, 3.7 * b.close};
  for (RVEstimator e : kAll)
    CHECK(realized_variance(scaled, e) == doctest::Approx(realized_variance(three_bars(), e)).epsilon(1e-10));
}

TEST_CASE("pure drift: Rogers-Satchell is exactly zero, Parkinson and Garman-Klass are not") {
  // Each bar rises 1% in a straight line: no volatility at all, only drift.
  std::vector<OHLC> bars;
  double p = 100.0;
  for (int i = 0; i < 10; ++i) {
    bars.push_back({p, p * 1.01, p, p * 1.01});
    p *= 1.01;
  }
  const double c = std::log(1.01);
  CHECK(realized_variance(bars, RVEstimator::RogersSatchell) == doctest::Approx(0.0).scale(1e-12));
  CHECK(realized_variance(bars, RVEstimator::CloseToClose) == doctest::Approx(0.0).scale(1e-12));
  CHECK(realized_variance(bars, RVEstimator::YangZhang) == doctest::Approx(0.0).scale(1e-12));
  CHECK(realized_variance(bars, RVEstimator::Parkinson) == doctest::Approx(c * c / (4 * std::numbers::ln2)));
  CHECK(realized_variance(bars, RVEstimator::GarmanKlass) ==
        doctest::Approx((0.5 - (2 * std::numbers::ln2 - 1)) * c * c));
}

TEST_CASE("overnight gaps only: range estimators see nothing, Yang-Zhang equals close-to-close") {
  // Flat bars (open = high = low = close) separated by gaps.
  const double prices[] = {100.0, 101.0, 99.5, 100.2, 102.0, 101.1};
  std::vector<OHLC> bars;
  for (double p : prices) bars.push_back({p, p, p, p});
  CHECK(realized_variance(bars, RVEstimator::Parkinson) == 0.0);
  CHECK(realized_variance(bars, RVEstimator::GarmanKlass) == 0.0);
  CHECK(realized_variance(bars, RVEstimator::RogersSatchell) == 0.0);
  CHECK(realized_variance(bars, RVEstimator::CloseToClose) > 0.0);
  CHECK(realized_variance(bars, RVEstimator::YangZhang) ==
        doctest::Approx(realized_variance(bars, RVEstimator::CloseToClose)).epsilon(1e-12));
}

TEST_CASE("GBM bars: every estimator is close to the true variance, range estimators slightly low") {
  // 2000 bars of 2000 steps, 1% volatility per bar. The range estimators are biased low because the
  // path is only seen at the steps (the true high and low are missed): about 3% here, shrinking like
  // 1/sqrt(steps). Their standard error is about 1.5%; close-to-close's is about 3%.
  const double sigma = 0.01;
  const auto bars = gbm_bars(2000, 2000, sigma, 20261229);
  const double truth = sigma * sigma;
  for (RVEstimator e : kAll) {
    const double rel = realized_variance(bars, e) / truth - 1.0;
    CAPTURE(static_cast<int>(e));
    CAPTURE(rel);
    CHECK(std::abs(rel) < 0.10);
  }
  for (RVEstimator e : {RVEstimator::Parkinson, RVEstimator::GarmanKlass, RVEstimator::RogersSatchell})
    CHECK(realized_variance(bars, e) < truth);
}

TEST_CASE("invalid bars are rejected") {
  using V = std::vector<OHLC>;
  CHECK_THROWS_AS(realized_variance(V{}, RVEstimator::Parkinson), std::invalid_argument);
  CHECK_THROWS_AS(realized_variance(V{{1, 1, 1, 1}, {1, 1, 1, 1}}, RVEstimator::CloseToClose), std::invalid_argument);
  CHECK_THROWS_AS(realized_variance(V{{1, 1, 1, 1}, {1, 1, 1, 1}}, RVEstimator::YangZhang), std::invalid_argument);
  CHECK_NOTHROW(realized_variance(V{{1, 1, 1, 1}}, RVEstimator::GarmanKlass));
  CHECK_THROWS_AS(realized_variance(V{{100, 99, 98, 100}}, RVEstimator::Parkinson), std::invalid_argument);   // high < open
  CHECK_THROWS_AS(realized_variance(V{{100, 102, 101, 100}}, RVEstimator::Parkinson), std::invalid_argument);  // low > close
  CHECK_THROWS_AS(realized_variance(V{{0, 1, 0, 1}}, RVEstimator::Parkinson), std::invalid_argument);
  CHECK_THROWS_AS(realized_variance(V{{NAN, 1, 1, 1}}, RVEstimator::Parkinson), std::invalid_argument);
  CHECK_THROWS_AS(realized_vol(three_bars(), RVEstimator::Parkinson, 0.0), std::invalid_argument);
}
