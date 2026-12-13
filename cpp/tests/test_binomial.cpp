#include <doctest/doctest.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "optlib/binomial.hpp"
#include "optlib/black_scholes.hpp"

using namespace optlib;

namespace {
OptionSpec mk(OptionType t, ExerciseStyle s, double K, double T) { return {t, s, K, T}; }
const MarketData kMkt{100.0, 0.05, 0.02, 0.2};
TreeConfig cfg(std::size_t n, TreeSmoothing s = TreeSmoothing::None) {
  TreeConfig c;
  c.n_steps = n;
  c.smoothing = s;
  return c;
}
}  // namespace

// CRR error is O(1/N) with constant ~ S sigma sqrt(T)/... of order 1-10 in these units, so at N=2000
// the raw bound is 5e-3 (measured worst case on the grid ~1.3e-3). AverageNN1 and Richardson cut
// the oscillation / 1/N term: stated bound 1e-3 (measured ~2e-4 and ~3e-4).
TEST_CASE("European tree vs Black-Scholes on the 12-case grid, N = 2000") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0}) {
        const auto sp = mk(t, ExerciseStyle::European, K, T);
        const double bs = bs_price(sp, kMkt).price;
        CAPTURE(K);
        CAPTURE(T);
        CHECK(std::fabs(binomial_price(sp, kMkt, cfg(2000)).price - bs) < 5e-3);
        CHECK(std::fabs(binomial_price(sp, kMkt, cfg(2000, TreeSmoothing::AverageNN1)).price - bs) < 1e-3);
        CHECK(std::fabs(binomial_price(sp, kMkt, cfg(2000, TreeSmoothing::Richardson)).price - bs) < 1e-3);
      }
}

// Lattice delta/gamma are O(1/N) accurate in the same sense as the price; bounds 1e-2 / 1e-3 at
// N = 2000 (measured worst case ~4e-5 / 2e-5). theta = (V_{2,mid}-V_0)/(2dt): the oscillating error
// terms of V_{2,mid} and V_0 are equal (same strike index offset), so the quotient is O(1/N)
// accurate too. What remains is (i) the smooth 1/N error of the price, whose difference between
// maturities T-2dt and T is 2dt de/dT, so it contributes de/dT ~ e/T <= 1.3e-3/0.25 = 5.2e-3 per year
// at the largest price error of the grid, and (ii) the one-sided difference error dt |V_tt| with
// dt = T/2000 (<= 1.3e-4 at T = 0.25 where |V_tt| ~ S sigma phi(0)/(4 T^1.5) ~ 16): about 2e-3. The
// two sum to about 7e-3, so the bound is 1e-2 per year (measured worst ~3e-3).
TEST_CASE("tree delta, gamma, theta close to Black-Scholes; vega and rho NaN") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0}) {
        const auto sp = mk(t, ExerciseStyle::European, K, T);
        const auto bs = bs_price(sp, kMkt).greeks;
        const auto res = binomial_price(sp, kMkt, cfg(2000));
        CAPTURE(K);
        CAPTURE(T);
        CHECK(std::fabs(res.greeks.delta - bs.delta) < 1e-2);
        CHECK(std::fabs(res.greeks.gamma - bs.gamma) < 1e-3);
        CHECK(std::fabs(res.greeks.theta - bs.theta) < 1e-2);
        CHECK(std::isnan(res.greeks.vega));
        CHECK(std::isnan(res.greeks.rho));
        CHECK(res.std_error == 0.0);
      }
}

// Boundary cases of early exercise. With q = 0 an American call is never exercised early, and with
// r = 0 (q >= 0) neither is a put: the tree's continuation value dominates intrinsic by
// conditional Jensen, so max(cont, intrinsic) = cont and both trees agree to rounding (1e-12).
TEST_CASE("American call with q = 0 and American put with r = 0 equal the European tree") {
  for (double K : {80.0, 100.0, 125.0})
    for (double T : {0.25, 2.0}) {
      const MarketData mc{100.0, 0.05, 0.0, 0.2};
      const MarketData mp{100.0, 0.0, 0.02, 0.2};
      const auto ac = mk(OptionType::Call, ExerciseStyle::American, K, T);
      const auto ec = mk(OptionType::Call, ExerciseStyle::European, K, T);
      const auto ap = mk(OptionType::Put, ExerciseStyle::American, K, T);
      const auto ep = mk(OptionType::Put, ExerciseStyle::European, K, T);
      CAPTURE(K);
      CAPTURE(T);
      CHECK(std::fabs(binomial_price(ac, mc, cfg(300)).price - binomial_price(ec, mc, cfg(300)).price) < 1e-12);
      CHECK(std::fabs(binomial_price(ap, mp, cfg(300)).price - binomial_price(ep, mp, cfg(300)).price) < 1e-12);
    }
}

// An extra right can only add value, and the tree maximizes over it node by node: exact (to
// rounding) inequality, so the tolerance is 1e-12.
TEST_CASE("American >= European on the grid") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0}) {
        const double am = binomial_price(mk(t, ExerciseStyle::American, K, T), kMkt, cfg(400)).price;
        const double eu = binomial_price(mk(t, ExerciseStyle::European, K, T), kMkt, cfg(400)).price;
        CAPTURE(K);
        CAPTURE(T);
        CHECK(am >= eu - 1e-12);
      }
  // and strictly larger where early exercise matters: deep ITM put with r > 0.
  const auto sp = mk(OptionType::Put, ExerciseStyle::American, 125.0, 2.0);
  CHECK(binomial_price(sp, kMkt, cfg(400)).price >
        binomial_price(mk(OptionType::Put, ExerciseStyle::European, 125.0, 2.0), kMkt, cfg(400)).price + 0.1);
}

TEST_CASE("American put exercise boundary is non-decreasing in t and below K") {
  const auto sp = mk(OptionType::Put, ExerciseStyle::American, 100.0, 1.0);
  const auto b = exercise_boundary(sp, kMkt, 500);
  REQUIRE(b.size() > 100);
  for (std::size_t i = 0; i < b.size(); ++i) {
    CHECK(b[i].second < 100.0);
    CHECK(b[i].second > 0.0);
    if (i > 0) {
      CHECK(b[i].first > b[i - 1].first);
      CHECK(b[i].second >= b[i - 1].second);
    }
  }
  CHECK(b.back().second > 95.0);  // boundary approaches K as t -> T
}

TEST_CASE("American call with q > 0 has a boundary above K, non-increasing in t") {
  const auto sp = mk(OptionType::Call, ExerciseStyle::American, 100.0, 1.0);
  const MarketData m{100.0, 0.02, 0.06, 0.2};
  const auto b = exercise_boundary(sp, m, 500);
  REQUIRE(b.size() > 50);
  for (std::size_t i = 0; i < b.size(); ++i) {
    CHECK(b[i].second > 100.0);
    if (i > 0) CHECK(b[i].second <= b[i - 1].second);
  }
}

TEST_CASE("exercise_boundary is empty when early exercise is never optimal, throws for European") {
  const MarketData m{100.0, 0.05, 0.0, 0.2};
  CHECK(exercise_boundary(mk(OptionType::Call, ExerciseStyle::American, 100.0, 1.0), m, 200).empty());
  CHECK_THROWS_AS(exercise_boundary(mk(OptionType::Put, ExerciseStyle::European, 100.0, 1.0), kMkt, 200),
                  std::invalid_argument);
  CHECK_THROWS_AS(exercise_boundary(mk(OptionType::Put, ExerciseStyle::American, 100.0, 1.0), kMkt, 0),
                  std::invalid_argument);
}

TEST_CASE("invalid tree configurations throw std::invalid_argument") {
  const auto sp = mk(OptionType::Call, ExerciseStyle::European, 100.0, 1.0);
  CHECK_THROWS_AS(binomial_price(sp, kMkt, cfg(0)), std::invalid_argument);
  CHECK_THROWS_AS(binomial_price(mk(OptionType::Call, ExerciseStyle::European, 100.0, 0.0), kMkt, cfg(10)),
                  std::invalid_argument);
  // sigma tiny, N small, large r: (r-q) dt >> sigma sqrt(dt), so p > 1.
  const MarketData bad{100.0, 0.5, 0.0, 0.01};
  try {
    binomial_price(sp, bad, cfg(10));
    FAIL("expected std::invalid_argument");
  } catch (const std::invalid_argument& e) {
    CHECK(std::string(e.what()).find("probability") != std::string::npos);
  }
  // also for the smoothing variants
  CHECK_THROWS_AS(binomial_price(sp, bad, cfg(10, TreeSmoothing::Richardson)), std::invalid_argument);
}

// Hand-computable check: one step. u = e^{s}, d = 1/u, p = (e^{(r-q)dt} - d)/(u-d), price =
// e^{-r dt}(p V_u + (1-p) V_d).
TEST_CASE("one-step tree equals the hand formula") {
  const auto sp = mk(OptionType::Call, ExerciseStyle::European, 100.0, 1.0);
  const double u = std::exp(0.2), d = 1.0 / u;
  const double p = (std::exp(0.03) - d) / (u - d);
  const double expect = std::exp(-0.05) * (p * (100.0 * u - 100.0));  // V_d = 0 since 100 d < 100
  CHECK(binomial_price(sp, kMkt, cfg(1)).price == doctest::Approx(expect).epsilon(1e-12));
}
