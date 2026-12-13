#include <doctest/doctest.h>

#include <cmath>
#include <stdexcept>

#include "optlib/black_scholes.hpp"
#include "optlib/monte_carlo.hpp"

using namespace optlib;

namespace {
OptionSpec eu(OptionType t, double K, double T) { return {t, ExerciseStyle::European, K, T}; }
const MarketData kMkt{100.0, 0.05, 0.02, 0.2};
}  // namespace

// MC error is Gaussian by the CLT with scale std_error, so 4*SE (a 6e-5 two-sided miss rate per
// case) is the stated tolerance. Seeds are fixed, so the outcome is deterministic.
TEST_CASE("MC price within 4 SE of Black-Scholes, 12 cases, plain and antithetic and CV") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0})
        for (int mode = 0; mode < 3; ++mode) {
          MCConfig cfg;
          cfg.antithetic = mode == 1;
          cfg.control_variate = mode == 2;
          const auto spec = eu(t, K, T);
          const auto mc = mc_price(spec, kMkt, cfg);
          const auto bs = bs_price(spec, kMkt);
          CAPTURE(K);
          CAPTURE(T);
          CAPTURE(mode);
          CHECK(mc.std_error > 0.0);
          CHECK(std::fabs(mc.price - bs.price) < 4.0 * mc.std_error);
        }
}

// Theory: SE = sd/sqrt(N), so quadrupling N halves SE. The SE itself is estimated with relative
// error ~ 1/sqrt(2N) < 0.3%, far inside the [0.45, 0.55] window.
TEST_CASE("MC standard error scales as 1/sqrt(N)") {
  MCConfig a, b;
  a.n_paths = 100000;
  b.n_paths = 400000;
  const auto spec = eu(OptionType::Call, 100, 1);
  const double ratio = mc_price(spec, kMkt, b).std_error / mc_price(spec, kMkt, a).std_error;
  CHECK(ratio > 0.45);
  CHECK(ratio < 0.55);
}

// For an ATM call the payoff is monotone in Z (rho(f(Z), f(-Z)) < 0) and strongly correlated with
// S_T, so both techniques must cut the variance; plain SE is the baseline.
TEST_CASE("antithetic and control variate each reduce SE for an ATM call") {
  const auto spec = eu(OptionType::Call, 100, 1);
  MCConfig plain, anti, cv;
  plain.antithetic = false;
  anti.antithetic = true;
  cv.antithetic = false;
  cv.control_variate = true;
  const double se0 = mc_price(spec, kMkt, plain).std_error;
  CHECK(mc_price(spec, kMkt, anti).std_error < se0);
  CHECK(mc_price(spec, kMkt, cv).std_error < se0);
}

// Delta, vega, gamma are unbiased estimators with their own CLT error bars: 4 SE each.
TEST_CASE("MC Greeks within 4 SE of analytic") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0}) {
        const auto spec = eu(t, K, T);
        MCConfig cfg;
        cfg.n_paths = 200000;
        const auto mc = mc_price(spec, kMkt, cfg);
        const auto se = mc_greeks_se(spec, kMkt, cfg);
        const auto bs = bs_price(spec, kMkt);
        CAPTURE(K);
        CAPTURE(T);
        CHECK(std::fabs(mc.greeks.delta - bs.greeks.delta) < 4.0 * se.delta);
        CHECK(std::fabs(mc.greeks.vega - bs.greeks.vega) < 4.0 * se.vega);
        CHECK(std::fabs(mc.greeks.gamma - bs.greeks.gamma) < 4.0 * se.gamma);
        CHECK(std::isnan(mc.greeks.theta));
        CHECK(std::isnan(mc.greeks.rho));
      }
}

TEST_CASE("MC Greek SEs are positive and use the same sample as mc_price") {
  MCConfig cfg;
  cfg.control_variate = true;
  const auto spec = eu(OptionType::Call, 100, 1);
  const auto se = mc_greeks_se(spec, kMkt, cfg);
  CHECK(se.delta > 0);
  CHECK(se.gamma > 0);
  CHECK(se.vega > 0);
  // Greeks do not depend on the control-variate flag (it is price-only).
  MCConfig cfg2 = cfg;
  cfg2.control_variate = false;
  CHECK(mc_price(spec, kMkt, cfg).greeks.delta == mc_price(spec, kMkt, cfg2).greeks.delta);
}

TEST_CASE("MC is reproducible per seed and differs across seeds") {
  const auto spec = eu(OptionType::Put, 100, 1);
  MCConfig a, b;
  a.seed = 7;
  b.seed = 8;
  CHECK(mc_price(spec, kMkt, a).price == mc_price(spec, kMkt, a).price);
  CHECK(mc_price(spec, kMkt, a).price != mc_price(spec, kMkt, b).price);
}

TEST_CASE("MC input validation") {
  MCConfig odd;
  odd.n_paths = 1001;
  odd.antithetic = true;
  CHECK_THROWS_AS(mc_price(eu(OptionType::Call, 100, 1), kMkt, odd), std::invalid_argument);
  odd.antithetic = false;  // odd counts are fine without antithetic
  CHECK_NOTHROW(mc_price(eu(OptionType::Call, 100, 1), kMkt, odd));
  MCConfig tiny;
  tiny.n_paths = 0;
  CHECK_THROWS_AS(mc_price(eu(OptionType::Call, 100, 1), kMkt, tiny), std::invalid_argument);
  const OptionSpec am{OptionType::Put, ExerciseStyle::American, 100, 1};
  CHECK_THROWS_AS(mc_price(am, kMkt), std::invalid_argument);
  CHECK_THROWS_AS(mc_greeks_se(am, kMkt), std::invalid_argument);
  CHECK_THROWS_AS(mc_price(eu(OptionType::Call, 100, 0), kMkt), std::invalid_argument);
}
