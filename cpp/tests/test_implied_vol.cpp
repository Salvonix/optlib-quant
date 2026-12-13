#include <doctest/doctest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "optlib/binomial.hpp"
#include "optlib/black_scholes.hpp"
#include "optlib/implied_vol.hpp"

using namespace optlib;

namespace {
const double S0 = 100.0, R0 = 0.05, Q0 = 0.02;
OptionSpec eu(OptionType t, double K, double T) { return {t, ExerciseStyle::European, K, T}; }
double bs(const OptionSpec& sp, double sigma) { return bs_price(sp, MarketData{S0, R0, Q0, sigma}).price; }
}  // namespace

// The Black-Scholes price is a smooth strictly increasing function of sigma, so the inversion
// recovers sigma to roughly (price rounding error)/vega ~ 1e-16 S / vega. Where vega > 1e-6 S that
// is below 1e-10, so the stated tolerance 1e-8 holds with margin. Where vega is smaller the price
// no longer pins sigma down to 1e-8; there the contract is only "non-Ok status, or Ok with a
// sigma that reproduces the price".
TEST_CASE("European round trip on the sigma x moneyness x maturity grid") {
  int checked = 0;
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double sg : {0.05, 0.2, 0.6, 1.5})
      for (double km : {0.6, 0.9, 1.0, 1.1, 1.6})
        for (double T : {0.02, 0.5, 3.0}) {
          const auto sp = eu(t, km * S0, T);
          const auto res = bs_price(sp, MarketData{S0, R0, Q0, sg});
          const IVResult iv = implied_vol(res.price, sp, S0, R0, Q0);
          CAPTURE(sg);
          CAPTURE(km);
          CAPTURE(T);
          if (res.greeks.vega > 1e-6 * S0) {
            REQUIRE(iv.status == IVStatus::Ok);
            CHECK(std::fabs(iv.sigma - sg) < 1e-8);
            ++checked;
          } else if (iv.status == IVStatus::Ok) {
            CHECK(std::fabs(iv.sigma - sg) < 1e-8);  // Ok means determined to 1e-8 even if vega is small
          } else {
            CHECK(std::isnan(iv.sigma));
          }
        }
  CHECK(checked > 90);  // the vega filter must not silently empty the grid (measured 98 of 120)
}

// ATM the Corrado-Miller start is within a few percent of the root and Newton converges
// quadratically: measured 3-4 iterations; the stated bound is 10.
TEST_CASE("Newton iteration count at the money") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double sg : {0.05, 0.2, 0.6, 1.5})
      for (double T : {0.02, 0.5, 3.0}) {
        const double F = S0 * std::exp((R0 - Q0) * T);
        const auto sp = eu(t, F, T);  // K = F: at the forward
        const IVResult iv = implied_vol(bs(sp, sg), sp, S0, R0, Q0);
        CAPTURE(sg);
        CAPTURE(T);
        REQUIRE(iv.status == IVStatus::Ok);
        CHECK(iv.iterations <= 10);
        CHECK(std::fabs(iv.sigma - sg) < 1e-8);
      }
}

// Deep wing: K/S = 3, T = 0.02, sigma = 0.2 gives d ~ -39 and a price that underflows to 0, so no
// sigma > 0 reproduces it. More moderate wings have a tiny but representable price and vega.
// Whatever the price, the result must be non-negative, finite, and either non-Ok (with NaN sigma)
// or a sigma that reproduces the price.
TEST_CASE("deep wings never return inf, a negative sigma, or an Ok that fails the round trip") {
  {
    const auto sp = eu(OptionType::Call, 3.0 * S0, 0.02);
    const double p = bs(sp, 0.2);
    CHECK(p < 1e-300);
    const IVResult iv = implied_vol(p, sp, S0, R0, Q0);
    CHECK(iv.status != IVStatus::Ok);
    CHECK(std::isnan(iv.sigma));
  }
  int ok = 0;
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double km : {0.3, 0.5, 2.0, 3.0})
      for (double T : {0.02, 0.25, 2.0})
        for (double sg : {0.05, 0.1, 0.2, 0.5, 2.0}) {
          const auto sp = eu(t, km * S0, T);
          const double p = bs(sp, sg);
          const IVResult iv = implied_vol(p, sp, S0, R0, Q0);
          CAPTURE(km);
          CAPTURE(T);
          CAPTURE(sg);
          CAPTURE(p);
          if (iv.status == IVStatus::Ok) {
            ++ok;
            CHECK(std::isfinite(iv.sigma));
            CHECK(iv.sigma > 0.0);
            // round trip in price, relative to the (tiny) price itself: 1e-6 is far above the
            // measured ~1e-12 and far below any sigma mismatch that matters
            CHECK(std::fabs(bs(sp, iv.sigma) - p) <= 1e-6 * p + 1e-300);
            // and it is the sigma that generated the price: the solver reports Ok only when
            // rounding noise cannot move the root by more than 1e-8 (measured worst 2.4e-9 over
            // 200000 random (type, K/S, T, sigma) draws)
            CHECK(std::fabs(iv.sigma - sg) < 1e-8);
          } else {
            CHECK(std::isnan(iv.sigma));
          }
        }
  CHECK(ok > 40);
  // sweep the price itself across many decades, including subnormals and 0
  const auto sp = eu(OptionType::Call, 2.0 * S0, 0.1);
  for (double p = 1e-320; p < 100.0; p *= 10.0) {
    const IVResult iv = implied_vol(p, sp, S0, R0, Q0);
    CAPTURE(p);
    if (iv.status == IVStatus::Ok) {
      CHECK(std::isfinite(iv.sigma));
      CHECK(iv.sigma > 0.0);
      CHECK(std::fabs(bs(sp, iv.sigma) - p) <= 1e-6 * p + 1e-300);
    } else {
      CHECK(std::isnan(iv.sigma));
    }
  }
}

// Bounds are discounted: call in [max(S e^{-qT} - K e^{-rT}, 0), S e^{-qT}], put in
// [max(K e^{-rT} - S e^{-qT}, 0), K e^{-rT}]. Values are checked just outside and just inside.
TEST_CASE("European no-arbitrage bounds give status codes with NaN sigma") {
  const double T = 1.0, K = 80.0;
  const double lowC = S0 * std::exp(-Q0 * T) - K * std::exp(-R0 * T);
  const double upC = S0 * std::exp(-Q0 * T);
  const auto call = eu(OptionType::Call, K, T);
  IVResult a = implied_vol(lowC - 0.01, call, S0, R0, Q0);
  CHECK(a.status == IVStatus::BelowIntrinsic);
  CHECK(std::isnan(a.sigma));
  CHECK(implied_vol(lowC + 0.01, call, S0, R0, Q0).status != IVStatus::BelowIntrinsic);
  a = implied_vol(upC + 0.01, call, S0, R0, Q0);
  CHECK(a.status == IVStatus::AboveUpperBound);
  CHECK(std::isnan(a.sigma));
  CHECK(implied_vol(upC - 0.01, call, S0, R0, Q0).status != IVStatus::AboveUpperBound);

  const auto put = eu(OptionType::Put, 120.0, T);
  const double lowP = 120.0 * std::exp(-R0 * T) - S0 * std::exp(-Q0 * T);
  a = implied_vol(lowP - 0.01, put, S0, R0, Q0);
  CHECK(a.status == IVStatus::BelowIntrinsic);
  CHECK(std::isnan(a.sigma));
  a = implied_vol(120.0 * std::exp(-R0 * T) + 0.01, put, S0, R0, Q0);
  CHECK(a.status == IVStatus::AboveUpperBound);
  CHECK(std::isnan(a.sigma));
  // price 0 for an out-of-the-money call: sigma would be 0, not representable
  CHECK(implied_vol(0.0, eu(OptionType::Call, 150.0, 1.0), S0, R0, Q0).status == IVStatus::BelowIntrinsic);
}

TEST_CASE("implied_vol rejects invalid inputs") {
  const auto sp = eu(OptionType::Call, 100.0, 1.0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(implied_vol(nan, sp, S0, R0, Q0), std::invalid_argument);
  CHECK_THROWS_AS(implied_vol(5.0, eu(OptionType::Call, 100.0, 0.0), S0, R0, Q0), std::invalid_argument);
  CHECK_THROWS_AS(implied_vol(5.0, eu(OptionType::Call, -1.0, 1.0), S0, R0, Q0), std::invalid_argument);
  CHECK_THROWS_AS(implied_vol(5.0, sp, 0.0, R0, Q0), std::invalid_argument);
  CHECK_THROWS_AS(implied_vol(5.0, sp, S0, R0, Q0, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(implied_vol(5.0, sp, S0, R0, Q0, 1e-10, 0), std::invalid_argument);
}

// The inversion inverts the same smoothed tree function (AverageNN1, n = 500), so the round trip
// is limited by Brent's tolerance (1e-10) and the price rounding, not by the O(1/N) tree error.
// Stated bound 1e-6 with a large margin.
TEST_CASE("American put round trip, n = 500") {
  for (double K : {90.0, 100.0, 110.0})
    for (double sg : {0.15, 0.3, 0.5}) {
      const OptionSpec sp{OptionType::Put, ExerciseStyle::American, K, 1.0};
      TreeConfig cfg;
      cfg.n_steps = 500;
      cfg.smoothing = TreeSmoothing::AverageNN1;
      const double p = binomial_price(sp, MarketData{S0, R0, Q0, sg}, cfg).price;
      const IVResult iv = implied_vol(p, sp, S0, R0, Q0);
      CAPTURE(K);
      CAPTURE(sg);
      REQUIRE(iv.status == IVStatus::Ok);
      CHECK(std::fabs(iv.sigma - sg) < 1e-6);
    }
}

// With few steps the lattice probability leaves (0,1) for small sigma; the solver brackets sigma
// above |r-q| sqrt(T/n) so the tree is never asked for such a sigma and never throws.
TEST_CASE("American solver does not throw when the tree would have p outside (0,1)") {
  const OptionSpec sp{OptionType::Put, ExerciseStyle::American, 100.0, 2.0};
  const double r = 0.3, q = 0.0;  // |r-q| sqrt(T/n) = 0.3 sqrt(2/20) = 0.095
  IVResult iv{};
  // a price below the tree value at the floor sigma lies outside the attainable range
  CHECK_NOTHROW(iv = implied_vol(1e-9, sp, 100.0, r, q, 1e-10, 100, 20));
  CHECK(iv.status != IVStatus::Ok);
  CHECK(std::isnan(iv.sigma));
  // and a price in range is still solved at that size: round trip in the tree's own price
  TreeConfig cfg;
  cfg.n_steps = 20;
  cfg.smoothing = TreeSmoothing::AverageNN1;
  const double p = binomial_price(sp, MarketData{100.0, r, q, 0.4}, cfg).price;
  iv = implied_vol(p, sp, 100.0, r, q, 1e-10, 100, 20);
  REQUIRE(iv.status == IVStatus::Ok);
  CHECK(std::fabs(iv.sigma - 0.4) < 1e-6);
}

TEST_CASE("American bounds") {
  const OptionSpec put{OptionType::Put, ExerciseStyle::American, 120.0, 1.0};
  CHECK(implied_vol(20.0 - 0.01, put, S0, R0, Q0).status == IVStatus::BelowIntrinsic);  // K - S = 20
  CHECK(implied_vol(120.0 + 0.01, put, S0, R0, Q0).status == IVStatus::AboveUpperBound);
  const OptionSpec call{OptionType::Call, ExerciseStyle::American, 80.0, 1.0};
  CHECK(implied_vol(20.0 - 0.01, call, S0, R0, Q0).status == IVStatus::BelowIntrinsic);
  CHECK(implied_vol(S0 + 0.01, call, S0, R0, Q0).status == IVStatus::AboveUpperBound);
}
