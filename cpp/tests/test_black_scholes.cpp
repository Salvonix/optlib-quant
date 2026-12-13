#include <doctest/doctest.h>

#include <cmath>
#include <stdexcept>

#include "optlib/black_scholes.hpp"

using namespace optlib;
using doctest::Approx;

namespace {
OptionSpec eu(OptionType t, double K, double T) { return {t, ExerciseStyle::European, K, T}; }
}  // namespace

// Closed-form evaluation: errors are a few ulps amplified by cancellation, so 1e-12
// relative is the stated tolerance for reference values quoted to ~16 digits.
TEST_CASE("BS base case reference values") {
  const MarketData m{100, 0.05, 0.0, 0.2};
  const auto call = bs_price(eu(OptionType::Call, 100, 1), m);
  const auto put = bs_price(eu(OptionType::Put, 100, 1), m);
  CHECK(call.price == Approx(10.450583572185565).epsilon(1e-12));
  CHECK(put.price == Approx(5.573526022256971).epsilon(1e-12));
  CHECK(call.greeks.delta == Approx(0.6368306511756191).epsilon(1e-12));
  CHECK(call.greeks.gamma == Approx(0.018762017345846895).epsilon(1e-12));
  CHECK(call.greeks.vega == Approx(37.52403469169379).epsilon(1e-12));
  CHECK(call.std_error == 0.0);
}

TEST_CASE("BS Hull example") {
  const MarketData m{42, 0.1, 0.0, 0.2};
  CHECK(bs_price(eu(OptionType::Call, 40, 0.5), m).price == Approx(4.759422392871532).epsilon(1e-12));
  CHECK(bs_price(eu(OptionType::Put, 40, 0.5), m).price == Approx(0.8085993729000922).epsilon(1e-12));
}

TEST_CASE("BS put-call parity and Greek identities with dividends") {
  for (double S : {60.0, 100.0, 150.0})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.05, 0.5, 2.0})
        for (double r : {0.0, 0.03, 0.08})
          for (double q : {0.0, 0.02, 0.06})
            for (double sg : {0.1, 0.3, 0.7}) {
              const MarketData m{S, r, q, sg};
              const auto c = bs_price(eu(OptionType::Call, K, T), m);
              const auto p = bs_price(eu(OptionType::Put, K, T), m);
              // Both prices are O(100) so absolute error ~ 1e-14; 1e-12 allows for cancellation.
              CHECK(std::abs((c.price - p.price) - (S * std::exp(-q * T) - K * std::exp(-r * T))) < 1e-12);
              CHECK(std::abs((c.greeks.delta - p.greeks.delta) - std::exp(-q * T)) < 1e-12);
              CHECK(c.greeks.gamma == Approx(p.greeks.gamma).epsilon(1e-13));
              CHECK(c.greeks.vega == Approx(p.greeks.vega).epsilon(1e-13));
              // theta_C - theta_P = qSe^{-qT} - rKe^{-rT}  (parity is S e^{-q(T)} - K e^{-rT}; theta = -d/dT)
              CHECK(std::abs((c.greeks.theta - p.greeks.theta) -
                             (q * S * std::exp(-q * T) - r * K * std::exp(-r * T))) < 1e-11);
              // rho_C - rho_P = K T e^{-rT}
              CHECK(std::abs((c.greeks.rho - p.greeks.rho) - K * T * std::exp(-r * T)) < 1e-10);
            }
}

TEST_CASE("BS Greeks match central differences") {
  // Central difference error ~ h^2 f'''/6 + eps/h; h=1e-4 relative gives ~1e-7 accuracy.
  const OptionSpec sp = eu(OptionType::Call, 100, 1);
  const MarketData m{100, 0.05, 0.02, 0.2};
  const auto g = bs_price(sp, m).greeks;
  auto V = [&](double S, double r, double sg, double T) {
    return bs_price(eu(OptionType::Call, 100, T), MarketData{S, r, 0.02, sg}).price;
  };
  const double h = 1e-4;
  CHECK(g.delta == Approx((V(100 + h, .05, .2, 1) - V(100 - h, .05, .2, 1)) / (2 * h)).epsilon(1e-7));
  CHECK(g.vega == Approx((V(100, .05, .2 + h, 1) - V(100, .05, .2 - h, 1)) / (2 * h)).epsilon(1e-7));
  CHECK(g.rho == Approx((V(100, .05 + h, .2, 1) - V(100, .05 - h, .2, 1)) / (2 * h)).epsilon(1e-7));
  // theta = dV/dt = -dV/dT
  CHECK(g.theta == Approx(-(V(100, .05, .2, 1 + h) - V(100, .05, .2, 1 - h)) / (2 * h)).epsilon(1e-7));
  CHECK(g.gamma == Approx((V(100 + h, .05, .2, 1) - 2 * V(100, .05, .2, 1) + V(100 - h, .05, .2, 1)) / (h * h))
                       .epsilon(1e-5));
}

TEST_CASE("BS near expiry and near-zero vol are finite and near intrinsic") {
  const auto c = bs_price(eu(OptionType::Call, 100, 1e-6), {110, 0.05, 0.0, 0.2});
  CHECK(std::abs(c.price - 10.0) < 1e-3);
  for (double x : {c.price, c.greeks.delta, c.greeks.gamma, c.greeks.vega, c.greeks.theta, c.greeks.rho})
    CHECK(std::isfinite(x));
  const auto z = bs_price(eu(OptionType::Put, 100, 1.0), {90, 0.05, 0.0, 1e-6});
  CHECK(std::abs(z.price - (100 * std::exp(-0.05) - 90)) < 1e-6);
  for (double x : {z.price, z.greeks.delta, z.greeks.gamma, z.greeks.vega, z.greeks.theta, z.greeks.rho})
    CHECK(std::isfinite(x));
  const auto a = bs_price(eu(OptionType::Call, 100, 1e-6), {100, 0.05, 0.05, 1e-6});  // d1 ~ 0
  CHECK(std::isfinite(a.price));
  CHECK(std::isfinite(a.greeks.gamma));
}

TEST_CASE("BS rejects American style and bad inputs") {
  const MarketData m{100, 0.05, 0.0, 0.2};
  CHECK_THROWS_AS(bs_price({OptionType::Call, ExerciseStyle::American, 100, 1}, m), std::invalid_argument);
  CHECK_THROWS_AS(bs_price(eu(OptionType::Call, 100, 0.0), m), std::invalid_argument);
  CHECK_THROWS_AS(bs_price(eu(OptionType::Call, 100, 1), {100, 0.05, 0, 0.0}), std::invalid_argument);
}
