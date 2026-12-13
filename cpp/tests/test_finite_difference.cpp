#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "optlib/binomial.hpp"
#include "optlib/black_scholes.hpp"
#include "optlib/finite_difference.hpp"

using namespace optlib;

namespace {
OptionSpec mk(OptionType t, ExerciseStyle s, double K, double T) { return {t, s, K, T}; }
const MarketData kMkt{100.0, 0.05, 0.02, 0.2};
FDConfig fdc(std::size_t ns, std::size_t nt, std::size_t rann = 2) {
  FDConfig c;
  c.n_space = ns;
  c.n_time = nt;
  c.rannacher_steps = rann;
  return c;
}
}  // namespace

// CN + Rannacher is O(dx^2 + dt^2). Note 04 (section 3) derives the leading error
//   dx^2 { T [ (sigma^2/24) V_xxxx + (nu/6) V_xxx ] - B2(theta) S^2 Gamma / 2 } + dt^2 { (R/4) V_tt + (T/12) V_ttt }
// (theta = position of ln K between nodes). At the defaults (dx = 2.5e-3 for T = 0.25, 7.1e-3 for
// T = 2) it evaluates to at most 8.0e-4 on this grid (ATM, T = 2, dominated by the kink term), and the
// measured worst case is 8.0e-4; the stated bound is 1e-3.
TEST_CASE("FD European vs Black-Scholes on the 12-case grid, defaults") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0}) {
        const auto sp = mk(t, ExerciseStyle::European, K, T);
        CAPTURE(K);
        CAPTURE(T);
        CHECK(std::fabs(fd_price(sp, kMkt).price - bs_price(sp, kMkt).price) < 1e-3);
      }
}

// Greeks from central differences at S0 are O(dx^2) like the price. The price error e(x) varies in
// x on the scale sigma sqrt(T) >= 0.1, so the delta and gamma errors are about e / (S sigma sqrt(T))
// <= 1e-3 / 10 = 1e-4 and e / (S sigma sqrt(T))^2 <= 1e-3 / 100 = 1e-5 (e is the price-error bound
// above, with S sigma sqrt(T) >= 100 * 0.2 * 0.5 = 10 in price units per unit of ln S; the measured
// worst cases 2.6e-5 / 3.3e-6 leave a factor 4 / 3 of margin); the bounds are those derived values.
// Theta comes from the one-sided second-order difference over the last two time steps (calendar
// t = dt, 2 dt): its time error is (dt^2/3) |V_tau^(3)| <= 5e-5 per year (dt = T/200,
// V_tau^(3) ~ 3 c tau^(-5/2) with c = S sigma phi(0)/2 ~ 4), and the O(dx^2) price error contributes its
// time derivative, about e/T <= 8e-4 / 2 = 4e-4. The sum, 5e-4 by this heuristic estimate, is rounded up
// to the stated bound 2e-3 per year (measured worst 6.4e-4).
TEST_CASE("FD delta, gamma, theta close to Black-Scholes; vega and rho NaN") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0}) {
        const auto sp = mk(t, ExerciseStyle::European, K, T);
        const auto bs = bs_price(sp, kMkt).greeks;
        const auto res = fd_price(sp, kMkt);
        CAPTURE(K);
        CAPTURE(T);
        CHECK(std::fabs(res.greeks.delta - bs.delta) < 1e-4);
        CHECK(std::fabs(res.greeks.gamma - bs.gamma) < 1e-5);
        CHECK(std::fabs(res.greeks.theta - bs.theta) < 2e-3);
        CHECK(std::isnan(res.greeks.vega));
        CHECK(std::isnan(res.greeks.rho));
        CHECK(res.std_error == 0.0);
      }
}

// Second order: halving dx and dt divides the leading error A dx^2 + B dt^2 by 4. The strike is on a
// node at every size (S0 = K is the centre node), so the kink term keeps the same B2(0) coefficient;
// the accepted band is [3, 5] (measured 4.00 and 4.00).
TEST_CASE("FD error is second order: halving dx and dt divides it by about 4") {
  const auto sp = mk(OptionType::Call, ExerciseStyle::European, 100.0, 1.0);
  const double bs = bs_price(sp, kMkt).price;
  std::vector<double> err;
  for (std::size_t ns : {200u, 400u, 800u}) err.push_back(std::fabs(fd_price(sp, kMkt, fdc(ns, ns / 2)).price - bs));
  CAPTURE(err[0]);
  CAPTURE(err[1]);
  CAPTURE(err[2]);
  CHECK(err[0] / err[1] >= 3.0);
  CHECK(err[0] / err[1] <= 5.0);
  CHECK(err[1] / err[2] >= 3.0);
  CHECK(err[1] / err[2] <= 5.0);
}

// Gamma profile on the grid nodes S_k = 100 e^{k dx} within K e^{+-3 sigma sqrt(T)}: fd_price recentres
// the grid on each S_k, and since dx depends only on sigma, T and n_space the nodes of every solve
// coincide. The true gamma of a call is unimodal (one local maximum). Crank-Nicolson is not L-stable:
// with a time step much larger than dx^2/sigma^2 the highest grid mode of the payoff kink is
// multiplied by g = (1 - lambda)/(1 + lambda) ~ -1 per step (lambda = sigma^2 dt/dx^2 = 51.2 here,
// note 04 section 4), so it survives as a node-to-node oscillation of gamma; Rannacher's
// implicit-Euler half-steps multiply it by 1/(1 + lambda + r dt/2) each. (At the defaults, lambda = 1.6, CN
// damps that mode by itself and there is nothing to remove, hence the coarse time grid here.)
// Measured: 5 local maxima without Rannacher, 1 with two Rannacher steps.
namespace {
int gamma_local_maxima(std::size_t rannacher) {
  const double T = 0.05, K = 100.0, sig = 0.2;
  const FDConfig c = fdc(800, 25, rannacher);
  const double half = std::max(c.width_sd * sig * std::sqrt(T), 0.5);
  const double dx = 2.0 * half / static_cast<double>(c.n_space);
  const double lim = 3.0 * sig * std::sqrt(T);
  const auto sp = mk(OptionType::Call, ExerciseStyle::European, K, T);
  std::vector<double> g;
  for (int k = -static_cast<int>(lim / dx); k <= static_cast<int>(lim / dx); ++k) {
    const MarketData m{100.0 * std::exp(k * dx), 0.05, 0.02, sig};
    g.push_back(fd_price(sp, m, c).greeks.gamma);
  }
  int count = 0;
  for (std::size_t i = 1; i + 1 < g.size(); ++i)
    if (g[i] > g[i - 1] && g[i] > g[i + 1]) ++count;
  return count;
}
}  // namespace

TEST_CASE("Rannacher start-up removes the gamma oscillation of a short-dated ATM call") {
  CHECK(gamma_local_maxima(2) == 1);
  CHECK(gamma_local_maxima(0) > 1);
}

// American put on a fine grid vs the N/N+1-averaged tree at N = 5000. The tree's averaged error is
// O(1/N) with a small constant (note 03: ~2e-4 at N = 2000, so < 1e-4 at 5000); the FD error is
// O(dx^2 + dt^2) away from the free boundary and lower order near it, ~1e-4 at 1600 x 800.
// Stated bound 2e-3 (measured difference 2.0e-4).
TEST_CASE("FD American put matches the averaged CRR tree") {
  const auto sp = mk(OptionType::Put, ExerciseStyle::American, 100.0, 1.0);
  TreeConfig tc;
  tc.n_steps = 5000;
  tc.smoothing = TreeSmoothing::AverageNN1;
  const double tree = binomial_price(sp, kMkt, tc).price;
  const double fd = fd_price(sp, kMkt, fdc(1600, 800)).price;
  CHECK(std::fabs(fd - tree) < 2e-3);
  // early exercise has value here
  CHECK(fd > fd_price(mk(OptionType::Put, ExerciseStyle::European, 100.0, 1.0), kMkt, fdc(1600, 800)).price + 0.1);
}

// With q = 0 a call is never exercised early, and with r = 0 neither is a put: the discrete
// continuation value stays above intrinsic, the projection never binds, and PSOR solves the same
// linear system as the Thomas solve. PSOR stops when a sweep changes no value by more than 1e-10;
// the iterate is then within about change * rho/(1 - rho) ~ 7.5e-11 of the solution (rho ~ 0.43 is the
// SOR contraction factor at the defaults, note 04 section 6), and 200 such errors accumulate to
// ~1.5e-8 at most (measured worst 1.4e-8).
// Bound 1e-6.
TEST_CASE("FD American call with q = 0 and put with r = 0 equal the European FD price") {
  for (double K : {80.0, 100.0, 125.0})
    for (double T : {0.25, 2.0}) {
      const MarketData mc{100.0, 0.05, 0.0, 0.2};
      const MarketData mp{100.0, 0.0, 0.02, 0.2};
      CAPTURE(K);
      CAPTURE(T);
      CHECK(std::fabs(fd_price(mk(OptionType::Call, ExerciseStyle::American, K, T), mc).price -
                      fd_price(mk(OptionType::Call, ExerciseStyle::European, K, T), mc).price) < 1e-6);
      CHECK(std::fabs(fd_price(mk(OptionType::Put, ExerciseStyle::American, K, T), mp).price -
                      fd_price(mk(OptionType::Put, ExerciseStyle::European, K, T), mp).price) < 1e-6);
    }
}

// The projection can only raise values (V >= payoff at every node), so American >= European up to
// the accumulated PSOR stopping error (~1e-8, see above; measured -1.1e-8 where early exercise is
// worthless). Bound 1e-6.
TEST_CASE("FD American >= European on the grid") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0})
      for (double T : {0.25, 2.0}) {
        CAPTURE(K);
        CAPTURE(T);
        CHECK(fd_price(mk(t, ExerciseStyle::American, K, T), kMkt).price >=
              fd_price(mk(t, ExerciseStyle::European, K, T), kMkt).price - 1e-6);
      }
}

// Grid placement: S0 = 100.37 puts the strike between nodes, and T = 0.01 makes 5 sigma sqrt(T) = 0.1
// smaller than the 0.5 floor. dx = 1/400 = 2.5e-3 still resolves sigma sqrt(T) = 0.02 with 8 nodes;
// the kink term of the leading error, dx^2 |B2(theta)| S^2 Gamma / 2 <= dx^2 S^2 Gamma / 12 (|B2| <= 1/6),
// is at most 1.0e-3 (S^2 Gamma <= 2e3 here), plus a space term ~5e-4. Stated bound 5e-3 (measured
// worst 1.1e-4 here; notebook 04 sweeps S0 over [100, 101] and finds at most 1.6e-3).
TEST_CASE("FD is robust to S0 between strike nodes and a tiny T") {
  const MarketData m{100.37, 0.05, 0.02, 0.2};
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {95.0, 100.0, 105.0}) {
      const auto sp = mk(t, ExerciseStyle::European, K, 0.01);
      const auto res = fd_price(sp, m);
      CAPTURE(K);
      CHECK(std::fabs(res.price - bs_price(sp, m).price) < 5e-3);
      CHECK(std::isfinite(res.greeks.delta));
      CHECK(std::isfinite(res.greeks.gamma));
      CHECK(std::isfinite(res.greeks.theta));
      CHECK(std::isfinite(fd_price(mk(t, ExerciseStyle::American, K, 0.01), m).price));
    }
}

// Near-degenerate inputs. T = 1e-6: the time value is at most S sigma sqrt(T) phi(0) ~ 8e-3, so the
// price must be within 1e-2 of BS (measured worst 7.2e-3 at the money, where the grid cannot resolve
// sigma sqrt(T) = 2e-4 < dx). sigma = 1e-6: the price is the discounted forward intrinsic
// e^{-rT}(F - K)^+; the convection term is upwinded (central differences would lose a, c >= 0), whose
// first-order error on the in-the-money part S e^{-q tau} is ~ |nu| (dx/2) T S e^{-qT} = 3.7e-3.
// Bound 1e-2 (measured worst 3.7e-3).
TEST_CASE("FD near-expiry and near-zero vol inputs are finite and near intrinsic") {
  for (OptionType t : {OptionType::Call, OptionType::Put})
    for (double K : {80.0, 100.0, 125.0}) {
      CAPTURE(K);
      const auto sp = mk(t, ExerciseStyle::European, K, 1e-6);
      const auto r1 = fd_price(sp, kMkt);
      CHECK(std::isfinite(r1.price));
      CHECK(std::isfinite(r1.greeks.delta));
      CHECK(std::isfinite(r1.greeks.gamma));
      CHECK(std::isfinite(r1.greeks.theta));
      CHECK(std::fabs(r1.price - bs_price(sp, kMkt).price) < 1e-2);
      CHECK(std::isfinite(fd_price(mk(t, ExerciseStyle::American, K, 1e-6), kMkt).price));

      const MarketData m0{100.0, 0.05, 0.02, 1e-6};
      const auto sp1 = mk(t, ExerciseStyle::European, K, 1.0);
      const auto r2 = fd_price(sp1, m0);
      CHECK(std::isfinite(r2.price));
      CHECK(std::isfinite(r2.greeks.delta));
      CHECK(std::isfinite(r2.greeks.gamma));
      CHECK(std::isfinite(r2.greeks.theta));
      CHECK(std::isfinite(fd_price(mk(t, ExerciseStyle::American, K, 1.0), m0).price));
      const double F = 100.0 * std::exp(0.03);
      const double intr = std::exp(-0.05) * (t == OptionType::Call ? std::max(F - K, 0.0) : std::max(K - F, 0.0));
      CHECK(std::fabs(r2.price - intr) < 1e-2);
    }
}

TEST_CASE("PSOR that does not converge throws std::runtime_error") {
  FDConfig c;
  c.psor_max_iter = 1;
  const auto sp = mk(OptionType::Put, ExerciseStyle::American, 100.0, 1.0);
  try {
    fd_price(sp, kMkt, c);
    FAIL("expected std::runtime_error");
  } catch (const std::runtime_error& e) {
    CHECK(std::string(e.what()).find("PSOR") != std::string::npos);
  }
  // European options never call PSOR
  CHECK(std::isfinite(fd_price(mk(OptionType::Put, ExerciseStyle::European, 100.0, 1.0), kMkt, c).price));
}

TEST_CASE("invalid FD inputs and configurations throw std::invalid_argument") {
  const auto sp = mk(OptionType::Call, ExerciseStyle::European, 100.0, 1.0);
  CHECK_THROWS_AS(fd_price(mk(OptionType::Call, ExerciseStyle::European, 100.0, 0.0), kMkt), std::invalid_argument);
  CHECK_THROWS_AS(fd_price(sp, MarketData{100.0, 0.05, 0.02, 0.0}), std::invalid_argument);
  auto bad = [&](auto setter) {
    FDConfig c;
    setter(c);
    CHECK_THROWS_AS(fd_price(sp, kMkt, c), std::invalid_argument);
  };
  bad([](FDConfig& c) { c.n_space = 401; });
  bad([](FDConfig& c) { c.n_space = 2; });
  bad([](FDConfig& c) { c.n_time = 1; });
  bad([](FDConfig& c) { c.width_sd = 0.0; });
  bad([](FDConfig& c) { c.psor_omega = 0.0; });
  bad([](FDConfig& c) { c.psor_omega = 2.0; });
  bad([](FDConfig& c) { c.psor_tol = 0.0; });
  bad([](FDConfig& c) { c.psor_max_iter = 0; });
}
