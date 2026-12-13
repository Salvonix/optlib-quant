#include "optlib/binomial.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace optlib {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct CrrParams {
  double dt, s, u, d, p, disc;  // s = sigma sqrt(dt), u = e^s, d = 1/u
};

CrrParams make_params(const OptionSpec& spec, const MarketData& mkt, std::size_t n) {
  CrrParams c;
  c.dt = spec.T / static_cast<double>(n);
  c.s = mkt.sigma * std::sqrt(c.dt);
  c.u = std::exp(c.s);
  c.d = 1.0 / c.u;
  // p = (e^{(r-q)dt} - d)/(u - d), written with expm1/sinh to avoid cancellation for small s:
  // e^{(r-q)dt} - d = expm1((r-q)dt) - expm1(-s) and u - d = 2 sinh(s).
  c.p = (std::expm1((mkt.r - mkt.q) * c.dt) - std::expm1(-c.s)) / (2.0 * std::sinh(c.s));
  c.disc = std::exp(-mkt.r * c.dt);
  if (!(c.p > 0.0 && c.p < 1.0)) {
    std::ostringstream os;
    os << "binomial: risk-neutral probability p = " << c.p << " is outside (0, 1) with n_steps = " << n
       << " (need |r - q| sqrt(dt) < sigma); increase n_steps or sigma";
    throw std::invalid_argument(os.str());
  }
  return c;
}

double payoff(OptionType t, double S, double K) {
  return t == OptionType::Call ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
}

// Plain N-step CRR tree: price plus lattice delta, gamma, theta.
PricingResult crr_tree(const OptionSpec& spec, const MarketData& mkt, std::size_t n) {
  if (n == 0) throw std::invalid_argument("binomial: n_steps must be >= 1");
  validate(spec, mkt);
  const CrrParams c = make_params(spec, mkt, n);
  const bool american = spec.style == ExerciseStyle::American;
  const double qd = 1.0 - c.p;

  // Node (i, j), j = number of up moves: S u^{2j-i} = S e^{s (2j - i)}.
  auto node = [&](std::size_t i, std::size_t j) {
    return mkt.S * std::exp(c.s * (static_cast<double>(j) * 2.0 - static_cast<double>(i)));
  };

  std::vector<double> V(n + 1);
  for (std::size_t j = 0; j <= n; ++j) V[j] = payoff(spec.type, node(n, j), spec.K);

  double v2[3] = {kNaN, kNaN, kNaN}, v1[2] = {kNaN, kNaN}, v0 = kNaN;
  auto snap = [&](std::size_t i) {
    if (i == 2) std::copy(V.begin(), V.begin() + 3, v2);
    if (i == 1) std::copy(V.begin(), V.begin() + 2, v1);
    if (i == 0) v0 = V[0];
  };
  snap(n);
  for (std::size_t i = n; i-- > 0;) {
    for (std::size_t j = 0; j <= i; ++j) {
      double v = c.disc * (c.p * V[j + 1] + qd * V[j]);
      if (american) v = std::max(v, payoff(spec.type, node(i, j), spec.K));
      V[j] = v;
    }
    snap(i);
  }

  PricingResult res;
  res.price = v0;
  const double S = mkt.S;
  const double Su = S * c.u, Sd = S * c.d;
  res.greeks.delta = (v1[1] - v1[0]) / (Su - Sd);
  if (n >= 2) {
    const double Suu = S * c.u * c.u, Sdd = S * c.d * c.d;
    const double delta_up = (v2[2] - v2[1]) / (Suu - S);
    const double delta_dn = (v2[1] - v2[0]) / (S - Sdd);
    res.greeks.gamma = (delta_up - delta_dn) / (0.5 * (Suu - Sdd));
    res.greeks.theta = (v2[1] - v0) / (2.0 * c.dt);
  }
  return res;
}

PricingResult combine(const PricingResult& a, double wa, const PricingResult& b, double wb) {
  PricingResult r;
  r.price = wa * a.price + wb * b.price;
  r.greeks.delta = wa * a.greeks.delta + wb * b.greeks.delta;
  r.greeks.gamma = wa * a.greeks.gamma + wb * b.greeks.gamma;
  r.greeks.theta = wa * a.greeks.theta + wb * b.greeks.theta;
  return r;
}

PricingResult average_nn1(const OptionSpec& spec, const MarketData& mkt, std::size_t n) {
  return combine(crr_tree(spec, mkt, n), 0.5, crr_tree(spec, mkt, n + 1), 0.5);
}

}  // namespace

PricingResult binomial_price(const OptionSpec& spec, const MarketData& mkt, const TreeConfig& cfg) {
  const std::size_t n = cfg.n_steps;
  switch (cfg.smoothing) {
    case TreeSmoothing::None:
      return crr_tree(spec, mkt, n);
    case TreeSmoothing::AverageNN1:
      return average_nn1(spec, mkt, n);
    case TreeSmoothing::Richardson:
      if (n == 0) throw std::invalid_argument("binomial: n_steps must be >= 1");
      return combine(average_nn1(spec, mkt, 2 * n), 2.0, average_nn1(spec, mkt, n), -1.0);
  }
  throw std::invalid_argument("binomial: unknown smoothing");
}

std::vector<std::pair<double, double>> exercise_boundary(const OptionSpec& spec, const MarketData& mkt,
                                                         std::size_t n) {
  if (n == 0) throw std::invalid_argument("exercise_boundary: n_steps must be >= 1");
  if (spec.style != ExerciseStyle::American)
    throw std::invalid_argument("exercise_boundary: American exercise only");
  validate(spec, mkt);
  const CrrParams c = make_params(spec, mkt, n);
  const bool put = spec.type == OptionType::Put;
  const double qd = 1.0 - c.p;
  // Exercise counts as strictly optimal only if intrinsic beats continuation by more than rounding
  // noise, so cases where early exercise has no value (call with q = 0) give an empty boundary.
  const double tol = 1e-12 * spec.K;

  auto node = [&](std::size_t i, std::size_t j) {
    return mkt.S * std::exp(c.s * (static_cast<double>(j) * 2.0 - static_cast<double>(i)));
  };
  std::vector<double> V(n + 1);
  for (std::size_t j = 0; j <= n; ++j) V[j] = payoff(spec.type, node(n, j), spec.K);

  std::vector<std::pair<double, double>> out;  // built from t = T backwards
  for (std::size_t i = n; i-- > 0;) {
    double star = kNaN;
    for (std::size_t j = 0; j <= i; ++j) {
      const double cont = c.disc * (c.p * V[j + 1] + qd * V[j]);
      const double S = node(i, j);
      const double ex = payoff(spec.type, S, spec.K);
      if (ex > cont + tol) {
        // Put: exercise region is S <= S*, keep the highest exercised node (j increasing).
        // Call: exercise region is S >= S*, keep the lowest exercised node (first hit).
        if (put) star = S;
        else if (std::isnan(star)) star = S;
      }
      V[j] = std::max(cont, ex);
    }
    if (!std::isnan(star)) out.emplace_back(static_cast<double>(i) * c.dt, star);
  }
  std::reverse(out.begin(), out.end());
  // The continuous boundary is monotone in t (put: rising, call: falling). The lattice nodes at
  // alternate steps are offset by half a node spacing, which makes the raw nodal boundary zigzag
  // by one spacing; the running max (put) / min (call) from t = 0 removes exactly that artifact.
  for (std::size_t k = 1; k < out.size(); ++k)
    out[k].second = put ? std::max(out[k].second, out[k - 1].second) : std::min(out[k].second, out[k - 1].second);
  return out;
}

}  // namespace optlib
