#include "optlib/monte_carlo.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "optlib/math.hpp"
#include "optlib/rng.hpp"

namespace optlib {
namespace {

struct MCOutput {
  PricingResult res;
  MCGreeksSE se;
};

double mean_of(const std::vector<double>& v) {
  double s = 0.0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}

// Sample variance (n-1 denominator) given the mean.
double var_of(const std::vector<double>& v, double mean) {
  double s = 0.0;
  for (double x : v) s += (x - mean) * (x - mean);
  return s / static_cast<double>(v.size() - 1);
}

double cov_of(const std::vector<double>& a, double ma, const std::vector<double>& b, double mb) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) s += (a[i] - ma) * (b[i] - mb);
  return s / static_cast<double>(a.size() - 1);
}

MCOutput run(const OptionSpec& spec, const MarketData& mkt, const MCConfig& cfg) {
  if (spec.style == ExerciseStyle::American)
    throw std::invalid_argument("mc_price: Monte Carlo here is European only");
  validate(spec, mkt);
  if (cfg.n_paths < 2) throw std::invalid_argument("mc_price: n_paths must be >= 2");
  if (cfg.antithetic && cfg.n_paths % 2 != 0)
    throw std::invalid_argument("mc_price: n_paths must be even with antithetic sampling");
  const std::size_t m = cfg.antithetic ? cfg.n_paths / 2 : cfg.n_paths;  // independent units
  if (m < 2) throw std::invalid_argument("mc_price: need at least 2 independent samples");

  const double S = mkt.S, K = spec.K, T = spec.T, r = mkt.r, q = mkt.q, sg = mkt.sigma;
  const double sqT = std::sqrt(T);
  const double sgs = sg * sqT;
  const double drift = (r - q - 0.5 * sg * sg) * T;
  const double disc = std::exp(-r * T);
  const double sgn = spec.type == OptionType::Call ? 1.0 : -1.0;
  const double w_den = S * S * sg * sg * T;   // S^2 sigma^2 T
  const double w_den1 = S * S * sg * sqT;     // S^2 sigma sqrt(T)

  // Per-unit (path or antithetic pair average) discounted quantities.
  std::vector<double> X(m), Y(m), D(m), G(m), V(m);
  NormalRng rng(cfg.seed);

  // One path with normal z: accumulate its contributions into the running unit values.
  auto path = [&](double z, double& x, double& y, double& d, double& g, double& v) {
    const double ST = S * std::exp(drift + sgs * z);
    const double pay = sgn * (ST - K);
    const bool itm = pay > 0.0;
    x += itm ? disc * pay : 0.0;
    y += disc * ST;
    if (itm) {
      d += disc * sgn * ST / S;                    // pathwise delta
      v += disc * sgn * ST * (sqT * z - sg * T);   // pathwise vega: dS_T/dsigma = S_T (sqrt(T) Z - sigma T)
      g += disc * pay * ((z * z - 1.0) / w_den - z / w_den1);  // LR gamma
    }
  };

  for (std::size_t i = 0; i < m; ++i) {
    const double z = rng.next();
    double x = 0, y = 0, d = 0, g = 0, v = 0;
    path(z, x, y, d, g, v);
    if (cfg.antithetic) {
      path(-z, x, y, d, g, v);
      x *= 0.5; y *= 0.5; d *= 0.5; g *= 0.5; v *= 0.5;
    }
    X[i] = x; Y[i] = y; D[i] = d; G[i] = g; V[i] = v;
  }

  const double mf = static_cast<double>(m);
  const double mx = mean_of(X);
  double price = mx;
  double var_x = var_of(X, mx);
  if (cfg.control_variate) {
    const double my = mean_of(Y);
    const double vy = var_of(Y, my);
    const double beta = vy > 0.0 ? cov_of(X, mx, Y, my) / vy : 0.0;
    const double EY = S * std::exp(-q * T);  // e^{-rT} E[S_T] = S e^{-qT}
    price = mx - beta * (my - EY);
    // Variance of the adjusted per-unit values X_i - beta (Y_i - EY).
    std::vector<double> A(m);
    for (std::size_t i = 0; i < m; ++i) A[i] = X[i] - beta * (Y[i] - EY);
    var_x = var_of(A, mean_of(A));
  }

  MCOutput out;
  out.res.price = price;
  out.res.std_error = std::sqrt(var_x / mf);
  const double md = mean_of(D), mg = mean_of(G), mv = mean_of(V);
  out.res.greeks.delta = md;
  out.res.greeks.gamma = mg;
  out.res.greeks.vega = mv;
  out.se.delta = std::sqrt(var_of(D, md) / mf);
  out.se.gamma = std::sqrt(var_of(G, mg) / mf);
  out.se.vega = std::sqrt(var_of(V, mv) / mf);
  return out;
}

}  // namespace

PricingResult mc_price(const OptionSpec& spec, const MarketData& mkt, const MCConfig& cfg) {
  return run(spec, mkt, cfg).res;
}

MCGreeksSE mc_greeks_se(const OptionSpec& spec, const MarketData& mkt, const MCConfig& cfg) {
  return run(spec, mkt, cfg).se;
}

}  // namespace optlib
