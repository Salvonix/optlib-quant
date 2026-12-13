#include "optlib/implied_vol.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "optlib/binomial.hpp"
#include "optlib/black_scholes.hpp"
#include "optlib/math.hpp"

namespace optlib {

namespace {

constexpr double kSigmaLo = 1e-4;   // search bracket for sigma
constexpr double kSigmaHi = 5.0;
constexpr double kVegaMin = 1e-8;   // below this a Newton step is not trusted
// A root is reported only if price rounding noise cannot move it by more than this (see finish()).
constexpr double kResolution = 1e-8;
constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 2.220446049250313e-16;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

IVResult fail(IVStatus s, int it) { return {kNaN, s, it}; }

// Corrado-Miller (1996) approximation of the call implied vol, with Sd = S e^{-qT}, Kd = K e^{-rT}:
//   sigma sqrt(T) ~ sqrt(2 pi)/(Sd + Kd) * [ C - x/2 + sqrt((C - x/2)^2 - x^2/pi) ],  x = Sd - Kd.
// A put price is mapped to the call price by put-call parity, C = P + Sd - Kd. A negative radicand is
// clamped to 0 (the formula is only an approximation), and an unusable result falls back to 0.2.
double corrado_miller(double call_price, double Sd, double Kd, double T) {
  const double x = Sd - Kd;
  const double a = call_price - 0.5 * x;
  const double rad = std::max(a * a - x * x / kPi, 0.0);
  const double s = std::sqrt(2.0 * kPi / T) / (Sd + Kd) * (a + std::sqrt(rad));
  if (!std::isfinite(s) || s <= 0.0) return 0.2;
  return std::min(std::max(s, kSigmaLo), kSigmaHi);
}

IVResult implied_vol_european(double target, const OptionSpec& spec, double S, double r, double q, double tol,
                              int max_iter) {
  const double T = spec.T, K = spec.K;
  const double Sd = S * std::exp(-q * T), Kd = K * std::exp(-r * T);
  const bool call = spec.type == OptionType::Call;
  const double lower = call ? std::max(Sd - Kd, 0.0) : std::max(Kd - Sd, 0.0);
  const double upper = call ? Sd : Kd;
  if (target <= lower) return fail(IVStatus::BelowIntrinsic, 0);
  if (target >= upper) return fail(IVStatus::AboveUpperBound, 0);
  // Subnormal targets carry fewer than 53 significant bits, so the inversion is not meaningful.
  if (target < std::numeric_limits<double>::min()) return fail(IVStatus::NoConvergence, 0);

  auto eval = [&](double sigma) { return bs_price(spec, MarketData{S, r, q, sigma}); };
  // The price is strictly increasing in sigma, so the target is attainable inside the bracket iff
  // it lies strictly between the prices at the two ends. This also fixes the invariant
  // f(lo) < 0 < f(hi) for f = price(sigma) - target.
  double lo = kSigmaLo, hi = kSigmaHi;
  if (!(eval(lo).price < target) || !(eval(hi).price > target)) return fail(IVStatus::NoConvergence, 0);

  // Accept sigma only if (i) it reproduces the target and (ii) the target determines sigma. The
  // pricer returns a sum/difference of two terms of size t = Sd N(.) + Kd N(.), so its rounding error
  // is about 4 eps t; this moves the root by about 4 eps t / vega. For deep in-the-money options
  // vega ~ 0 while t ~ S, so sigma is then not identified by the price: report NoConvergence rather
  // than an Ok sigma that need not equal the one that generated the price.
  auto finish = [&](double sigma, int it) {
    const PricingResult e = eval(sigma);
    const double sd = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sd, d2 = d1 - sd;
    const double t = call ? Sd * norm_cdf(d1) + Kd * norm_cdf(d2) : Sd * norm_cdf(-d1) + Kd * norm_cdf(-d2);
    const bool reproduces = std::fabs(e.price - target) <= 1e-6 * target;
    const bool resolved = 4.0 * kEps * t <= kResolution * e.greeks.vega;
    if (std::isfinite(sigma) && sigma > 0.0 && reproduces && resolved) return IVResult{sigma, IVStatus::Ok, it};
    return fail(IVStatus::NoConvergence, it);
  };

  const double Cguess = call ? target : target + Sd - Kd;
  double sigma = corrado_miller(Cguess, Sd, Kd, T);
  double prev_step = hi - lo;
  for (int it = 1; it <= max_iter; ++it) {
    const PricingResult e = eval(sigma);
    const double f = e.price - target;
    if (f == 0.0) return finish(sigma, it);
    if (f < 0.0) lo = sigma; else hi = sigma;
    if (hi - lo < tol) return finish(0.5 * (lo + hi), it);

    // Newton step, used only if it stays strictly inside the bracket, vega is usable, and it is at
    // most half the previous step (otherwise bisect; Press et al. "rtsafe").
    double next = 0.5 * (lo + hi);
    bool newton = false;
    if (e.greeks.vega >= kVegaMin) {
      const double dx = f / e.greeks.vega;
      const double cand = sigma - dx;
      if (cand > lo && cand < hi && std::fabs(dx) <= 0.5 * prev_step) {
        next = cand;
        newton = true;
      }
    }
    const double step = std::fabs(next - sigma);
    if (newton && step < tol) return finish(next, it);
    prev_step = step;
    sigma = next;
  }
  return fail(IVStatus::NoConvergence, max_iter);
}

IVResult implied_vol_american(double target, const OptionSpec& spec, double S, double r, double q, double tol,
                              int max_iter, std::size_t tree_steps) {
  const double K = spec.K, T = spec.T;
  const bool call = spec.type == OptionType::Call;
  const double intrinsic = call ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
  const double upper = call ? S : K;
  if (target <= intrinsic) return fail(IVStatus::BelowIntrinsic, 0);
  if (target >= upper) return fail(IVStatus::AboveUpperBound, 0);

  TreeConfig cfg;
  cfg.n_steps = tree_steps;
  cfg.smoothing = TreeSmoothing::AverageNN1;
  // The CRR probability is in (0,1) iff sigma > |r-q| sqrt(dt) with dt = T/n. The N-step tree has
  // the larger dt of the two trees averaged by AverageNN1, so flooring sigma slightly above
  // |r-q| sqrt(T/N) keeps both trees valid and binomial_price never throws inside the search.
  const double floor_sigma = 1.01 * std::fabs(r - q) * std::sqrt(T / static_cast<double>(tree_steps)) + 1e-12;
  const double a0 = std::max(kSigmaLo, floor_sigma), b0 = kSigmaHi;
  if (a0 >= b0) return fail(IVStatus::NoConvergence, 0);

  auto g = [&](double sigma) { return binomial_price(spec, MarketData{S, r, q, sigma}, cfg).price - target; };
  try {
    // Brent's method (zbrent of Numerical Recipes): inverse quadratic interpolation / secant with a
    // bisection fallback, on the bracket [a0, b0].
    double a = a0, b = b0, fa = g(a), fb = g(b);
    if (!(fa < 0.0) || !(fb > 0.0)) return fail(IVStatus::NoConvergence, 0);
    double c = b, fc = fb, d = b - a, e = d;
    for (int it = 1; it <= max_iter; ++it) {
      if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
        c = a; fc = fa; d = b - a; e = d;
      }
      if (std::fabs(fc) < std::fabs(fb)) {
        a = b; b = c; c = a;
        fa = fb; fb = fc; fc = fa;
      }
      const double tol1 = 2.0 * kEps * std::fabs(b) + 0.5 * tol;
      const double xm = 0.5 * (c - b);
      if (std::fabs(xm) <= tol1 || fb == 0.0) {
        if (std::isfinite(b) && b > 0.0) return {b, IVStatus::Ok, it};
        return fail(IVStatus::NoConvergence, it);
      }
      if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
        double p, qq;
        const double s = fb / fa;
        if (a == c) {
          p = 2.0 * xm * s;
          qq = 1.0 - s;
        } else {
          const double qa = fa / fc, r2 = fb / fc;
          p = s * (2.0 * xm * qa * (qa - r2) - (b - a) * (r2 - 1.0));
          qq = (qa - 1.0) * (r2 - 1.0) * (s - 1.0);
        }
        if (p > 0.0) qq = -qq;
        p = std::fabs(p);
        const double min1 = 3.0 * xm * qq - std::fabs(tol1 * qq);
        const double min2 = std::fabs(e * qq);
        if (2.0 * p < std::min(min1, min2)) {
          e = d;
          d = p / qq;
        } else {
          d = xm;
          e = d;
        }
      } else {
        d = xm;
        e = d;
      }
      a = b;
      fa = fb;
      b += (std::fabs(d) > tol1) ? d : (xm >= 0.0 ? tol1 : -tol1);
      fb = g(b);
    }
  } catch (const std::invalid_argument&) {
    // Unreachable with the floored bracket; kept so a lattice failure can never escape as an exception.
    return fail(IVStatus::NoConvergence, 0);
  }
  return fail(IVStatus::NoConvergence, max_iter);
}

}  // namespace

IVResult implied_vol(double price, const OptionSpec& spec, double S, double r, double q, double tol, int max_iter,
                     std::size_t tree_steps) {
  validate(spec, MarketData{S, r, q, 0.2});  // checks K, T, S > 0 (sigma is a dummy)
  if (!std::isfinite(price)) throw std::invalid_argument("implied_vol: price must be finite");
  if (!(tol > 0.0)) throw std::invalid_argument("implied_vol: tol must be > 0");
  if (max_iter <= 0) throw std::invalid_argument("implied_vol: max_iter must be > 0");
  if (tree_steps == 0) throw std::invalid_argument("implied_vol: tree_steps must be >= 1");
  if (spec.style == ExerciseStyle::American)
    return implied_vol_american(price, spec, S, r, q, tol, max_iter, tree_steps);
  return implied_vol_european(price, spec, S, r, q, tol, max_iter);
}

}  // namespace optlib
