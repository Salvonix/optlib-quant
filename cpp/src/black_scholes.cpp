#include "optlib/black_scholes.hpp"

#include <cmath>
#include <stdexcept>

#include "optlib/math.hpp"

namespace optlib {

PricingResult bs_price(const OptionSpec& spec, const MarketData& mkt) {
  if (spec.style == ExerciseStyle::American)
    throw std::invalid_argument("bs_price: closed form is European only");
  validate(spec, mkt);

  const double S = mkt.S, K = spec.K, T = spec.T, r = mkt.r, q = mkt.q, sg = mkt.sigma;
  const double sqT = std::sqrt(T);
  const double sd = sg * sqT;  // > 0 by validate
  const double d1 = (std::log(S / K) + (r - q + 0.5 * sg * sg) * T) / sd;
  const double d2 = d1 - sd;
  const double dq = std::exp(-q * T);  // dividend discount
  const double dr = std::exp(-r * T);  // rate discount
  const double pdf1 = norm_pdf(d1);

  PricingResult res;
  // Greeks shared by calls and puts.
  res.greeks.gamma = dq * pdf1 / (S * sd);
  res.greeks.vega = S * dq * pdf1 * sqT;
  const double decay = -S * dq * pdf1 * sg / (2.0 * sqT);  // common theta term

  if (spec.type == OptionType::Call) {
    const double N1 = norm_cdf(d1), N2 = norm_cdf(d2);
    res.price = S * dq * N1 - K * dr * N2;
    res.greeks.delta = dq * N1;
    res.greeks.theta = decay - r * K * dr * N2 + q * S * dq * N1;
    res.greeks.rho = K * T * dr * N2;
  } else {
    const double M1 = norm_cdf(-d1), M2 = norm_cdf(-d2);
    res.price = K * dr * M2 - S * dq * M1;
    res.greeks.delta = -dq * M1;
    res.greeks.theta = decay + r * K * dr * M2 - q * S * dq * M1;
    res.greeks.rho = -K * T * dr * M2;
  }
  res.std_error = 0.0;
  return res;
}

}  // namespace optlib
