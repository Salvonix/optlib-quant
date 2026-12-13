#pragma once
#include <cstddef>
#include <cstdint>

#include "optlib/types.hpp"

namespace optlib {

struct MCConfig {
  std::size_t n_paths = 100000;  // total paths; with antithetic, n_paths/2 (Z, -Z) pairs
  std::uint64_t seed = 42;
  bool antithetic = true;
  // Control variate Y = e^{-rT} S_T with known mean S e^{-qT}. It is applied to the PRICE only:
  // the Greeks (pathwise delta/vega, likelihood-ratio gamma) are always the plain (antithetic
  // if enabled) estimators.
  bool control_variate = false;
};

// Standard errors of the three Monte Carlo Greeks.
struct MCGreeksSE {
  double delta, gamma, vega;
};

// European exercise only (American throws std::invalid_argument). Price, std_error and the
// Greeks delta (pathwise), gamma (likelihood ratio), vega (pathwise) come from ONE sample;
// theta and rho are NaN. With antithetic, n_paths must be even.
PricingResult mc_price(const OptionSpec& spec, const MarketData& mkt, const MCConfig& cfg = {});

// Standard errors of the Greeks that mc_price returns for the same arguments (same sample).
MCGreeksSE mc_greeks_se(const OptionSpec& spec, const MarketData& mkt, const MCConfig& cfg = {});

}  // namespace optlib
