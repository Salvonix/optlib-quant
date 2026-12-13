#pragma once
#include "optlib/types.hpp"

namespace optlib {

// Closed-form Black-Scholes-Merton price (continuous dividend yield q) with analytic Greeks.
// Theta is dV/dt per year (T decreasing); vega and rho are per unit.
// Throws std::invalid_argument for invalid inputs or if spec.style == American.
PricingResult bs_price(const OptionSpec& spec, const MarketData& mkt);

}  // namespace optlib
