#pragma once
#include <cstddef>

#include "optlib/types.hpp"

namespace optlib {

// Outcome of an implied-volatility inversion. sigma is NaN unless status == Ok.
//  Ok              : sigma is a root of price(sigma) = target (within tol in sigma).
//  BelowIntrinsic  : target <= lower no-arbitrage bound (discounted intrinsic value, or the
//                    undiscounted intrinsic value for an American option): no sigma > 0 prices it.
//  AboveUpperBound : target >= upper bound (S e^{-qT} for a call, K e^{-rT} for a European put,
//                    K for an American put, S for an American call): no finite sigma prices it.
//  NoConvergence   : the target lies strictly between the bounds but outside the range of prices
//                    produced by sigma in the search bracket, or the iteration budget ran out, or
//                    (European) the price is too insensitive to sigma (tiny vega, e.g. deep in the
//                    money) for rounding noise in the price to leave sigma determined to 1e-8.
enum class IVStatus { Ok, BelowIntrinsic, AboveUpperBound, NoConvergence };

struct IVResult {
  double sigma;
  IVStatus status;
  int iterations;  // loop iterations (European: Newton/bisection steps; American: Brent steps)
};

// Implied volatility of `price` for the option `spec` at spot S, rate r, yield q (continuous).
// European: safeguarded Newton on the Black-Scholes price, bracket [1e-4, 5], Corrado-Miller start,
// bisection whenever a Newton step leaves the bracket, vega < 1e-8, or the step fails to halve.
// American: Brent's method on binomial_price (AverageNN1, tree_steps steps); the lower end of the
// bracket is raised above |r-q| sqrt(T/tree_steps) so that the risk-neutral probability stays in
// (0,1) and the tree never throws. tol is the absolute tolerance in sigma.
// Throws std::invalid_argument for S, K, T <= 0, a non-finite price, tol <= 0, max_iter <= 0 or
// tree_steps == 0. Never returns inf or a negative sigma.
IVResult implied_vol(double price, const OptionSpec& spec, double S, double r, double q, double tol = 1e-10,
                     int max_iter = 100, std::size_t tree_steps = 500);

}  // namespace optlib
