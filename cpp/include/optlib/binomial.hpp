#pragma once
#include <cstddef>
#include <utility>
#include <vector>

#include "optlib/types.hpp"

namespace optlib {

// How the raw Cox-Ross-Rubinstein (CRR) price is post-processed.
//  None       : the N-step tree value (O(1/N) error with an odd/even oscillation).
//  AverageNN1 : 0.5 (V_N + V_{N+1}); damps the oscillation (note 03, section 4).
//  Richardson : 2 A_{2N} - A_N with A_M = AverageNN1 value on M steps (cancels the smooth 1/N term
//               after the oscillation has been averaged out; note 03, section 5).
enum class TreeSmoothing { None, AverageNN1, Richardson };

struct TreeConfig {
  std::size_t n_steps = 500;  // N >= 1
  TreeSmoothing smoothing = TreeSmoothing::None;
};

// CRR tree, European or American. Fills delta and gamma (nodes of steps 1 and 2) and theta
// ((V_{2,mid} - V_0)/(2 dt), per year); vega and rho stay NaN; std_error is 0. With smoothing the
// same combination is applied to every field. Throws std::invalid_argument for n_steps == 0, for
// invalid inputs, and if the risk-neutral probability p is not in (0, 1).
PricingResult binomial_price(const OptionSpec& spec, const MarketData& mkt, const TreeConfig& cfg = {});

// Early-exercise boundary of an American option on an n_steps tree, as (t, S*) pairs with t
// increasing. Put: S* = highest stock price at which exercise is strictly optimal (exercise for
// S <= S*), made non-decreasing in t. Call: lowest such price (exercise for S >= S*), made
// non-increasing in t. Times at which no node is exercised are omitted (so the result is empty if
// early exercise is never optimal, e.g. a call with q = 0). Throws std::invalid_argument for a
// European option.
std::vector<std::pair<double, double>> exercise_boundary(const OptionSpec& spec, const MarketData& mkt,
                                                         std::size_t n_steps);

}  // namespace optlib
