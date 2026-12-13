#pragma once
#include <cstddef>

#include "optlib/types.hpp"

namespace optlib {

// Crank-Nicolson finite-difference grid in x = ln S (note 04).
//  n_space         : number of space intervals (even, >= 4); S0 is the centre node.
//  n_time          : number of time steps (>= 2).
//  width_sd        : half-width of the grid in ln S is max(width_sd * sigma * sqrt(T), 0.5).
//  rannacher_steps : the first rannacher_steps time steps (from expiry) are each replaced by two
//                    implicit-Euler half-steps (0 = plain Crank-Nicolson).
//  psor_*          : projected SOR for American exercise: relaxation omega in (0, 2), stopping rule
//                    max |change| < psor_tol, and at most psor_max_iter sweeps per time step.
struct FDConfig {
  std::size_t n_space = 400;
  std::size_t n_time = 200;
  double width_sd = 5.0;
  std::size_t rannacher_steps = 2;
  double psor_omega = 1.2;
  double psor_tol = 1e-10;
  std::size_t psor_max_iter = 10000;
};

// Finite-difference price (European or American) with delta and gamma from central differences at
// S0 and theta (dV/dt per year) from the first two time steps; vega and rho stay NaN; std_error 0.
// Throws std::invalid_argument for invalid inputs or configuration, std::runtime_error if PSOR
// does not converge within psor_max_iter sweeps.
PricingResult fd_price(const OptionSpec& spec, const MarketData& mkt, const FDConfig& cfg = {});

}  // namespace optlib
