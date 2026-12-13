#include "optlib/finite_difference.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace optlib {

namespace {

void check_config(const FDConfig& c) {
  if (c.n_space < 4 || c.n_space % 2 != 0)
    throw std::invalid_argument("fd_price: n_space must be an even number >= 4 (S0 is the centre node)");
  if (c.n_time < 2) throw std::invalid_argument("fd_price: n_time must be >= 2");
  if (!(c.width_sd > 0.0) || !std::isfinite(c.width_sd))
    throw std::invalid_argument("fd_price: width_sd must be positive and finite");
  if (!(c.psor_omega > 0.0 && c.psor_omega < 2.0))
    throw std::invalid_argument("fd_price: psor_omega must lie in (0, 2)");
  if (!(c.psor_tol > 0.0)) throw std::invalid_argument("fd_price: psor_tol must be positive");
  if (c.psor_max_iter == 0) throw std::invalid_argument("fd_price: psor_max_iter must be >= 1");
}

double payoff(OptionType t, double S, double K) {
  return t == OptionType::Call ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
}

// The spatial operator L V_j = a V_{j-1} + b V_j + c V_{j+1} approximating
// (sigma^2/2) V_xx + nu V_x - r V, nu = r - q - sigma^2/2. Central differences when they keep a, c >= 0
// (|nu| dx <= sigma^2, the usual case); otherwise the convection term is upwinded so that a, c >= 0
// still (only for near-zero sigma). In both cases b = -a - c - r.
struct Stencil {
  double a, b, c;
};

Stencil make_stencil(double sigma, double nu, double r, double dx) {
  const double alpha = 0.5 * sigma * sigma / (dx * dx);
  const double beta = 0.5 * nu / dx;
  Stencil s;
  if (alpha >= std::fabs(beta)) {
    s.a = alpha - beta;
    s.c = alpha + beta;
  } else {
    s.a = alpha + std::max(-nu, 0.0) / dx;
    s.c = alpha + std::max(nu, 0.0) / dx;
  }
  s.b = -s.a - s.c - r;
  return s;
}

class Solver {
 public:
  Solver(const OptionSpec& spec, const MarketData& mkt, const FDConfig& cfg)
      : spec_(spec), mkt_(mkt), cfg_(cfg), M_(cfg.n_space) {
    const double half = std::max(cfg.width_sd * mkt.sigma * std::sqrt(spec.T), 0.5);
    dx_ = 2.0 * half / static_cast<double>(M_);
    const double x0 = std::log(mkt.S);
    S_.resize(M_ + 1);
    g_.resize(M_ + 1);
    for (std::size_t j = 0; j <= M_; ++j) {
      // S0 = exp(x0) exactly at the centre node j = M/2.
      const double k = static_cast<double>(j) - static_cast<double>(M_ / 2);
      S_[j] = j == M_ / 2 ? mkt.S : std::exp(x0 + k * dx_);
      g_[j] = payoff(spec.type, S_[j], spec.K);
    }
    st_ = make_stencil(mkt.sigma, mkt.r - mkt.q - 0.5 * mkt.sigma * mkt.sigma, mkt.r, dx_);
    american_ = spec.style == ExerciseStyle::American;
    rhs_.resize(M_ + 1);
    cp_.resize(M_ + 1);
    dp_.resize(M_ + 1);
  }

  PricingResult run() {
    const std::size_t N = cfg_.n_time;
    const double dt = spec_.T / static_cast<double>(N);
    std::vector<double> V = g_;
    const std::size_t c = M_ / 2;
    // Centre values at tau = T - dt and T - 2 dt (calendar t = dt and 2 dt) for theta. After step n
    // the solution is at tau = (n + 1) dt; tau = 0 (n_time = 2) is the payoff itself.
    double v1 = g_[c], v2 = g_[c];
    for (std::size_t n = 0; n < N; ++n) {
      const double tau0 = static_cast<double>(n) * dt;
      if (n < cfg_.rannacher_steps) {
        step(V, tau0, 0.5 * dt, 1.0);
        step(V, tau0 + 0.5 * dt, 0.5 * dt, 1.0);
      } else {
        step(V, tau0, dt, 0.5);
      }
      if (n + 3 == N) v2 = V[c];
      if (n + 2 == N) v1 = V[c];
    }
    PricingResult res;
    res.price = V[c];
    const double Vx = (V[c + 1] - V[c - 1]) / (2.0 * dx_);
    const double Vxx = (V[c + 1] - 2.0 * V[c] + V[c - 1]) / (dx_ * dx_);
    const double S0 = mkt_.S;
    // V_S = V_x / S and V_SS = (V_xx - V_x) / S^2 (chain rule for x = ln S).
    res.greeks.delta = Vx / S0;
    res.greeks.gamma = (Vxx - Vx) / (S0 * S0);
    // Second-order one-sided difference in calendar time: dV/dt(0) = (-3 V(0) + 4 V(dt) - V(2 dt)) / (2 dt).
    res.greeks.theta = (-3.0 * V[c] + 4.0 * v1 - v2) / (2.0 * dt);
    return res;
  }

 private:
  // Boundary values at time-to-expiry tau: discounted asymptotes (floored at 0), and at least the
  // payoff for American exercise.
  void boundaries(double tau, double& lo, double& hi) const {
    const double dq = std::exp(-mkt_.q * tau), dr = std::exp(-mkt_.r * tau);
    const double K = spec_.K;
    if (spec_.type == OptionType::Call) {
      lo = 0.0;
      hi = std::max(S_[M_] * dq - K * dr, 0.0);
    } else {
      lo = std::max(K * dr - S_[0] * dq, 0.0);
      hi = 0.0;
    }
    if (american_) {
      lo = std::max(lo, g_[0]);
      hi = std::max(hi, g_[M_]);
    }
  }

  // One theta-scheme step from tau to tau + h: (I - theta h L) V_new = (I + (1 - theta) h L) V_old.
  void step(std::vector<double>& V, double tau, double h, double theta) {
    const Stencil& s = st_;
    const double e = (1.0 - theta) * h;
    for (std::size_t j = 1; j < M_; ++j)
      rhs_[j] = V[j] + e * (s.a * V[j - 1] + s.b * V[j] + s.c * V[j + 1]);
    double lo, hi;
    boundaries(tau + h, lo, hi);
    V[0] = lo;
    V[M_] = hi;
    const double l = -theta * h * s.a, d = 1.0 - theta * h * s.b, u = -theta * h * s.c;
    // European: one Thomas solve. American: PSOR, started from the unconstrained solution projected
    // onto the payoff, which is already exact deep in the continuation region.
    thomas(V, l, d, u);
    if (american_) psor(V, l, d, u);
  }

  // Thomas algorithm for the constant-coefficient tridiagonal system on the interior nodes, with
  // the boundary values V[0], V[M] already in place. rhs_ is left unchanged.
  void thomas(std::vector<double>& V, double l, double d, double u) {
    cp_[1] = u / d;
    dp_[1] = (rhs_[1] - l * V[0]) / d;
    for (std::size_t j = 2; j < M_; ++j) {
      const double m = d - l * cp_[j - 1];
      cp_[j] = u / m;
      const double rj = j == M_ - 1 ? rhs_[j] - u * V[M_] : rhs_[j];
      dp_[j] = (rj - l * dp_[j - 1]) / m;
    }
    V[M_ - 1] = dp_[M_ - 1];
    for (std::size_t j = M_ - 1; j-- > 1;) V[j] = dp_[j] - cp_[j] * V[j + 1];
  }

  // Projected SOR for the linear complementarity problem
  //   A V >= rhs,  V >= g,  (V - g) . (A V - rhs) = 0,
  // started from max(V, g). Converges for omega in (0, 2) from any start (note 04, section 6).
  void psor(std::vector<double>& V, double l, double d, double u) {
    const double w = cfg_.psor_omega;
    for (std::size_t j = 1; j < M_; ++j) V[j] = std::max(V[j], g_[j]);
    double change = 0.0;
    for (std::size_t it = 0; it < cfg_.psor_max_iter; ++it) {
      change = 0.0;
      for (std::size_t j = 1; j < M_; ++j) {
        const double y = (rhs_[j] - l * V[j - 1] - u * V[j + 1]) / d;
        const double v = std::max(g_[j], V[j] + w * (y - V[j]));
        change = std::max(change, std::fabs(v - V[j]));
        V[j] = v;
      }
      if (change < cfg_.psor_tol) return;
    }
    std::ostringstream os;
    os << "fd_price: PSOR did not converge within psor_max_iter = " << cfg_.psor_max_iter
       << " sweeps (last max change " << change << ", psor_tol " << cfg_.psor_tol << ")";
    throw std::runtime_error(os.str());
  }

  const OptionSpec& spec_;
  const MarketData& mkt_;
  const FDConfig& cfg_;
  std::size_t M_;
  double dx_ = 0.0;
  Stencil st_{};
  bool american_ = false;
  std::vector<double> S_, g_, rhs_, cp_, dp_;
};

}  // namespace

PricingResult fd_price(const OptionSpec& spec, const MarketData& mkt, const FDConfig& cfg) {
  validate(spec, mkt);
  check_config(cfg);
  return Solver(spec, mkt, cfg).run();
}

}  // namespace optlib
