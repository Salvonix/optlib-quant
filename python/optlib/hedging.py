"""Delta hedging on simulated paths: the P&L of a short option hedged at a chosen volatility.

The portfolio is SHORT one European option sold at the implied vol sigma_i, LONG delta shares
(computed at the hedging vol sigma_hedge, dividends reinvested in the stock), and the rest in cash
earning r. It is rebalanced on the path's time grid, settled at T against the payoff, and the
terminal value is discounted to 0. To leading order in the step the discounted P&L is

    (V(sigma_i) - V(sigma_h))(0) + 1/2 sum_k e^{-r t_k} Gamma_h S_k^2 (sigma_h^2 - (dlnS_k)^2 / dt) dt,

which for sigma_h = sigma_i is the gamma-theta P&L 1/2 int e^{-rt} Gamma S^2 (sigma_i^2 - sigma_r^2) dt.
Everything is vectorized over paths; only the time steps are looped. Derivations:
docs/theory/08-hedging-pnl.md.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from ._core import NormalRng, norm_cdf, norm_pdf

_KINDS = ("call", "put")


def bs_vec(S, K, tau, r, q, sigma, kind: str = "call") -> Dict[str, np.ndarray]:
    """Black-Scholes ``price``, ``delta`` and ``gamma`` of a European option, elementwise over numpy arrays.

    ``S`` and ``tau`` (time to expiry) may be arrays or scalars and broadcast together; ``K, r, q, sigma``
    are scalars. Same formulas and ``norm_cdf``/``norm_pdf`` as ``optlib.bs_price``.
    """
    if kind not in _KINDS:
        raise ValueError(f"bs_vec: kind must be 'call' or 'put', got {kind!r}")
    S = np.asarray(S, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if np.any(tau <= 0) or np.any(S <= 0) or K <= 0 or sigma <= 0:
        raise ValueError("bs_vec: S, K, tau and sigma must be positive")
    sqt = np.sqrt(tau)
    sd = sigma * sqt
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / sd
    d2 = d1 - sd
    dq = np.exp(-q * tau)
    dr = np.exp(-r * tau)
    gamma = dq * norm_pdf(d1) / (S * sd)
    if kind == "call":
        N1 = norm_cdf(d1)
        price = S * dq * N1 - K * dr * norm_cdf(d2)
        delta = dq * N1
    else:
        M1 = norm_cdf(-d1)
        price = K * dr * norm_cdf(-d2) - S * dq * M1
        delta = -dq * M1
    return {"price": np.asarray(price, float), "delta": np.asarray(delta, float), "gamma": np.asarray(gamma, float)}


def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, seed) -> np.ndarray:
    """GBM paths ``S_{k+1} = S_k exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z_k)``, shape ``(n_paths, n_steps+1)``.

    Exact in distribution at the grid times. The normals are ``NormalRng(seed).sample(n_paths*n_steps)``,
    laid out path by path (path 0 uses the first ``n_steps`` normals).
    """
    if n_steps < 1 or n_paths < 1 or S0 <= 0 or T <= 0 or sigma < 0:
        raise ValueError("simulate_gbm: need n_steps, n_paths >= 1 and S0, T > 0, sigma >= 0")
    dt = T / n_steps
    z = np.asarray(NormalRng(seed).sample(n_paths * n_steps), dtype=float).reshape(n_paths, n_steps)
    logs = np.empty((n_paths, n_steps + 1))
    logs[:, 0] = 0.0
    np.cumsum((mu - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z, axis=1, out=logs[:, 1:])
    return S0 * np.exp(logs)


def delta_hedge(paths, K, T, r, q, sigma_implied, sigma_hedge, kind: str = "call") -> Dict[str, np.ndarray]:
    """Discounted P&L of a short option sold at ``sigma_implied`` and delta-hedged at ``sigma_hedge``.

    ``paths`` has shape ``(n_paths, N+1)`` with column k the spot at t_k = k T/N; the hedge is rebalanced
    at t_0 .. t_{N-1} and the option settles at t_N = T. Shares held over a step grow by e^{q dt}
    (dividends reinvested); cash grows by e^{r dt}. Returns

    * ``pnl``: e^{-rT} (cash + shares S_T - payoff) per path, starting from cash = premium V(sigma_implied);
    * ``gamma_pnl``: (V_i - V_h)(0) + 1/2 sum_k e^{-r t_k} Gamma_h(t_k, S_k) S_k^2 (sigma_hedge^2 dt - (ln S_{k+1}/S_k)^2),
      the leading-order pathwise value of ``pnl`` (for sigma_hedge = sigma_implied the first term is 0);
    * ``premium``: V(sigma_implied) at t_0 per path.
    """
    S = np.asarray(paths, dtype=float)
    if S.ndim != 2 or S.shape[1] < 2:
        raise ValueError("delta_hedge: paths must have shape (n_paths, n_steps + 1) with n_steps >= 1")
    if np.any(S <= 0):
        raise ValueError("delta_hedge: spot must be positive")
    N = S.shape[1] - 1
    dt = T / N
    gr, gq = math.exp(r * dt), math.exp(q * dt)

    premium = bs_vec(S[:, 0], K, T, r, q, sigma_implied, kind)["price"]
    cash = premium.copy()
    shares = np.zeros(S.shape[0])
    # constant V_i - V_h at t_0 (exactly 0 when the two vols are equal)
    gamma_pnl = premium - bs_vec(S[:, 0], K, T, r, q, sigma_hedge, kind)["price"]
    for k in range(N):
        tk = k * dt
        g = bs_vec(S[:, k], K, T - tk, r, q, sigma_hedge, kind)
        cash -= (g["delta"] - shares) * S[:, k]       # self-financing rebalance at t_k
        shares = g["delta"] * gq                       # dividends over (t_k, t_k+1] bought as stock
        cash *= gr
        x = np.log(S[:, k + 1] / S[:, k])
        gamma_pnl += 0.5 * math.exp(-r * tk) * g["gamma"] * S[:, k] ** 2 * (sigma_hedge ** 2 * dt - x * x)
    ST = S[:, N]
    payoff = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
    pnl = math.exp(-r * T) * (cash + shares * ST - payoff)
    return {"pnl": pnl, "gamma_pnl": gamma_pnl, "premium": premium}
