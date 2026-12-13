"""Bump-and-reprice Greeks by finite differences, for any pricer ``(spec, mkt) -> float``.

All Greeks are central differences (see docs/theory/05-greeks-and-bumping.md):

    delta = (V(S+h) - V(S-h)) / 2h
    gamma = (V(S+h) - 2 V(S) + V(S-h)) / h^2
    vega  = (V(sigma+h) - V(sigma-h)) / 2h
    rho   = (V(r+h) - V(r-h)) / 2h
    theta = -(V(T+h) - V(T-h)) / 2h        (theta = dV/dt = -dV/dT)

If T - h <= 0 the theta step cannot go backwards; the second-order one-sided formula
theta = -(-3 V(T) + 4 V(T+h) - V(T+2h)) / 2h is used instead.
"""
from __future__ import annotations

import math
import sys
from typing import Callable, Dict, Optional

from ._core import MarketData, OptionSpec

_EPS = sys.float_info.epsilon


def optimal_h(x: float, order: int) -> float:
    """Error-minimising bump for a derivative of the given order (1 or 2) at x.

    eps is machine epsilon. order 1: eps^(1/3) max(|x|, 1); order 2: eps^(1/4) max(|x|, 1).
    """
    if order == 1:
        p = 1.0 / 3.0
    elif order == 2:
        p = 0.25
    else:
        raise ValueError("order must be 1 or 2")
    return _EPS ** p * max(abs(x), 1.0)


def bump_greeks(pricer: Callable[[OptionSpec, MarketData], float], spec: OptionSpec,
                mkt: MarketData, h: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Greeks of ``pricer`` by bump-and-reprice.

    ``h`` may contain the keys "S" (delta, and gamma unless "S_gamma" is given), "S_gamma",
    "sigma", "r", "T"; missing steps default to :func:`optimal_h`. New OptionSpec / MarketData
    objects are built for every bump. A step larger than sigma (or S) makes the lower point invalid,
    so the pricer raises ValueError; pass a smaller step for very low sigma or S. For a Monte Carlo pricer, ``pricer`` must use the same
    seed on every call (common random numbers).
    """
    h = dict(h or {})
    S, r, q, sg, K, T = mkt.S, mkt.r, mkt.q, mkt.sigma, spec.K, spec.T
    hs = h.get("S", optimal_h(S, 1))
    hs2 = h.get("S_gamma", h.get("S", optimal_h(S, 2)))
    hsg = h.get("sigma", optimal_h(sg, 1))
    hr = h.get("r", optimal_h(r, 1))
    ht = h.get("T", optimal_h(T, 1))

    def v(Sx=S, rx=r, sgx=sg, Tx=T) -> float:
        return float(pricer(OptionSpec(spec.type, spec.style, K, Tx),
                            MarketData(Sx, rx, q, sgx)))

    v0 = v()
    delta = (v(Sx=S + hs) - v(Sx=S - hs)) / (2 * hs)
    gamma = (v(Sx=S + hs2) - 2 * v0 + v(Sx=S - hs2)) / (hs2 * hs2)
    vega = (v(sgx=sg + hsg) - v(sgx=sg - hsg)) / (2 * hsg)
    rho = (v(rx=r + hr) - v(rx=r - hr)) / (2 * hr)
    if T - ht > 0:
        theta = -(v(Tx=T + ht) - v(Tx=T - ht)) / (2 * ht)
    else:
        theta = -(-3 * v0 + 4 * v(Tx=T + ht) - v(Tx=T + 2 * ht)) / (2 * ht)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}
