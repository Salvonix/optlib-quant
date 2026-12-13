import itertools
import math

import numpy as np
import pytest
from scipy.stats import norm

import optlib
from optlib import ExerciseStyle, MarketData, OptionSpec, OptionType


def ref(is_call, S, K, T, r, q, sg):
    """Independent scipy reference: price, delta, gamma, vega, theta (dV/dt), rho."""
    d1 = (math.log(S / K) + (r - q + 0.5 * sg**2) * T) / (sg * math.sqrt(T))
    d2 = d1 - sg * math.sqrt(T)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    sgn = 1.0 if is_call else -1.0
    price = sgn * (S * dq * norm.cdf(sgn * d1) - K * dr * norm.cdf(sgn * d2))
    delta = sgn * dq * norm.cdf(sgn * d1)
    gamma = dq * norm.pdf(d1) / (S * sg * math.sqrt(T))
    vega = S * dq * norm.pdf(d1) * math.sqrt(T)
    theta = (
        -S * dq * norm.pdf(d1) * sg / (2 * math.sqrt(T))
        - sgn * r * K * dr * norm.cdf(sgn * d2)
        + sgn * q * S * dq * norm.cdf(sgn * d1)
    )
    rho = sgn * K * T * dr * norm.cdf(sgn * d2)
    return price, delta, gamma, vega, theta, rho


@pytest.mark.parametrize("is_call", [True, False])
def test_matches_scipy_reference_grid(is_call):
    K, r, sg = 100.0, 0.04, 0.25
    typ = OptionType.Call if is_call else OptionType.Put
    for moneyness, T, q in itertools.product(
        [0.7, 0.9, 1.0, 1.1, 1.4], [0.1, 0.5, 1.0, 2.0, 5.0], [0.0, 0.02, 0.05]
    ):
        S = moneyness * K
        res = optlib.bs_price(OptionSpec(typ, ExerciseStyle.European, K, T), MarketData(S, r, q, sg))
        got = (res.price, res.greeks.delta, res.greeks.gamma, res.greeks.vega, res.greeks.theta, res.greeks.rho)
        # closed form vs. independent closed form: agreement to roundoff, 1e-12 abs+rel
        np.testing.assert_allclose(got, ref(is_call, S, K, T, r, q, sg), rtol=1e-12, atol=1e-12)
        assert res.std_error == 0.0


def test_sigma_zero_raises_value_error():
    spec = OptionSpec(OptionType.Call, ExerciseStyle.European, 100.0, 1.0)
    with pytest.raises(ValueError):
        optlib.bs_price(spec, MarketData(100.0, 0.05, 0.0, 0.0))


def test_american_raises_value_error():
    spec = OptionSpec(OptionType.Call, ExerciseStyle.American, 100.0, 1.0)
    with pytest.raises(ValueError):
        optlib.bs_price(spec, MarketData(100.0, 0.05, 0.0, 0.2))


def test_non_finite_inputs_raise_value_error():
    spec = OptionSpec(OptionType.Call, ExerciseStyle.European, 100.0, 1.0)
    nan, inf = float("nan"), float("inf")
    for mkt in (MarketData(100.0, nan, 0.0, 0.2), MarketData(100.0, 0.05, nan, 0.2),
                MarketData(nan, 0.05, 0.0, 0.2), MarketData(100.0, 0.05, 0.0, inf)):
        with pytest.raises(ValueError):
            optlib.bs_price(spec, mkt)
    with pytest.raises(ValueError):
        optlib.bs_price(OptionSpec(OptionType.Call, ExerciseStyle.European, 100.0, nan),
                        MarketData(100.0, 0.05, 0.0, 0.2))
    # implied_vol validates the same way: a NaN rate is a ValueError, not a silent NaN sigma
    with pytest.raises(ValueError):
        optlib.implied_vol(10.0, spec, 100.0, nan, 0.0)
