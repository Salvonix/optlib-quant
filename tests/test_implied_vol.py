import math

import pytest

import optlib
from optlib import (ExerciseStyle, IVStatus, MarketData, OptionSpec, OptionType, TreeConfig,
                    TreeSmoothing)

Eu, Am = ExerciseStyle.European, ExerciseStyle.American
Call, Put = OptionType.Call, OptionType.Put
S0, R0, Q0 = 100.0, 0.05, 0.02


def bs(spec, sigma):
    return optlib.bs_price(spec, MarketData(S0, R0, Q0, sigma))


def test_european_round_trip_grid():
    # sigma_hat is exact to ~1e-12 where vega > 1e-6 S; the stated tolerance is 1e-8.
    n = 0
    for t in (Call, Put):
        for sg in (0.05, 0.2, 0.6, 1.5):
            for km in (0.6, 0.9, 1.0, 1.1, 1.6):
                for T in (0.02, 0.5, 3.0):
                    sp = OptionSpec(t, Eu, km * S0, T)
                    res = bs(sp, sg)
                    iv = optlib.implied_vol(res.price, sp, S0, R0, Q0)
                    if res.greeks.vega > 1e-6 * S0:
                        assert iv.status == IVStatus.Ok
                        assert abs(iv.sigma - sg) < 1e-8
                        n += 1
                    elif iv.status != IVStatus.Ok:
                        assert math.isnan(iv.sigma)
    assert n > 90


def test_deep_wing_is_never_inf_negative_or_wrong():
    sp = OptionSpec(Call, Eu, 3.0 * S0, 0.02)
    iv = optlib.implied_vol(bs(sp, 0.2).price, sp, S0, R0, Q0)  # price underflows to 0
    assert iv.status != IVStatus.Ok and math.isnan(iv.sigma)
    sp = OptionSpec(Put, Eu, 0.4 * S0, 0.1)
    p = bs(sp, 0.2).price
    iv = optlib.implied_vol(p, sp, S0, R0, Q0)
    assert iv.status != IVStatus.Ok or (0 < iv.sigma < math.inf and abs(bs(sp, iv.sigma).price - p) <= 1e-6 * p)


def test_status_codes_and_nan_sigma():
    sp = OptionSpec(Call, Eu, 80.0, 1.0)
    low = S0 * math.exp(-Q0) - 80.0 * math.exp(-R0)
    iv = optlib.implied_vol(low - 0.01, sp, S0, R0, Q0)
    assert iv.status == IVStatus.BelowIntrinsic and math.isnan(iv.sigma)
    iv = optlib.implied_vol(S0 * math.exp(-Q0) + 0.01, sp, S0, R0, Q0)
    assert iv.status == IVStatus.AboveUpperBound and math.isnan(iv.sigma)
    assert {IVStatus.Ok, IVStatus.NoConvergence} <= set(IVStatus.__members__.values())


def test_american_put_round_trip():
    sp = OptionSpec(Put, Am, 110.0, 1.0)
    cfg = TreeConfig(n_steps=500, smoothing=TreeSmoothing.AverageNN1)
    p = optlib.binomial_price(sp, MarketData(S0, R0, Q0, 0.3), cfg).price
    iv = optlib.implied_vol(p, sp, S0, R0, Q0)
    assert iv.status == IVStatus.Ok and abs(iv.sigma - 0.3) < 1e-6
    # tree_steps is a keyword argument
    cfg = TreeConfig(n_steps=100, smoothing=TreeSmoothing.AverageNN1)
    p = optlib.binomial_price(sp, MarketData(S0, R0, Q0, 0.3), cfg).price
    iv = optlib.implied_vol(p, sp, S0, R0, Q0, tree_steps=100)
    assert abs(iv.sigma - 0.3) < 1e-6


def test_invalid_inputs_raise_value_error():
    sp = OptionSpec(Call, Eu, 100.0, 1.0)
    with pytest.raises(ValueError):
        optlib.implied_vol(float("nan"), sp, S0, R0, Q0)
    with pytest.raises(ValueError):
        optlib.implied_vol(5.0, OptionSpec(Call, Eu, 100.0, 0.0), S0, R0, Q0)
