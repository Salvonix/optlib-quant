import math

import pytest

import optlib
from optlib import ExerciseStyle, MarketData, OptionSpec, OptionType, TreeConfig, TreeSmoothing

Eu, Am = ExerciseStyle.European, ExerciseStyle.American
MKT = MarketData(100.0, 0.05, 0.02, 0.2)


def test_european_close_to_black_scholes_with_smoothing():
    # O(1/N) error: at N=2000 raw < 5e-3, smoothed < 1e-3 (measured ~1.3e-3 / 2e-4 / 3e-4).
    for t in (OptionType.Call, OptionType.Put):
        for K in (80.0, 100.0, 125.0):
            sp = OptionSpec(t, Eu, K, 2.0)
            bs = optlib.bs_price(sp, MKT).price
            for sm, tol in ((TreeSmoothing.None_, 5e-3), (TreeSmoothing.AverageNN1, 1e-3),
                            (TreeSmoothing.Richardson, 1e-3)):
                tr = optlib.binomial_price(sp, MKT, TreeConfig(n_steps=2000, smoothing=sm))
                assert abs(tr.price - bs) < tol


def test_defaults_and_greeks_nan():
    cfg = TreeConfig()
    assert cfg.n_steps == 500 and cfg.smoothing == TreeSmoothing.None_
    res = optlib.binomial_price(OptionSpec(OptionType.Put, Eu, 100.0, 1.0), MKT)
    assert math.isnan(res.greeks.vega) and math.isnan(res.greeks.rho)
    assert not math.isnan(res.greeks.delta) and res.std_error == 0.0


def test_american_dominates_and_boundary():
    sp = OptionSpec(OptionType.Put, Am, 100.0, 1.0)
    eu = OptionSpec(OptionType.Put, Eu, 100.0, 1.0)
    cfg = TreeConfig(n_steps=300)
    assert optlib.binomial_price(sp, MKT, cfg).price > optlib.binomial_price(eu, MKT, cfg).price
    b = optlib.exercise_boundary(sp, MKT, 300)
    ts = [x[0] for x in b]
    ss = [x[1] for x in b]
    assert ts == sorted(ts) and ss == sorted(ss) and max(ss) < 100.0


def test_errors_are_value_errors():
    sp = OptionSpec(OptionType.Call, Eu, 100.0, 1.0)
    with pytest.raises(ValueError):
        optlib.binomial_price(sp, MKT, TreeConfig(n_steps=0))
    with pytest.raises(ValueError, match="probability"):
        optlib.binomial_price(sp, MarketData(100.0, 0.5, 0.0, 0.01), TreeConfig(n_steps=10))
    with pytest.raises(ValueError):
        optlib.exercise_boundary(sp, MKT, 100)
