import math

import pytest

import optlib
from optlib import ExerciseStyle, MarketData, MCConfig, OptionSpec, OptionType

Eu = ExerciseStyle.European
MKT = MarketData(100.0, 0.05, 0.02, 0.2)


def spec(t=OptionType.Call, K=100.0, T=1.0):
    return OptionSpec(t, Eu, K, T)


def test_price_within_4se_of_black_scholes():
    # CLT: MC error is ~N(0, SE^2); 4 SE is the stated tolerance (seed fixed => deterministic).
    for t in (OptionType.Call, OptionType.Put):
        for K in (80.0, 100.0, 125.0):
            for T in (0.25, 2.0):
                for anti, cv in ((False, False), (True, False), (False, True)):
                    cfg = MCConfig(n_paths=100000, seed=42, antithetic=anti, control_variate=cv)
                    mc = optlib.mc_price(spec(t, K, T), MKT, cfg)
                    bs = optlib.bs_price(spec(t, K, T), MKT)
                    assert abs(mc.price - bs.price) < 4 * mc.std_error


def test_greeks_within_4se_and_theta_rho_nan():
    for t in (OptionType.Call, OptionType.Put):
        cfg = MCConfig(n_paths=200000)
        mc = optlib.mc_price(spec(t, 110.0, 0.5), MKT, cfg)
        se = optlib.mc_greeks_se(spec(t, 110.0, 0.5), MKT, cfg)
        bs = optlib.bs_price(spec(t, 110.0, 0.5), MKT)
        assert abs(mc.greeks.delta - bs.greeks.delta) < 4 * se.delta
        assert abs(mc.greeks.gamma - bs.greeks.gamma) < 4 * se.gamma
        assert abs(mc.greeks.vega - bs.greeks.vega) < 4 * se.vega
        assert math.isnan(mc.greeks.theta) and math.isnan(mc.greeks.rho)


def test_defaults_and_reproducibility():
    c = MCConfig()
    assert (c.n_paths, c.seed, c.antithetic, c.control_variate) == (100000, 42, True, False)
    a = optlib.mc_price(spec(), MKT, MCConfig(seed=1)).price
    assert a == optlib.mc_price(spec(), MKT, MCConfig(seed=1)).price
    assert a != optlib.mc_price(spec(), MKT, MCConfig(seed=2)).price
    assert optlib.mc_price(spec(), MKT).std_error > 0  # default config argument


def test_variance_reduction_lowers_se():
    base = optlib.mc_price(spec(), MKT, MCConfig(antithetic=False)).std_error
    assert optlib.mc_price(spec(), MKT, MCConfig(antithetic=True)).std_error < base
    assert optlib.mc_price(spec(), MKT, MCConfig(antithetic=False, control_variate=True)).std_error < base


def test_errors_surface_as_value_error():
    with pytest.raises(ValueError):
        optlib.mc_price(spec(), MKT, MCConfig(n_paths=1001, antithetic=True))
    with pytest.raises(ValueError):
        optlib.mc_price(OptionSpec(OptionType.Put, ExerciseStyle.American, 100.0, 1.0), MKT)
    with pytest.raises(ValueError):
        optlib.mc_greeks_se(OptionSpec(OptionType.Put, ExerciseStyle.American, 100.0, 1.0), MKT)
