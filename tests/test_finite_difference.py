import math

import pytest

import optlib
from optlib import ExerciseStyle, FDConfig, MarketData, OptionSpec, OptionType, TreeConfig, TreeSmoothing

Eu, Am = ExerciseStyle.European, ExerciseStyle.American
MKT = MarketData(100.0, 0.05, 0.02, 0.2)


def test_defaults():
    c = FDConfig()
    assert (c.n_space, c.n_time, c.width_sd, c.rannacher_steps) == (400, 200, 5.0, 2)
    assert (c.psor_omega, c.psor_tol, c.psor_max_iter) == (1.2, 1e-10, 10000)


def test_european_close_to_black_scholes():
    # O(dx^2 + dt^2): bound 1e-3 at the defaults (measured worst 8.0e-4, ATM T = 2); Greeks NaN where not provided.
    for t in (OptionType.Call, OptionType.Put):
        for K in (80.0, 100.0, 125.0):
            for T in (0.25, 2.0):
                sp = OptionSpec(t, Eu, K, T)
                res = optlib.fd_price(sp, MKT)
                assert abs(res.price - optlib.bs_price(sp, MKT).price) < 1e-3
                assert math.isnan(res.greeks.vega) and math.isnan(res.greeks.rho)
                assert res.std_error == 0.0


def test_second_order():
    # halving dx and dt divides the O(dx^2 + dt^2) error by ~4 (band [3, 5])
    sp = OptionSpec(OptionType.Call, Eu, 100.0, 1.0)
    bs = optlib.bs_price(sp, MKT).price
    e = [abs(optlib.fd_price(sp, MKT, FDConfig(n_space=n, n_time=n // 2)).price - bs) for n in (200, 400, 800)]
    assert 3.0 <= e[0] / e[1] <= 5.0 and 3.0 <= e[1] / e[2] <= 5.0


def test_american_put_vs_tree():
    # tree (averaged, N = 5000) error < 1e-4, FD (1600 x 800) ~ 1e-4: bound 2e-3
    sp = OptionSpec(OptionType.Put, Am, 110.0, 1.0)
    tree = optlib.binomial_price(sp, MKT, TreeConfig(n_steps=5000, smoothing=TreeSmoothing.AverageNN1)).price
    fd = optlib.fd_price(sp, MKT, FDConfig(n_space=1600, n_time=800)).price
    assert abs(fd - tree) < 2e-3


def test_american_call_no_dividend_equals_european():
    # the projection never binds: same linear systems up to PSOR tolerance (1e-10 per step)
    m = MarketData(100.0, 0.05, 0.0, 0.2)
    am = optlib.fd_price(OptionSpec(OptionType.Call, Am, 100.0, 1.0), m).price
    eu = optlib.fd_price(OptionSpec(OptionType.Call, Eu, 100.0, 1.0), m).price
    assert abs(am - eu) < 1e-6


def test_grid_placement_robust():
    # S0 off the strike node and T = 0.01 (half-width floored at 0.5): O(dx^2) error, bound 5e-3
    m = MarketData(100.37, 0.05, 0.02, 0.2)
    for t in (OptionType.Call, OptionType.Put):
        sp = OptionSpec(t, Eu, 100.0, 0.01)
        res = optlib.fd_price(sp, m)
        assert abs(res.price - optlib.bs_price(sp, m).price) < 5e-3
        assert all(math.isfinite(x) for x in (res.greeks.delta, res.greeks.gamma, res.greeks.theta))


def test_errors():
    sp = OptionSpec(OptionType.Put, Am, 100.0, 1.0)
    with pytest.raises(RuntimeError, match="PSOR"):
        optlib.fd_price(sp, MKT, FDConfig(psor_max_iter=1))
    with pytest.raises(ValueError):
        optlib.fd_price(sp, MKT, FDConfig(n_space=401))
    with pytest.raises(ValueError):
        optlib.fd_price(sp, MKT, FDConfig(psor_omega=2.0))
    with pytest.raises(ValueError):
        optlib.fd_price(OptionSpec(OptionType.Put, Am, 100.0, 0.0), MKT)
