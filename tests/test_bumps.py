import math

import pytest

import optlib
from optlib import (ExerciseStyle, MarketData, MCConfig, OptionSpec, OptionType, TreeConfig,
                    bump_greeks, optimal_h)

Eu = ExerciseStyle.European
MKT = MarketData(100.0, 0.05, 0.02, 0.2)
GRID = [(t, K, T) for t in (OptionType.Call, OptionType.Put) for K in (80.0, 100.0, 125.0)
        for T in (0.25, 2.0)]  # the 12-case grid


def bs(spec, mkt):
    return optlib.bs_price(spec, mkt).price


def test_optimal_h_formulas():
    eps = 2.220446049250313e-16
    assert optimal_h(100.0, 1) == pytest.approx(eps ** (1 / 3) * 100.0, rel=1e-14)
    assert optimal_h(0.2, 1) == pytest.approx(eps ** (1 / 3), rel=1e-14)  # max(|x|, 1) = 1
    assert optimal_h(-50.0, 2) == pytest.approx(eps ** 0.25 * 50.0, rel=1e-14)
    with pytest.raises(ValueError):
        optimal_h(1.0, 3)


def test_bs_bumps_match_analytic_on_grid():
    # Central difference truncation ~ (h^2/6) f''' with h = eps^(1/3) max(|x|,1) is ~1e-11 relative;
    # roundoff ~ eps |V| / h ~ 1e-10. So 1e-7 (gamma: second difference, 1e-5) is conservative.
    for t, K, T in GRID:
        sp = OptionSpec(t, Eu, K, T)
        ref = optlib.bs_price(sp, MKT).greeks
        got = bump_greeks(bs, sp, MKT)
        assert set(got) == {"delta", "gamma", "vega", "theta", "rho"}
        for k in ("delta", "vega", "theta", "rho"):
            assert got[k] == pytest.approx(getattr(ref, k), rel=1e-7), (t, K, T, k)
        assert got["gamma"] == pytest.approx(ref.gamma, rel=1e-5), (t, K, T)


def test_tiny_step_is_dominated_by_roundoff():
    # h = 1e-12 S: roundoff eps V/h ~ 2e-16*10/1e-10 = 2e-5 versus ~1e-11 at the optimal h.
    sp = OptionSpec(OptionType.Call, Eu, 100.0, 1.0)
    ref = optlib.bs_price(sp, MKT).greeks.delta
    e_opt = abs(bump_greeks(bs, sp, MKT)["delta"] - ref)
    e_tiny = abs(bump_greeks(bs, sp, MKT, h={"S": 1e-12 * 100.0})["delta"] - ref)
    assert e_tiny >= 100 * e_opt


def test_mc_common_random_numbers():
    # Same seed for the up and down prices => paths are identical, the difference is a pathwise
    # derivative with variance ~ that of the pathwise delta estimator: error within 4 SE of the
    # library's own MC delta standard error.
    cfg = MCConfig(n_paths=200000, seed=7)

    def mc(sp, mk):
        return optlib.mc_price(sp, mk, cfg).price

    for t in (OptionType.Call, OptionType.Put):
        sp = OptionSpec(t, Eu, 100.0, 1.0)
        ref = optlib.bs_price(sp, MKT).greeks.delta
        se = optlib.mc_greeks_se(sp, MKT, cfg).delta
        got = bump_greeks(mc, sp, MKT)["delta"]
        assert abs(got - ref) < 4 * se


def test_mc_without_crn_is_useless():
    # Independent seeds: Var of (V+ - V-)/2h ~ 2 sd(V)^2/(4h^2) is astronomically large.
    cfg_n = [0]

    def mc(sp, mk):
        cfg_n[0] += 1
        return optlib.mc_price(sp, mk, MCConfig(n_paths=20000, seed=cfg_n[0])).price

    sp = OptionSpec(OptionType.Call, Eu, 100.0, 1.0)
    ref = optlib.bs_price(sp, MKT).greeks.delta
    assert abs(bump_greeks(mc, sp, MKT)["delta"] - ref) > 1.0


def test_theta_near_expiry_one_sided():
    sp = OptionSpec(OptionType.Call, Eu, 100.0, 1e-3)
    g = bump_greeks(bs, sp, MKT, h={"T": 1e-2})  # T - h <= 0 -> one-sided
    assert all(math.isfinite(v) for v in g.values())
    ref = optlib.bs_price(sp, MKT).greeks.theta
    # second-order one-sided step with h = 1e-2 >> T: only an O(h^2) agreement is expected
    assert g["theta"] == pytest.approx(ref, rel=0.5)


def test_one_sided_theta_is_exact_for_quadratics():
    # The second-order one-sided formula differentiates any quadratic in T exactly, so for
    # V = 3 T^2 + T the theta is -(6T + 1) up to roundoff (~1e-15), with h > T forcing one-sided.
    sp = OptionSpec(OptionType.Put, Eu, 100.0, 0.3)
    g = bump_greeks(lambda s, m: 3 * s.T ** 2 + s.T, sp, MKT, h={"T": 0.5})
    assert g["theta"] == pytest.approx(-(6 * 0.3 + 1), abs=1e-12)


def test_works_on_lattice_pricer():
    sp = OptionSpec(OptionType.Put, Eu, 100.0, 1.0)

    def tree(s, m):
        return optlib.binomial_price(s, m, TreeConfig(n_steps=400)).price

    g = bump_greeks(tree, sp, MKT, h={"S": 1.0, "sigma": 1e-2, "r": 1e-2, "T": 0.05})
    ref = optlib.bs_price(sp, MKT).greeks
    assert g["delta"] == pytest.approx(ref.delta, abs=5e-3)
    assert g["vega"] == pytest.approx(ref.vega, rel=2e-2)


def test_s_gamma_step_is_independent_of_delta_step():
    sp = OptionSpec(OptionType.Call, Eu, 100.0, 1.0)
    x, y = 0.5, 0.2
    g = bump_greeks(bs, sp, MKT, h={"S": y, "S_gamma": x})
    v = lambda S: bs(sp, MarketData(S, 0.05, 0.02, 0.2))
    assert g["gamma"] == pytest.approx((v(100.0 + x) - 2 * v(100.0) + v(100.0 - x)) / x**2, rel=1e-12)
    assert g["delta"] == pytest.approx((v(100.0 + y) - v(100.0 - y)) / (2 * y), rel=1e-12)
