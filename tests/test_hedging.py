"""Tests for optlib.hedging: vectorized Black-Scholes, GBM paths and the delta-hedging P&L.

Monte Carlo tolerances are 4 standard errors of the quantity tested (the SE is computed from the same
sample). The portfolio is SHORT one option sold at sigma_i, long delta shares (dividends reinvested),
cash at r; the P&L is valued at T and discounted to 0. Derivations: docs/theory/08-hedging-pnl.md.
"""
import math

import numpy as np
import pytest

import optlib
from optlib import ExerciseStyle, MarketData, OptionSpec, OptionType
from optlib.hedging import bs_vec, delta_hedge, simulate_gbm

# SPY-like generic point: q != 0, K != S0, T != 1, drift mu != r (the P&L must not depend on mu).
S0, K0, T0, R0, Q0, MU = 100.0, 105.0, 0.5, 0.04, 0.013, 0.09
SIG_I = 0.2


def bs_ref(kind, S, K, T, r, q, sg):
    t = OptionType.Call if kind == "call" else OptionType.Put
    return optlib.bs_price(OptionSpec(t, ExerciseStyle.European, K, T), MarketData(S, r, q, sg))


def mean_se(x):
    return float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(len(x)))


def test_bs_vec_matches_bs_price_at_random_points():
    # Same closed form as the C++ pricer, evaluated with the same norm_cdf/norm_pdf: only the order of
    # floating-point operations may differ, so agreement is at roundoff level (1e-12, scaled by max(1, |x|)).
    rng = np.random.default_rng(7)
    S = rng.uniform(50, 150, 20); K = rng.uniform(60, 140, 20); tau = rng.uniform(0.02, 3.0, 20)
    r = rng.uniform(-0.01, 0.08, 20); q = rng.uniform(0.0, 0.05, 20); sg = rng.uniform(0.05, 0.8, 20)
    for kind in ("call", "put"):
        for i in range(20):
            got = bs_vec(np.array([S[i]]), K[i], np.array([tau[i]]), r[i], q[i], sg[i], kind)
            ref = bs_ref(kind, S[i], K[i], tau[i], r[i], q[i], sg[i])
            for key, val in (("price", ref.price), ("delta", ref.greeks.delta), ("gamma", ref.greeks.gamma)):
                assert abs(got[key][0] - val) <= 1e-12 * max(1.0, abs(val)), (kind, i, key)


def test_bs_vec_rejects_bad_inputs():
    with pytest.raises(ValueError):
        bs_vec(np.array([100.0]), 100.0, np.array([0.0]), 0.0, 0.0, 0.2)
    with pytest.raises(ValueError):
        bs_vec(np.array([100.0]), 100.0, np.array([1.0]), 0.0, 0.0, 0.2, kind="straddle")


def test_simulate_gbm_shape_seed_and_moments():
    p = simulate_gbm(S0, MU, 0.3, T0, 10, 4000, seed=11)
    assert p.shape == (4000, 11) and np.all(p[:, 0] == S0)
    assert np.array_equal(p, simulate_gbm(S0, MU, 0.3, T0, 10, 4000, seed=11))
    # normals come from NormalRng, path-major: the first increment of path 0 is the first normal
    z0 = optlib.NormalRng(11).sample(1)[0]
    dt = T0 / 10
    assert p[0, 1] == pytest.approx(S0 * math.exp((MU - 0.045) * dt + 0.3 * math.sqrt(dt) * z0), rel=1e-14)
    # exact log-normal stepping: E[S_T] = S0 e^{mu T}, within 4 SE
    m, se = mean_se(p[:, -1])
    assert abs(m - S0 * math.exp(MU * T0)) < 4 * se


@pytest.mark.parametrize("kind", ["call", "put"])
def test_mean_pnl_zero_when_realized_equals_implied(kind):
    # sigma_r = sigma_i: E[pnl] = 0 up to an O(dt) discretization bias (not measured separately; this test
    # bounds it by 4 SE, here ~0.01). With q != 0 this also checks the dividend accounting: omitting the dividends on
    # the delta shares would bias the mean by about -q * int e^{-rt} S Delta dt ~ -0.3 >> 4 SE ~ 0.01.
    paths = simulate_gbm(S0, MU, SIG_I, T0, 252, 20000, seed=1)
    out = delta_hedge(paths, K0, T0, R0, Q0, SIG_I, SIG_I, kind)
    m, se = mean_se(out["pnl"])
    assert abs(m) < 4 * se, (m, se)


def continuous_gamma_pnl(paths, K, T, r, q, sig_i, sig_r, kind="call"):
    """1/2 sum e^{-r t} Gamma S^2 (sig_i^2 - sig_r^2) dt along each path (left-point rule)."""
    N = paths.shape[1] - 1; dt = T / N; acc = np.zeros(paths.shape[0])
    for k in range(N):
        g = bs_vec(paths[:, k], K, T - k * dt, r, q, sig_i, kind)["gamma"]
        acc += 0.5 * math.exp(-r * k * dt) * g * paths[:, k] ** 2 * (sig_i ** 2 - sig_r ** 2) * dt
    return acc


@pytest.mark.parametrize("sig_r,sign", [(0.3, -1), (0.1, +1)])
def test_short_option_sign_and_mean_matches_gamma_integral(sig_r, sign):
    # Short option: loses when realized > implied, gains when realized < implied.
    paths = simulate_gbm(S0, MU, sig_r, T0, 252, 20000, seed=2)
    out = delta_hedge(paths, K0, T0, R0, Q0, SIG_I, SIG_I)
    m = float(np.mean(out["pnl"]))
    assert sign * m > 0
    # The mean equals the mean of 1/2 int e^{-rt} Gamma S^2 (sig_i^2 - sig_r^2) dt along the same
    # paths: their difference is the zero-mean hedging error, so 4 SE of the difference.
    d = out["pnl"] - continuous_gamma_pnl(paths, K0, T0, R0, Q0, SIG_I, sig_r)
    md, sed = mean_se(d)
    assert abs(md) < 4 * sed, (md, sed)


def test_pnl_is_pathwise_gamma_pnl():
    # pnl = 1/2 sum e^{-rt} Gamma S^2 (sig_i^2 - (dlnS)^2/dt) dt + a residual from the third- and higher-order
    # Taylor terms, of higher order than the hedging error (notebook 08 measures its std falling like N^-0.72,
    # against N^-0.5 for the hedging error): correlation close to 1 at 252 steps.
    for sig_r in (0.2, 0.3):
        paths = simulate_gbm(S0, MU, sig_r, T0, 252, 20000, seed=3)
        out = delta_hedge(paths, K0, T0, R0, Q0, SIG_I, SIG_I)
        assert np.corrcoef(out["pnl"], out["gamma_pnl"])[0, 1] > 0.95, sig_r


@pytest.mark.parametrize("sig_r", [0.15, 0.25])
def test_realized_delta_hedge_locks_in_price_difference(sig_r):
    # Hedging at the true vol replicates V(sig_r); the premium was V(sig_i): E[pnl] = V(sig_i) - V(sig_r),
    # and what is left is the discrete-hedging error, std ~ sqrt(pi/4) sig_r vega(sig_r) / sqrt(N) (note 08, section 5).
    # Band for std / law, from its two components:
    #  * sampling error of a std: relative SE sqrt((kurt - 1) / (4 n)), which is 1/sqrt(2n) = 0.5% for a normal
    #    sample; the P&L here has kurtosis ~4.6, giving ~0.7%; we allow 4 of these;
    #  * bias of applying the law (derived at the money, small sigma sqrt T) to this K = 105, T = 0.5 call:
    #    measured +2% to +4% in notebook 08.
    N, n = 252, 20000
    paths = simulate_gbm(S0, MU, sig_r, T0, N, n, seed=4)
    pnl = delta_hedge(paths, K0, T0, R0, Q0, SIG_I, sig_r)["pnl"]
    ref = bs_ref("call", S0, K0, T0, R0, Q0, sig_r)
    law = math.sqrt(math.pi / 4) * sig_r * ref.greeks.vega / math.sqrt(N)
    z = (pnl - pnl.mean()) / pnl.std()
    s_rel = math.sqrt((np.mean(z ** 4) - 1) / (4 * n))
    ratio = np.std(pnl) / law
    assert 1.02 - 4 * s_rel <= ratio <= 1.04 + 4 * s_rel, (ratio, s_rel)
    target = bs_ref("call", S0, K0, T0, R0, Q0, SIG_I).price - ref.price
    m, se = mean_se(pnl)
    assert abs(m - target) < 4 * se, (m, target, se)


def test_hedging_error_halves_when_rebalancing_four_times_as_often():
    # std ~ C / sqrt(N): ratio 1/2 for 4N vs N. Same Brownian paths observed on the coarser grid.
    # Sampling error of each std ~ 1/sqrt(2 n) = 0.5%; higher-order terms are a few % at N = 50.
    fine = simulate_gbm(S0, MU, SIG_I, T0, 200, 20000, seed=5)
    s_fine = np.std(delta_hedge(fine, K0, T0, R0, Q0, SIG_I, SIG_I)["pnl"])
    s_coarse = np.std(delta_hedge(fine[:, ::4], K0, T0, R0, Q0, SIG_I, SIG_I)["pnl"])
    assert 0.45 <= s_fine / s_coarse <= 0.55, s_fine / s_coarse


def test_equal_realized_vol_different_pnl():
    # Same multiset of log returns (same realized variance = sig_i^2 T and same S_T = S0) in two orders,
    # alternating signs so the spot stays at the strike. Variance late (high gamma) loses; early gains.
    N, K, T = 252, S0, T0
    dt = T / N
    a = np.where(np.arange(N) < N // 2, 0.5, math.sqrt(2 - 0.25)) * SIG_I * math.sqrt(dt)
    assert math.isclose(np.sum(a ** 2), SIG_I ** 2 * T, rel_tol=1e-12)
    signs = np.where(np.arange(N) % 2 == 0, 1.0, -1.0)
    late = np.concatenate([[0.0], np.cumsum(signs * a)])
    early = np.concatenate([[0.0], np.cumsum(signs * a[::-1])])
    paths = S0 * np.exp(np.vstack([late, early]))
    out = delta_hedge(paths, K, T, R0, Q0, SIG_I, SIG_I)
    assert out["pnl"][0] < 0 < out["pnl"][1]
    assert np.all(np.sign(out["gamma_pnl"]) == np.sign(out["pnl"]))


def test_delta_hedge_rejects_bad_paths():
    with pytest.raises(ValueError):
        delta_hedge(np.full((3, 1), 100.0), K0, T0, R0, Q0, SIG_I, SIG_I)
    with pytest.raises(ValueError):
        delta_hedge(np.full(5, 100.0), K0, T0, R0, Q0, SIG_I, SIG_I)
