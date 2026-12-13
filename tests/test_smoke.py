import math

import numpy as np
import pytest

import optlib


def test_types_roundtrip():
    s = optlib.OptionSpec(optlib.OptionType.Call, optlib.ExerciseStyle.European, 100.0, 1.0)
    assert s.K == 100.0 and s.T == 1.0
    assert abs(optlib.norm_cdf(0.0) - 0.5) < 1e-15


def test_greeks_default_nan():
    g = optlib.Greeks()
    assert all(math.isnan(x) for x in (g.delta, g.gamma, g.vega, g.theta, g.rho))
    assert optlib.PricingResult().std_error == 0.0


def test_validate_raises_value_error():
    s = optlib.OptionSpec(optlib.OptionType.Call, optlib.ExerciseStyle.European, 100.0, 0.0)
    with pytest.raises(ValueError):
        optlib.validate(s, optlib.MarketData(100.0, 0.05, 0.0, 0.2))


def test_normal_rng_sample_reproducible():
    a = optlib.NormalRng(42).sample(5)
    b = optlib.NormalRng(42).sample(5)
    assert a.shape == (5,) and a.dtype == np.float64
    assert np.array_equal(a, b)
    r = optlib.NormalRng(42)
    assert r.next() == a[0]


def test_norm_functions_vectorized():
    x = np.array([0.0, 1.96])
    out = optlib.norm_cdf(x)
    assert out.shape == (2,)
    assert out[0] == optlib.norm_cdf(0.0) and out[1] == optlib.norm_cdf(1.96)
    assert np.allclose(optlib.norm_pdf(x), [optlib.norm_pdf(0.0), optlib.norm_pdf(1.96)])
    assert np.allclose(optlib.norm_inv(optlib.norm_cdf(x)), x, atol=1e-9)
