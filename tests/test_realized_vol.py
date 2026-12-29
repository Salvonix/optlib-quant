"""Tests for the realized volatility estimators (docs/theory/09-realized-vol.md).

The bindings are compared with a direct numpy implementation of each formula on random bars, and the
documented exact properties are checked: pure drift, gaps only, scale invariance, input errors.
"""
import math

import numpy as np
import pandas as pd
import pytest

import optlib
from optlib import RVEstimator

LN2 = math.log(2.0)
ALL = [RVEstimator.CloseToClose, RVEstimator.Parkinson, RVEstimator.GarmanKlass,
       RVEstimator.RogersSatchell, RVEstimator.YangZhang]


def reference(o, h, l, c, est):
    """The formulas of realized_vol.hpp, written out in numpy."""
    hl, co = np.log(h / l), np.log(c / o)
    u, d = np.log(h / o), np.log(l / o)
    rs = u * (u - co) + d * (d - co)
    if est == RVEstimator.CloseToClose:
        return np.diff(np.log(c)).var(ddof=1)
    if est == RVEstimator.Parkinson:
        return (hl**2).mean() / (4 * LN2)
    if est == RVEstimator.GarmanKlass:
        return (0.5 * hl**2 - (2 * LN2 - 1) * co**2).mean()
    if est == RVEstimator.RogersSatchell:
        return rs.mean()
    m = len(o) - 1
    k = 0.34 / (1.34 + (m + 1) / (m - 1))
    gap = np.log(o[1:] / c[:-1])
    return gap.var(ddof=1) + k * co[1:].var(ddof=1) + (1 - k) * rs[1:].mean()


def random_bars(n=50, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[100.0, c[:-1]] * np.exp(rng.normal(0, 0.003, n))       # with overnight gaps
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    return o, h, l, c


@pytest.mark.parametrize("est", ALL)
def test_matches_numpy_formulas(est):
    o, h, l, c = random_bars()
    assert optlib.realized_variance(o, h, l, c, est) == pytest.approx(reference(o, h, l, c, est), rel=1e-12)
    vol = optlib.realized_vol(o, h, l, c, est, periods_per_year=252)
    assert vol == pytest.approx(math.sqrt(reference(o, h, l, c, est) * 252), rel=1e-12)


def test_default_is_daily_and_pandas_and_lists_work():
    o, h, l, c = random_bars()
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c})
    a = optlib.realized_vol(df["open"], df["high"], df["low"], df["close"], RVEstimator.YangZhang)
    b = optlib.realized_vol(list(o), list(h), list(l), list(c), RVEstimator.YangZhang, 252.0)
    assert a == pytest.approx(b, rel=1e-15)


@pytest.mark.parametrize("est", ALL)
def test_scale_invariance(est):
    o, h, l, c = random_bars(seed=3)
    assert optlib.realized_variance(7 * o, 7 * h, 7 * l, 7 * c, est) == pytest.approx(
        optlib.realized_variance(o, h, l, c, est), rel=1e-10)


def test_pure_drift_and_gaps_only():
    p = 100 * 1.01 ** np.arange(11)
    o, c = p[:-1], p[1:]
    drift = dict(open=o, high=c, low=o, close=c)                  # straight up, no noise
    assert optlib.realized_variance(**drift, estimator=RVEstimator.RogersSatchell) == pytest.approx(0, abs=1e-15)
    assert optlib.realized_variance(**drift, estimator=RVEstimator.Parkinson) > 0
    flat = np.array([100.0, 101.0, 99.5, 100.2, 102.0])         # flat bars with gaps between them
    gaps = dict(open=flat, high=flat, low=flat, close=flat)
    assert optlib.realized_variance(**gaps, estimator=RVEstimator.GarmanKlass) == 0
    assert optlib.realized_variance(**gaps, estimator=RVEstimator.YangZhang) == pytest.approx(
        optlib.realized_variance(**gaps, estimator=RVEstimator.CloseToClose), rel=1e-12)


def test_invalid_input_raises_value_error():
    o, h, l, c = random_bars(n=5)
    with pytest.raises(ValueError, match="same length"):
        optlib.realized_vol(o, h, l, c[:-1], RVEstimator.Parkinson)
    with pytest.raises(ValueError, match="1-D"):
        optlib.realized_vol(o.reshape(5, 1), h, l, c, RVEstimator.Parkinson)
    with pytest.raises(ValueError, match="at least 3 bars"):
        optlib.realized_vol(o[:2], h[:2], l[:2], c[:2], RVEstimator.CloseToClose)
    bad_high = h.copy()
    bad_high[2] = min(o[2], c[2]) * 0.99
    with pytest.raises(ValueError, match="bound its open and close"):
        optlib.realized_vol(o, bad_high, l, c, RVEstimator.Parkinson)
    with pytest.raises(ValueError, match="periods_per_year"):
        optlib.realized_vol(o, h, l, c, RVEstimator.Parkinson, periods_per_year=0)
