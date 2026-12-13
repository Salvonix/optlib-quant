"""Tests for optlib.smile on synthetic Black-Scholes chains (no network)."""
import math

import numpy as np
import pandas as pd
import pytest

import optlib
from optlib import ExerciseStyle, MarketData, OptionSpec, OptionType
from optlib import smile

S0, R0, Q0 = 500.0, 0.04, 0.013


def synth(sigma_of_k, expiries_days=(30, 91, 182), spot=S0, r=R0, q=Q0, strikes=None):
    """Both calls and puts priced by BS; mid = bs price, with a 2% half spread around it."""
    asof = pd.Timestamp("2026-12-11")
    strikes = np.arange(400.0, 601.0, 10.0) if strikes is None else strikes
    rows = []
    for d in expiries_days:
        T = d / 365.0
        for K in strikes:
            for t, c in ((OptionType.Call, "C"), (OptionType.Put, "P")):
                p = optlib.bs_price(OptionSpec(t, ExerciseStyle.European, float(K), T),
                                    MarketData(spot, r, q, sigma_of_k(K, T))).price
                rows.append(dict(asof=asof, expiry=asof + pd.Timedelta(days=d), T=T, strike=float(K), type=c,
                                 bid=p * 0.99, ask=p * 1.01, mid=p, open_interest=10, spot=spot))
    return pd.DataFrame(rows)


def test_implied_forward_recovers_F_and_DF():
    df = synth(lambda K, T: 0.2, expiries_days=(182,))
    T = 182 / 365.0
    F, DF = smile.implied_forward(df)
    assert F == pytest.approx(S0 * math.exp((R0 - Q0) * T), abs=1e-6)
    assert DF == pytest.approx(math.exp(-R0 * T), abs=1e-6)


def test_implied_forward_uses_n_nearest_strikes_and_needs_pairs():
    df = synth(lambda K, T: 0.2, expiries_days=(182,))
    # corrupt a far strike: with n_strikes=10 around spot it must not matter
    df.loc[(df.strike == 400.0) & (df.type == "C"), "mid"] += 5.0
    F, DF = smile.implied_forward(df, n_strikes=10)
    assert DF == pytest.approx(math.exp(-R0 * 182 / 365), abs=1e-6)
    with pytest.raises(ValueError):
        smile.implied_forward(df[df.type == "C"])


def test_implied_forward_trims_a_gross_outlier_near_spot():
    df = synth(lambda K, T: 0.2, expiries_days=(182,))
    T = 182 / 365.0
    # one junk quote right at the money (a stale put 5 dollars too rich), as seen in real chains
    df.loc[(df.strike == 500.0) & (df.type == "P"), "mid"] += 5.0
    F, DF = smile.implied_forward(df, n_strikes=10)
    assert F == pytest.approx(S0 * math.exp((R0 - Q0) * T), abs=1e-6)
    assert DF == pytest.approx(math.exp(-R0 * T), abs=1e-6)
    # plain OLS is visibly pulled by it
    F0, DF0 = smile.implied_forward(df, n_strikes=10, trim=False)
    assert abs(DF0 - math.exp(-R0 * T)) > 1e-4


def test_compute_smile_flat_vol_and_otm_only():
    df = synth(lambda K, T: 0.18, strikes=np.arange(450.0, 551.0, 10.0))
    s = smile.compute_smile(df)
    for col in ("F", "DF", "r", "q", "log_moneyness", "iv_euro", "iv_amer"):
        assert col in s.columns
    assert np.all(np.isfinite(s["iv_euro"]))
    assert np.max(np.abs(s["iv_euro"] - 0.18)) < 1e-6
    assert np.all(s.loc[s.type == "P", "strike"] < s.loc[s.type == "P", "F"])
    assert np.all(s.loc[s.type == "C", "strike"] >= s.loc[s.type == "C", "F"])
    assert len(s) == 3 * 11                      # one OTM option per strike per expiry
    assert np.all(np.isnan(s["iv_amer"]))        # not requested
    for T, g in s.groupby("T"):
        assert g["r"].iloc[0] == pytest.approx(R0, abs=1e-6)
        assert g["q"].iloc[0] == pytest.approx(Q0, abs=1e-5)
        assert np.allclose(g["log_moneyness"], np.log(g["strike"] / g["F"]))


def test_compute_smile_american_iv_for_requested_expiry_only():
    df = synth(lambda K, T: 0.18, expiries_days=(91, 182), strikes=np.arange(450.0, 551.0, 10.0))
    exp = df["expiry"].max()
    s = smile.compute_smile(df, american=[exp], tree_steps=200)
    a = s[s.expiry == exp]
    assert np.all(np.isfinite(a["iv_amer"]))
    assert np.all(np.isnan(s[s.expiry != exp]["iv_amer"]))
    # European-priced quote read through an American tree: OTM so the gap is small, and amer IV <= euro IV
    # (an American option is worth at least the European one, so the same price needs a lower sigma)
    gap = a["iv_amer"] - a["iv_euro"]
    assert np.all(gap < 1e-3) and np.all(np.abs(gap) < 0.01)


def test_atm_term_structure_flat():
    df = synth(lambda K, T: 0.18, strikes=np.arange(450.0, 551.0, 10.0))
    ts = smile.atm_term_structure(smile.compute_smile(df))
    assert len(ts) == 3
    assert np.allclose(ts["atm_iv"], 0.18, atol=1e-6)


def test_plots_run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = smile.compute_smile(synth(lambda K, T: 0.18, strikes=np.arange(450.0, 551.0, 10.0)))
    fig, ax = plt.subplots()
    smile.plot_smile(s, ax=ax)
    assert len(ax.lines) == 3
    smile.plot_term_structure(s, ax=ax)
    plt.close(fig)


def test_compute_smile_default_uses_20_strikes():
    import inspect
    assert inspect.signature(smile.compute_smile).parameters["n_strikes"].default == 20


def test_compute_smile_non_ok_iv_becomes_nan():
    df = synth(lambda K, T: 0.18, expiries_days=(91,), strikes=np.arange(450.0, 551.0, 10.0))
    # a zero mid on the far OTM call is at the lower bound: the solver returns BelowIntrinsic -> NaN
    # (n_strikes=5 keeps this strike out of the parity fit)
    df.loc[(df.strike == 550.0) & (df.type == "C"), "mid"] = 0.0
    s = smile.compute_smile(df, n_strikes=5)
    bad = s[(s.strike == 550.0) & (s.type == "C")]
    assert len(bad) == 1 and np.isnan(bad["iv_euro"].iloc[0])
    assert np.all(np.isfinite(s.drop(bad.index)["iv_euro"]))


def test_compute_smile_survives_an_expiry_with_nonpositive_df():
    good = synth(lambda K, T: 0.18, expiries_days=(91,), strikes=np.arange(450.0, 551.0, 10.0))
    bad = good.copy()
    bad["expiry"] = bad["expiry"] + pd.Timedelta(days=100)
    bad["T"] = 191 / 365.0
    # C - P increasing in K: the fitted slope is +0.3, i.e. DF = -0.3 <= 0
    bad.loc[bad.type == "C", "mid"] = 50.0 + 0.3 * (bad.loc[bad.type == "C", "strike"] - 500.0)
    bad.loc[bad.type == "P", "mid"] = 50.0
    with pytest.warns(UserWarning, match="no usable parity forward"):
        s = smile.compute_smile(pd.concat([good, bad], ignore_index=True))
    gb, gg = s[s["T"] > 0.5], s[s["T"] < 0.5]
    assert len(gb) == len(bad) and gb[["F", "DF", "r", "q", "iv_euro", "iv_amer"]].isna().all().all()
    assert np.all(np.isfinite(gg["iv_euro"])) and len(gg) == 11

    # M12: atm_term_structure drops the NaN-forward expiry instead of failing on it
    ts = smile.atm_term_structure(s)
    assert len(ts) == 1 and ts["T"].iloc[0] == pytest.approx(91 / 365.0)
    assert ts["atm_iv"].iloc[0] == pytest.approx(0.18, abs=1e-6)


def test_implied_forward_refits_the_final_set_when_the_round_limit_is_hit(monkeypatch):
    # Noisy parity points with a tight trim_k: every one of the 5 trimming rounds changes the kept set
    # (fit sizes 20, 15, 13, 12, 12, then the fifth round drops to 8). The returned line must be the
    # fit of that last set, not of the 12-point set the last in-loop fit used.
    rng = np.random.default_rng(0)
    rows = []
    for k in np.arange(480.0, 520.0, 2.0):
        y = 0.98 * (505.0 - k) + rng.standard_normal() * (np.exp(rng.standard_normal()) * 0.3)
        rows += [dict(strike=k, type="C", mid=max(y, 0.0) + 5.0, spot=500.0),
                 dict(strike=k, type="P", mid=5.0, spot=500.0)]
    df = pd.DataFrame(rows)
    fits = []
    real = np.polyfit

    def spy(x, y, deg):
        fits.append((np.array(x), np.array(y)))
        return real(x, y, deg)

    monkeypatch.setattr(smile.np, "polyfit", spy)
    F, DF = smile.implied_forward(df, n_strikes=20, trim_k=1.0)
    sizes = [len(x) for x, _ in fits]
    assert sizes == [20, 15, 13, 12, 12, 8]
    x, y = fits[-1]
    slope, intercept = real(x, y, 1)
    assert DF == pytest.approx(-slope, rel=1e-12)
    assert F == pytest.approx(intercept / -slope, rel=1e-12)
    x4, y4 = fits[4]
    s4, i4 = real(x4, y4, 1)
    assert abs(DF - (-s4)) > 1e-6  # differs from the stale set's fit
