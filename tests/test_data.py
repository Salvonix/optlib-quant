"""Tests for optlib.data: cleaning, snapshot round trip, and the fetch failure path (no network)."""
import numpy as np
import pandas as pd
import pytest

from optlib import data


def _row(**kw):
    base = dict(asof=pd.Timestamp("2026-12-11"), expiry=pd.Timestamp("2027-03-19"), T=98 / 365,
                strike=500.0, type="C", bid=10.0, ask=10.4, mid=10.2, open_interest=100, spot=500.0)
    base.update(kw)
    return base


def test_clean_chain_drops_each_kind_of_bad_row():
    good = _row()
    bad = [
        _row(strike=501.0, bid=0.0, mid=0.2),            # zero bid
        _row(strike=502.0, bid=-1.0, mid=4.7),           # negative bid
        _row(strike=503.0, bid=np.nan, mid=np.nan),      # NaN bid
        _row(strike=504.0, ask=np.nan, mid=np.nan),      # NaN ask
        _row(strike=505.0, bid=10.0, ask=9.0, mid=9.5),  # crossed
        _row(strike=506.0, open_interest=0),             # no open interest
        _row(strike=507.0, bid=1.0, ask=2.0, mid=1.5),   # relative spread 0.67 > 0.25
    ]
    df = pd.DataFrame([good] + bad)
    out = data.clean_chain(df)
    assert list(out["strike"]) == [500.0]
    # the threshold is a parameter: a very loose one keeps the wide-spread row only
    out2 = data.clean_chain(df, max_rel_spread=1.0)
    assert sorted(out2["strike"]) == [500.0, 507.0]


def test_clean_chain_recomputes_mid_and_does_not_mutate():
    df = pd.DataFrame([_row(mid=999.0)])
    out = data.clean_chain(df)
    assert out["mid"].iloc[0] == pytest.approx(10.2)
    assert df["mid"].iloc[0] == 999.0


def test_snapshot_round_trip(tmp_path):
    df = pd.DataFrame([_row(), _row(strike=510.0, type="P", bid=5.0, ask=5.2, mid=5.1)])
    p = tmp_path / "s.csv"
    data.save_snapshot(df, p)
    back = data.load_snapshot(p)
    assert list(back.columns) == list(df.columns)
    assert back["expiry"].dtype.kind == "M" and back["asof"].dtype.kind == "M"
    pd.testing.assert_frame_equal(back.reset_index(drop=True), df.reset_index(drop=True))


class _FakeChain:
    def __init__(self, calls, puts):
        self.calls, self.puts = calls, puts


class _FakeTicker:
    """yfinance.Ticker stand-in whose option chains are all empty."""
    def __init__(self, sym):
        pass

    options = ("2027-03-19",)

    def history(self, period="5d"):
        return pd.DataFrame({"Close": [500.0]}, index=pd.DatetimeIndex(["2026-12-11"]))

    def option_chain(self, exp):
        empty = pd.DataFrame(columns=["strike", "bid", "ask", "openInterest"])
        return _FakeChain(empty, empty)


class _FakeYF:
    Ticker = _FakeTicker


def test_fetch_empty_chain_raises_runtime_error(monkeypatch):
    monkeypatch.setattr(data, "yf", _FakeYF)
    with pytest.raises(RuntimeError, match="empty"):
        data.fetch_spy_chain()


def test_fetch_network_failure_raises_runtime_error(monkeypatch):
    class Boom:
        class Ticker:
            def __init__(self, sym):
                raise OSError("no network")
    monkeypatch.setattr(data, "yf", Boom)
    with pytest.raises(RuntimeError, match="no network"):
        data.fetch_spy_chain()


def test_fetch_builds_expected_columns(monkeypatch):
    class T2(_FakeTicker):
        options = ("2027-03-19", "2026-12-12")   # the second is inside min_days and is skipped

        def option_chain(self, exp):
            df = pd.DataFrame({"strike": [500.0], "bid": [10.0], "ask": [10.4], "openInterest": [7]})
            return _FakeChain(df, df.assign(bid=[9.0], ask=[9.4]))
    monkeypatch.setattr(data, "yf", type("Y", (), {"Ticker": T2}))
    df = data.fetch_spy_chain()
    assert list(df.columns) == ["asof", "expiry", "T", "strike", "type", "bid", "ask", "mid",
                                "open_interest", "spot"]
    assert sorted(df["type"]) == ["C", "P"] and (df["spot"] == 500.0).all()
    assert df["T"].iloc[0] == pytest.approx(98 / 365)     # 2026-12-11 -> 2027-03-19 is 98 calendar days
    assert df.loc[df.type == "C", "mid"].iloc[0] == pytest.approx(10.2)
    assert df.loc[df.type == "P", "mid"].iloc[0] == pytest.approx(9.2)


def test_fetch_spot_falls_back_to_last_price_when_close_is_nan(monkeypatch):
    class T3(_FakeTicker):
        fast_info = {"last_price": 505.5}

        def history(self, period="5d"):
            return pd.DataFrame({"Close": [np.nan]}, index=pd.DatetimeIndex(["2026-12-11"]))

        def option_chain(self, exp):
            df = pd.DataFrame({"strike": [500.0], "bid": [10.0], "ask": [10.4], "openInterest": [7]})
            return _FakeChain(df, df)
    monkeypatch.setattr(data, "yf", type("Y", (), {"Ticker": T3}))
    assert (data.fetch_spy_chain()["spot"] == 505.5).all()

    class T4(T3):
        fast_info = {"last_price": float("nan")}
    monkeypatch.setattr(data, "yf", type("Y", (), {"Ticker": T4}))
    with pytest.raises(RuntimeError, match="spot"):
        data.fetch_spy_chain()
