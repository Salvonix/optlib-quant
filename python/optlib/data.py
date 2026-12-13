"""SPY option-chain snapshot: download (yfinance), cleaning, and CSV persistence.

Columns of a chain frame: ``asof, expiry, T, strike, type ('C'|'P'), bid, ask, mid, open_interest, spot``.

* ``asof`` is the date of the last bar in the price history (so a weekend download is stamped with
  Friday); ``spot`` is that bar's close, or the vendor's last price if the close is NaN; quotes are read as of that 16:00 ET close.
* ``T`` is calendar days from ``asof`` to the expiry date, divided by 365 (expiry at 16:00 ET, the same
  clock time as the snapshot, so whole days).
* ``mid = (bid + ask) / 2``.

Only :func:`fetch_spy_chain` touches the network; everything else works on frames.
See docs/theory/07-spy-smile.md for the cleaning rules.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:  # yfinance is an optional (dev) dependency; only fetch_spy_chain needs it
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

COLUMNS = ["asof", "expiry", "T", "strike", "type", "bid", "ask", "mid", "open_interest", "spot"]


def fetch_spy_chain(min_days: int = 7, max_days: int = 365) -> pd.DataFrame:
    """Download the raw SPY chains for expiries between ``min_days`` and ``max_days`` calendar days out.

    Raises ``RuntimeError`` on a network/library failure or when no quotes come back. The result is
    uncleaned (see :func:`clean_chain`).
    """
    if yf is None:
        raise RuntimeError("yfinance is not installed; cannot download the SPY chain")
    try:
        tk = yf.Ticker("SPY")
        hist = tk.history(period="5d")
        if len(hist) == 0:
            raise RuntimeError("empty price history for SPY")
        spot = float(hist["Close"].iloc[-1])
        if not np.isfinite(spot):  # the last daily bar can have NaN prices before the data vendor settles
            spot = float(tk.fast_info["last_price"])
        if not np.isfinite(spot) or spot <= 0:
            raise RuntimeError("no usable SPY spot price")
        asof = pd.Timestamp(hist.index[-1]).tz_localize(None).normalize()
        expiries = list(tk.options)
        frames = []
        for e in expiries:
            expiry = pd.Timestamp(e)
            days = (expiry - asof).days
            if days < min_days or days > max_days:
                continue
            oc = tk.option_chain(e)
            for side, raw in (("C", oc.calls), ("P", oc.puts)):
                if raw is None or len(raw) == 0:
                    continue
                bid = pd.to_numeric(raw["bid"], errors="coerce")
                ask = pd.to_numeric(raw["ask"], errors="coerce")
                frames.append(pd.DataFrame({
                    "asof": asof, "expiry": expiry, "T": days / 365.0,
                    "strike": pd.to_numeric(raw["strike"], errors="coerce").astype(float),
                    "type": side, "bid": bid.astype(float), "ask": ask.astype(float),
                    "mid": (bid + ask) / 2.0,
                    "open_interest": pd.to_numeric(raw["openInterest"], errors="coerce").fillna(0).astype(int),
                    "spot": spot,
                }))
    except RuntimeError:
        raise
    except Exception as exc:  # network, parsing, library changes
        raise RuntimeError(f"failed to download the SPY option chain: {exc}") from exc
    if not frames:
        raise RuntimeError(f"SPY option chain is empty for expiries {min_days}..{max_days} days out")
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def clean_chain(df: pd.DataFrame, max_rel_spread: float = 0.25) -> pd.DataFrame:
    """Drop unusable quotes and recompute ``mid``.

    A row is dropped if bid is NaN or <= 0, ask is NaN or < bid (crossed), open interest is 0 (or NaN),
    or the relative spread (ask - bid) / mid exceeds ``max_rel_spread``. The input is not modified.
    """
    d = df.copy()
    bid, ask = d["bid"].astype(float), d["ask"].astype(float)
    mid = (bid + ask) / 2.0
    ok = (bid > 0) & ask.notna() & (ask >= bid)
    ok &= d["open_interest"].fillna(0) > 0
    ok &= ((ask - bid) / mid) <= max_rel_spread       # NaN compares False -> dropped
    d["mid"] = mid
    return d[ok.fillna(False)].reset_index(drop=True)


def save_snapshot(df: pd.DataFrame, path) -> None:
    """Write ``df`` as CSV (dates as ISO strings, no index)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_snapshot(path) -> pd.DataFrame:
    """Read a CSV written by :func:`save_snapshot`, restoring the date columns."""
    return pd.read_csv(path, parse_dates=["asof", "expiry"])[COLUMNS]
