"""Parity-implied forwards, the volatility smile and the ATM term structure.

For each expiry, put-call parity  C - P = DF (F - K)  is regressed on K over the strikes nearest the
spot: the slope is -DF, the intercept DF F. Then r = -ln(DF)/T and q = r - ln(F/S)/T make the
Black-Scholes forward S e^{(r-q)T} equal the parity forward F, so European IVs are priced "from F, DF"
without guessing r and q. Derivations: docs/theory/07-spy-smile.md.
"""
from __future__ import annotations

import math
import warnings
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from ._core import ExerciseStyle, OptionSpec, OptionType, implied_vol, IVStatus


def implied_forward(chain_one_expiry: pd.DataFrame, n_strikes: int = 10, trim: bool = True,
                    trim_k: float = 4.0) -> Tuple[float, float]:
    """``(F, DF)`` by OLS of ``C_mid - P_mid`` on K over the ``n_strikes`` strikes nearest the spot.

    Only strikes quoted as both a call and a put are used; raises ``ValueError`` with fewer than two.
    With ``trim=True`` (default) gross outliers are removed first: points whose residual exceeds
    ``trim_k`` robust standard deviations (1.4826 x MAD, floored at 1e-6 dollars) are dropped and the
    line is refitted, repeating until nothing more is dropped (at most 5 rounds, never below 3
    points). Real chains contain a few stale or crossed-market quotes that pass the cleaning filters.
    ``trim=False`` is plain OLS.
    """
    c = chain_one_expiry[chain_one_expiry["type"] == "C"].set_index("strike")["mid"]
    p = chain_one_expiry[chain_one_expiry["type"] == "P"].set_index("strike")["mid"]
    both = c.index.intersection(p.index)
    if len(both) < 2:
        raise ValueError("need at least two strikes quoted as both call and put")
    spot = float(chain_one_expiry["spot"].iloc[0])
    ks = np.array(sorted(both, key=lambda k: abs(k - spot))[:n_strikes], dtype=float)
    y = np.array([c[k] - p[k] for k in ks])
    keep = np.ones(len(ks), dtype=bool)
    for _ in range(5 if trim else 0):
        slope, intercept = np.polyfit(ks[keep], y[keep], 1)
        res = y - (slope * ks + intercept)
        r = res[keep]
        scale = 1.4826 * np.median(np.abs(r - np.median(r)))
        new = np.abs(res) <= trim_k * max(scale, 1e-6)
        if np.array_equal(new, keep) or new.sum() < 3:
            break
        keep = new
    # Always fit the final point set: if the last round changed ``keep`` (round limit reached) the
    # slope from the loop belongs to the previous set.
    slope, intercept = np.polyfit(ks[keep], y[keep], 1)
    DF = -slope
    return float(intercept / DF), float(DF)


def compute_smile(df: pd.DataFrame, n_strikes: int = 20, trim: bool = True, american: Optional[Iterable] = None,
                  tree_steps: int = 500) -> pd.DataFrame:
    """Add ``F, DF, r, q, log_moneyness, iv_euro, iv_amer`` and keep OTM options only.

    Out of the money means puts with K < F and calls with K >= F. ``iv_euro`` is the European
    Black-Scholes IV from the implied (r, q). ``iv_amer`` (Brent on a ``tree_steps`` CRR tree, expensive)
    is computed only for the expiries listed in ``american`` and is NaN elsewhere. IVs that the solver
    does not return with status Ok are NaN. ``n_strikes`` (default 20) and ``trim`` go to :func:`implied_forward`. An expiry whose parity fit is unusable (DF <= 0, non-finite) is kept with NaN F, DF, r, q, IVs and a warning is issued.
    """
    am = set(pd.Timestamp(e) for e in (american or []))
    out = []
    for expiry, g in df.groupby("expiry", sort=True):
        T = float(g["T"].iloc[0])
        S = float(g["spot"].iloc[0])
        try:
            F, DF = implied_forward(g, n_strikes, trim)
            if not (np.isfinite(F) and np.isfinite(DF) and F > 0 and 0 < DF < np.inf):
                raise ValueError(f"parity fit gave F={F}, DF={DF}")
            r = -math.log(DF) / T
            q = r - math.log(F / S) / T
        except (ValueError, np.linalg.LinAlgError) as exc:
            # one bad expiry must not abort the others: keep its rows with NaN forward, rates and IVs
            warnings.warn(f"expiry {pd.Timestamp(expiry).date()}: no usable parity forward ({exc}); rows set to NaN")
            bad = g.copy()
            for c in ("F", "DF", "r", "q", "log_moneyness", "iv_euro", "iv_amer"):
                bad[c] = np.nan
            out.append(bad)
            continue
        otm = g[((g["type"] == "P") & (g["strike"] < F)) | ((g["type"] == "C") & (g["strike"] >= F))].copy()
        otm["F"], otm["DF"], otm["r"], otm["q"] = F, DF, r, q
        otm["log_moneyness"] = np.log(otm["strike"] / F)
        want_am = pd.Timestamp(expiry) in am
        ive, iva = [], []
        for K, t, mid in zip(otm["strike"], otm["type"], otm["mid"]):
            ot = OptionType.Call if t == "C" else OptionType.Put
            res = implied_vol(float(mid), OptionSpec(ot, ExerciseStyle.European, float(K), T), S, r, q)
            ive.append(res.sigma if res.status == IVStatus.Ok else np.nan)
            if want_am:
                ra = implied_vol(float(mid), OptionSpec(ot, ExerciseStyle.American, float(K), T), S, r, q,
                                 tree_steps=tree_steps)
                iva.append(ra.sigma if ra.status == IVStatus.Ok else np.nan)
            else:
                iva.append(np.nan)
        otm["iv_euro"], otm["iv_amer"] = ive, iva
        out.append(otm)
    return pd.concat(out, ignore_index=True)


def atm_term_structure(smile: pd.DataFrame) -> pd.DataFrame:
    """Per expiry: ATM European IV (linear interpolation at ln(K/F) = 0) with T, F, DF, r, q.

    Expiries whose valid IVs do not bracket ln(K/F) = 0 (including NaN-forward rows from a failed
    parity fit) are dropped.
    """
    rows = []
    for expiry, g in smile.groupby("expiry", sort=True):
        g = g.dropna(subset=["iv_euro"]).sort_values("log_moneyness")
        if len(g) < 2 or g["log_moneyness"].iloc[0] > 0 or g["log_moneyness"].iloc[-1] < 0:
            continue
        a = float(np.interp(0.0, g["log_moneyness"], g["iv_euro"]))
        h = g.iloc[0]
        rows.append(dict(expiry=expiry, T=h["T"], F=h["F"], DF=h["DF"], r=h["r"], q=h["q"], atm_iv=a))
    return pd.DataFrame(rows)


def plot_smile(smile: pd.DataFrame, expiries=None, ax=None):
    """Plot ``iv_euro`` against ln(K/F), one line per expiry (default: six spread across the expiries)."""
    import matplotlib.pyplot as plt
    ax = ax if ax is not None else plt.subplots()[1]
    exps = sorted(smile["expiry"].unique())
    if expiries is None:
        idx = np.unique(np.linspace(0, len(exps) - 1, min(6, len(exps))).round().astype(int))
        expiries = [exps[i] for i in idx]
    for e in expiries:
        g = smile[smile["expiry"] == pd.Timestamp(e)].sort_values("log_moneyness")
        ax.plot(g["log_moneyness"], g["iv_euro"], marker=".", label=f"T={g['T'].iloc[0]:.2f}")
    ax.set_xlabel("ln(K/F)")
    ax.set_ylabel("European implied vol")
    ax.legend()
    return ax


def plot_term_structure(smile: pd.DataFrame, ax=None):
    """Plot the ATM implied vol against T."""
    import matplotlib.pyplot as plt
    ax = ax if ax is not None else plt.subplots()[1]
    ts = atm_term_structure(smile)
    ax.plot(ts["T"], ts["atm_iv"], marker="o")
    ax.set_xlabel("T (years)")
    ax.set_ylabel("ATM implied vol")
    return ax
