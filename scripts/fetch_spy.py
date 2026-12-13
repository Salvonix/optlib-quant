"""Download the SPY option chain once and write data/spy_chain_<YYYY-MM-DD>.csv.

This is the only place in the project that touches the network (via yfinance). Tests and notebooks
read the committed CSV. On failure the error is printed and the exit code is non-zero.

    python scripts/fetch_spy.py [--min-days 7] [--max-days 365] [--max-rel-spread 0.25]
"""
import argparse
import sys
from pathlib import Path

from optlib.data import clean_chain, fetch_spy_chain, save_snapshot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-days", type=int, default=7)
    ap.add_argument("--max-days", type=int, default=365)
    ap.add_argument("--max-rel-spread", type=float, default=0.25)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "data"))
    a = ap.parse_args()
    try:
        raw = fetch_spy_chain(a.min_days, a.max_days)
    except RuntimeError as exc:
        print(f"fetch_spy: {exc}", file=sys.stderr)
        return 1
    clean = clean_chain(raw, a.max_rel_spread)
    if clean.empty:
        print("fetch_spy: no quotes survive cleaning", file=sys.stderr)
        return 1
    asof = clean["asof"].iloc[0].date().isoformat()
    path = Path(a.outdir) / f"spy_chain_{asof}.csv"
    save_snapshot(clean, path)
    print(f"asof={asof} spot={clean['spot'].iloc[0]:.4f} expiries={clean['expiry'].nunique()} "
          f"rows raw={len(raw)} clean={len(clean)} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
