"""Download and cache adjusted closes (yfinance) for the homework window and the months after it."""
from __future__ import annotations

import pandas as pd

from .config import ROOT


def prices(cfg: dict) -> pd.DataFrame:
    out = ROOT / "data" / "prices.csv"
    if out.exists():
        return pd.read_csv(out, index_col=0, parse_dates=True)
    import yfinance as yf
    d = cfg["data"]
    tickers = d["stocks"] + [d["market"], d["tbill"]]
    px = yf.download(tickers, start=str(d["start"]), end=str(d["after_end"]), auto_adjust=True, progress=False)["Close"]
    px = px[tickers]
    out.parent.mkdir(exist_ok=True)
    px.to_csv(out)
    return px
