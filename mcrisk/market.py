"""Download historical prices from Yahoo Finance (via yfinance)."""
import tempfile
from pathlib import Path

import pandas as pd
import yfinance as yf

# Give yfinance its own cache folder; its default shared cache can lock under parallel use.
yf.set_tz_cache_location(str(Path(tempfile.gettempdir()) / "mcrisk_yf_cache"))


class DataUnavailable(RuntimeError):
    """No prices came back for any requested ticker (bad symbols, or Yahoo unreachable)."""

    def __init__(self, tickers):
        super().__init__(f"No price data returned for {', '.join(tickers)}")
        self.tickers = tickers


def fetch_prices(tickers, years=10):
    """Adjusted daily closes for `tickers` over the last `years` years.

    Returns (prices, failed, first_dates):
      prices       rows where every successful ticker has a price (a recent listing
                   shortens the common history, so the caller should warn)
      failed       tickers with no data
      first_dates  {ticker: first available date} for the successful tickers
    """
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    raw = yf.download(tickers, period=f"{years}y", auto_adjust=True, progress=False,
                      threads=False, group_by="column")
    if raw is None or raw.empty:
        # Raise rather than return empty, so a temporary Yahoo outage / rate limit isn't cached.
        raise DataUnavailable(tickers)
    close = raw["Close"]
    if isinstance(close, pd.Series):  # single ticker
        close = close.to_frame(tickers[0])
    close = close.reindex(columns=tickers)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    failed = [t for t in tickers if close[t].dropna().empty]
    if len(failed) == len(tickers):
        raise DataUnavailable(tickers)
    close = close.drop(columns=failed)
    first_dates = {t: close[t].first_valid_index() for t in close.columns}
    return close.dropna(), failed, first_dates
