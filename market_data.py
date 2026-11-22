from __future__ import annotations

import re
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Callable

import pandas as pd
import requests

CFTC = "https://publicreporting.cftc.gov"
REPORTS = {"TFF": ("yw9f-hn96", "gpe5-46if"), "Disaggregated": ("kh3c-gbw2", "72hh-3qpy")}
DATE = "report_date_as_yyyy_mm_dd"
OI = "open_interest_all"
CODE = "cftc_contract_market_code"
NAME = "market_and_exchange_names"


@dataclass(frozen=True)
class Market:
    family: str
    code: str
    name: str
    ticker: str = ""
    price: str = ""
    spot: bool = False
    price_unit: str = ""

    @property
    def label(self) -> str:
        return f"{self.ticker} · {self.name}" if self.ticker else f"{self.name} ({self.code})"


FEATURED = (
    Market("TFF", "133741", "Bitcoin CME", "BTC", "BTC-USD", spot=True, price_unit="USD/BTC"),
    Market("TFF", "146021", "Ether CME", "ETH", "ETH-USD", spot=True, price_unit="USD/ETH"),
    Market("TFF", "099741", "Euro FX CME", "EURUSD", "EURUSD=X", spot=True, price_unit="USD/EUR"),
    Market("TFF", "13874A", "E-mini S&P 500 CME", "ES", "ES=F", price_unit="index points"),
    Market("Disaggregated", "088691", "Gold COMEX", "GC", "GC=F", price_unit="USD/troy oz"),
    Market("Disaggregated", "067651", "WTI NYMEX", "CL", "CL=F", price_unit="USD/barrel"),
    Market("Disaggregated", "023651", "Natural Gas NYMEX", "NG", "NG=F", price_unit="USD/MMBtu"),
)
CATALOG_TICKERS = {("TFF", "133742"): "MBT"}


class DataError(RuntimeError):
    pass


def json_rows(url: str, params: dict, attempts: int = 3) -> list:
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, timeout=(10, 30))
            response.raise_for_status()
            payload = response.json()
            break
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == attempts - 1:
                raise DataError(f"{requests.utils.urlparse(url).hostname}: {exc}") from exc
        except (requests.RequestException, ValueError) as exc:
            raise DataError(f"{requests.utils.urlparse(url).hostname}: {exc}") from exc
    if not isinstance(payload, list):
        raise DataError(f"Unexpected response: {url}")
    return payload


def catalog(family: str) -> list[Market]:
    dataset = REPORTS[family][1]
    rows = json_rows(f"{CFTC}/resource/{dataset}.json", {
        "$select": f"{CODE},{NAME},max({DATE}) AS latest",
        "$group": f"{CODE},{NAME}",
        "$order": f"latest DESC,{CODE},{NAME}",
        "$limit": 5000,
    })
    seen = {m.code for m in FEATURED if m.family == family}
    markets = []
    for row in rows:
        code = row.get(CODE)
        name = row.get(NAME)
        if code and name and code not in seen:
            markets.append(Market(family, code, name, ticker=CATALOG_TICKERS.get((family, code), "")))
            seen.add(code)
    return sorted(markets, key=lambda market: market.name.casefold())


def fetch_cot(market: Market, combined: bool, since: pd.Timestamp | None) -> pd.DataFrame:
    dataset = REPORTS[market.family][0 if combined else 1]
    params: dict[str, str | int] = {CODE: market.code, "$order": f"{DATE},id", "$limit": 1000}
    if since is not None:
        params["$where"] = f"{DATE} >= '{since:%Y-%m-%d}T00:00:00.000'"
    rows = []
    while True:
        page = json_rows(f"{CFTC}/resource/{dataset}.json", {**params, "$offset": len(rows)})
        rows.extend(page)
        if len(page) < 1000:
            break
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    if DATE not in frame or OI not in frame:
        raise DataError("Required CFTC columns are missing.")
    dates = pd.to_datetime(frame.pop(DATE), errors="coerce")
    if dates.isna().any():
        raise DataError("Invalid date in the CFTC report.")
    return frame.set_index(pd.DatetimeIndex(dates, name="date"))


@dataclass
class History:
    refresh_after: float = 3600
    overlap_days: int = 0
    frame: pd.DataFrame = field(default_factory=pd.DataFrame, init=False)
    checked: float | None = field(default=None, init=False)
    error: str | None = field(default=None, init=False)
    lock: Lock = field(default_factory=Lock, init=False)

    def read(self, fetch: Callable[[pd.Timestamp | None], pd.DataFrame], *,
             force: bool = False) -> tuple[pd.DataFrame, str | None]:
        with self.lock:
            if force or self.checked is None or monotonic() - self.checked >= self.refresh_after:
                since = None if self.frame.empty else self.frame.index.max() - pd.Timedelta(days=self.overlap_days)
                try:
                    update = fetch(since)
                    if not update.empty:
                        if self.frame.empty:
                            merged = update
                        else:
                            kept = self.frame.loc[~self.frame.index.isin(update.index)]
                            merged = pd.concat([kept, update])
                        self.frame = merged.loc[~merged.index.duplicated(keep="last")].sort_index()
                except DataError as exc:
                    if self.frame.empty:
                        raise
                    self.error = str(exc)
                    # Keep last successful check; retry after a short cooldown.
                    self.checked = monotonic() - self.refresh_after + min(60, self.refresh_after)
                else:
                    self.error = None
                    self.checked = monotonic()
            return self.frame.copy(), self.error


CRYPTO = {"BTC-USD": "BTC", "ETH-USD": "ETH"}
# First daily candle on Coinbase Exchange; earlier history comes from Yahoo Finance.
COINBASE_START = {"BTC-USD": pd.Timestamp("2015-07-20"), "ETH-USD": pd.Timestamp("2016-05-18")}
# Bitcoin protocol facts: blocks 210,000 / 420,000 / 630,000 / 840,000.
HALVINGS = tuple(pd.Timestamp(d) for d in ("2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"))


def contract_size(raw: pd.DataFrame) -> float | None:
    """Underlying quantity per contract: the first number in the CFTC contract_units text."""
    if "contract_units" not in raw:
        return None
    units = raw["contract_units"].dropna()
    match = re.search(r"\d[\d,]*(?:\.\d+)?", units.iloc[-1]) if not units.empty else None
    return float(match.group().replace(",", "")) if match else None


def coinbase_daily(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows = []
    cursor = start
    url = f"https://api.exchange.coinbase.com/products/{ticker}/candles"
    while cursor <= end:
        stop = min(end + pd.Timedelta(days=1), cursor + pd.Timedelta(days=280))
        rows.extend(json_rows(url, {
            "granularity": 86400, "start": f"{cursor:%Y-%m-%d}T00:00:00Z",
            "end": f"{stop:%Y-%m-%d}T00:00:00Z",
        }))
        cursor = stop
    if not rows:
        raise DataError(f"Coinbase returned no prices for {ticker}.")
    candles = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    dates = pd.to_datetime(candles["time"], unit="s")
    result = candles[["close"]].set_index(pd.DatetimeIndex(dates, name="date"))
    result = result.loc[~result.index.duplicated()]
    return result.loc[(result.index >= start) & (result.index <= end)].sort_index()


def yahoo_daily(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    import yfinance as yf
    from curl_cffi.requests.exceptions import RequestException as CurlRequestException
    from yfinance.exceptions import YFException

    try:
        quotes = yf.Ticker(ticker).history(
            start=start.date(), end=(end + pd.Timedelta(days=1)).date(),
            auto_adjust=False, timeout=10, raise_errors=True,
        )
    except (YFException, CurlRequestException, requests.RequestException) as exc:
        raise DataError(f"Yahoo Finance: {exc}") from exc
    if quotes.empty or "Close" not in quotes:
        raise DataError(f"Yahoo Finance returned no prices for {ticker}.")
    result = quotes[["Close"]].rename(columns={"Close": "close"})
    result.index = pd.DatetimeIndex(result.index).tz_localize(None).normalize()
    result.index.name = "date"
    return result.loc[(result.index >= start) & (result.index <= end)].sort_index()


def fetch_price(market: Market, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if market.price in CRYPTO:
        return coinbase_daily(market.price, start, end)
    return yahoo_daily(market.price, start, end)


def fetch_crypto_history(ticker: str, since: pd.Timestamp | None, end: pd.Timestamp) -> pd.DataFrame:
    """Full daily history: Coinbase, plus a one-off Yahoo backfill for BTC before Coinbase's first candle."""
    first = COINBASE_START[ticker]
    recent = coinbase_daily(ticker, max(first, since) if since is not None else first, end)
    if since is not None or ticker != "BTC-USD":
        return recent
    try:
        early = yahoo_daily(ticker, pd.Timestamp("2014-01-01"), first - pd.Timedelta(days=1))
    except DataError:
        return recent
    return pd.concat([early, recent]).sort_index() if not early.empty else recent
