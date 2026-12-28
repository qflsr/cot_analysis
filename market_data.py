from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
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
                            # The download covers everything from `since` on: drop the cached rows of that window
                            # so rows the source moved or removed (e.g. a relabelled session) do not linger.
                            kept = self.frame.loc[self.frame.index < since] if since is not None else self.frame.iloc[:0]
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


# --- Spot ETF flows (Farside Investors) -------------------------------------------------------------

FARSIDE = {"BTC": "https://farside.co.uk/bitcoin-etf-flow-all-data/",
           "ETH": "https://farside.co.uk/ethereum-etf-flow-all-data/"}
# Issuer names for tickers Farside lists; unknown tickers are shown by ticker only.
FUND_NAMES = {
    "IBIT": "BlackRock", "FBTC": "Fidelity", "BITB": "Bitwise", "ARKB": "Ark 21Shares", "BTCO": "Invesco",
    "EZBC": "Franklin", "BRRR": "Valkyrie", "HODL": "VanEck", "BTCW": "WisdomTree", "MSBT": "Morgan Stanley",
    "GBTC": "Grayscale", "BTC": "Grayscale Mini",
    "ETHA": "BlackRock", "FETH": "Fidelity", "ETHW": "Bitwise", "CETH": "21Shares", "TETH": "21Shares",
    "ETHV": "VanEck", "QETH": "Invesco", "EZET": "Franklin", "ETHE": "Grayscale", "ETH": "Grayscale Mini",
}
TICKER = re.compile(r"^[A-Z]{2,5}$")


@dataclass(frozen=True)
class EtfFlows:
    """Daily net flows in US$ millions: one column per fund ticker, NaN where Farside shows '-'."""
    flows: pd.DataFrame
    total: pd.Series
    fees: dict[str, float]
    names: dict[str, str]


def _text(cell) -> str:
    return " ".join(cell.text_content().replace("\xa0", " ").split())


def _date(text: str) -> pd.Timestamp | None:
    for fmt in ("%d %b %Y", "%d %B %Y"):
        try:
            return pd.Timestamp(datetime.strptime(text, fmt))
        except ValueError:
            pass
    return None


def flow_value(text: str) -> float:
    """'(95.1)' -> -95.1, '1,119.9' -> 1119.9, '-' or blank -> NaN."""
    text = text.strip().replace(",", "").replace("$", "")
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()").strip()
    try:
        value = float(text)
    except ValueError:
        return float("nan")
    return -value if negative else value


def _fee(text: str) -> float:
    value = flow_value(text.replace("%", ""))
    return value / 100 if pd.notna(value) else float("nan")


def parse_farside(html: str) -> EtfFlows:
    """Read the Farside all-data table: header rows (names, tickers, fee), then one row per date."""
    import lxml.html

    best: tuple[list[list[str]], int] | None = None
    for table in lxml.html.fromstring(html).iter("table"):
        rows = [[_text(cell) for cell in row.xpath("./th|./td")] for row in table.iter("tr")]
        rows = [row for row in rows if row]
        dated = sum(_date(row[0]) is not None for row in rows)
        if dated and (best is None or dated > best[1]):
            best = rows, dated
    if best is None:
        raise DataError("Farside: no flow table found on the page.")
    rows = best[0]
    first = next(i for i, row in enumerate(rows) if _date(row[0]) is not None)
    width = max(len(row) for row in rows[first:] if _date(row[0]) is not None)
    header = [row if len(row) == width else [""] * (width - len(row)) + row for row in rows[:first]]

    def tickers_in(row: list[str]) -> int:
        return sum(bool(TICKER.match(cell)) for cell in row[1:])

    ticker_row = max(header, key=tickers_in, default=None)
    if ticker_row is None or tickers_in(ticker_row) < 2:
        raise DataError("Farside: fund tickers not found in the flow table.")
    fee_row = next((row for row in header if row[0].lower().startswith("fee")), None)
    total_col = next((i for row in header for i, cell in enumerate(row) if cell.lower() == "total"), None)

    columns, fees, names = {}, {}, {}
    for i in range(1, width):
        ticker = ticker_row[i]
        if i == total_col or not TICKER.match(ticker):
            continue
        name = ticker if ticker not in columns else f"{ticker} ({i})"
        columns[i] = name
        fees[name] = _fee(fee_row[i]) if fee_row and i < len(fee_row) else float("nan")
        names[name] = FUND_NAMES.get(ticker, "")

    records, dates = [], []
    for row in rows[first:]:
        date = _date(row[0])
        if date is None or len(row) != width:
            continue
        dates.append(date)
        records.append([flow_value(row[i]) for i in range(width)])
    raw = pd.DataFrame(records, index=pd.DatetimeIndex(dates, name="date"))
    raw = raw.loc[~raw.index.duplicated(keep="last")].sort_index()
    flows = raw[list(columns)].rename(columns=columns)
    has_data = flows.notna().any(axis=1)
    flows = flows.loc[has_data]
    total = raw.loc[has_data, total_col] if total_col is not None else flows.sum(axis=1, min_count=1)
    total = total.where(total.notna(), flows.sum(axis=1, min_count=1)).rename("Total")
    if flows.empty:
        raise DataError("Farside: the flow table has no daily rows.")
    return EtfFlows(flows, total, fees, names)


def fetch_etf_flows(coin: str) -> EtfFlows:
    from curl_cffi import requests as browser
    from curl_cffi.requests.exceptions import RequestException as CurlRequestException

    try:
        response = browser.get(FARSIDE[coin], impersonate="chrome", timeout=30)
        response.raise_for_status()
    except CurlRequestException as exc:
        raise DataError(f"farside.co.uk: {exc}") from exc
    return parse_farside(response.text)


@dataclass
class Snapshot:
    """Latest successful result of a full download, kept when a later refresh fails."""
    refresh_after: float = 3600
    value: object = field(default=None, init=False)
    checked: float | None = field(default=None, init=False)
    error: str | None = field(default=None, init=False)
    lock: Lock = field(default_factory=Lock, init=False)

    def read(self, fetch: Callable[[], object], *, force: bool = False) -> tuple[object, str | None]:
        with self.lock:
            if force or self.checked is None or monotonic() - self.checked >= self.refresh_after:
                try:
                    self.value = fetch()
                except DataError as exc:
                    if self.value is None:
                        raise
                    self.error = str(exc)
                    self.checked = monotonic() - self.refresh_after + min(60, self.refresh_after)
                else:
                    self.error = None
                    self.checked = monotonic()
            return self.value, self.error
