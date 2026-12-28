"""Data source check: which feeds answer from this machine, and how much history they have.

Opened from the app with ?diag=1 in the URL. Read-only: it only downloads small samples.
"""
from __future__ import annotations

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (cot-positioning data check)"}
MONTH_CODES = "FGHJKMNQUVXZ"


def _ms(timestamp: pd.Timestamp) -> int:
    return int(timestamp.timestamp() * 1000)


def _get(url: str, **kwargs) -> requests.Response:
    response = requests.get(url, headers=HEADERS, timeout=(10, 30), **kwargs)
    response.raise_for_status()
    return response


def _span(dates) -> str:
    dates = pd.to_datetime(pd.Series(list(dates)), utc=True).dropna()
    if dates.empty:
        return "no rows"
    return f"{len(dates):,} rows, {dates.min():%Y-%m-%d} → {dates.max():%Y-%m-%d}"


def last_fridays(count: int) -> list[pd.Timestamp]:
    """Next CME crypto expiries: last Friday of each month, starting this month."""
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    result, month = [], today.replace(day=1)
    while len(result) < count:
        last_day = month + pd.offsets.MonthEnd(0)
        friday = last_day - pd.Timedelta(days=(last_day.weekday() - 4) % 7)
        if friday >= today:
            result.append(friday)
        month += pd.offsets.MonthBegin(1)
    return result


# --- checks: each returns a short detail string or raises ---------------------------------------------

def yahoo_continuous(symbol: str) -> str:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    history = ticker.history(period="max", auto_adjust=False, timeout=20)
    if history.empty:
        raise RuntimeError("no rows")
    detail = f"{_span(history.index)}, last close {history['Close'].iloc[-1]:,.0f}"
    try:
        info = ticker.info
        contract = info.get("shortName") or info.get("longName")
        expiry = info.get("expireIsoDate") or info.get("expireDate")
        if contract or expiry:
            detail += f" · contract now: {contract} (expiry {expiry})"
    except Exception as exc:  # info is optional, history is what matters
        detail += f" · contract info unavailable ({type(exc).__name__})"
    return detail


def yahoo_contracts(root: str) -> str:
    """Individual monthly contracts (e.g. BTCF27.CME) give exact expiries; continuous series do not."""
    import yfinance as yf

    found, missing = [], []
    for expiry in last_fridays(3):
        symbol = f"{root}{MONTH_CODES[expiry.month - 1]}{expiry:%y}.CME"
        try:
            history = yf.Ticker(symbol).history(period="1mo", auto_adjust=False, timeout=15)
        except Exception:
            history = pd.DataFrame()
        if history.empty:
            missing.append(symbol)
        else:
            found.append(f"{symbol} ({len(history)} days, last {history['Close'].iloc[-1]:,.0f})")
    if not found:
        raise RuntimeError(f"none found: {', '.join(missing)}")
    return "; ".join(found) + (f" · missing: {', '.join(missing)}" if missing else "")


def coinbase_hourly(product: str) -> str:
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(hours=48)
    rows = _get(f"https://api.exchange.coinbase.com/products/{product}/candles",
                params={"granularity": 3600, "start": start.isoformat(), "end": end.isoformat()}).json()
    return _span(pd.to_datetime([row[0] for row in rows], unit="s")) + " (hourly, last 48 h)"


def binance_files(symbol: str) -> str:
    """Binance public data files (not the trading API): monthly funding history."""
    base = "https://data.binance.vision/data/futures/um/monthly/fundingRate"
    last_month = (pd.Timestamp.now(tz="UTC").tz_localize(None).replace(day=1) - pd.Timedelta(days=1))
    parts = []
    for month in (last_month, pd.Timestamp("2020-01-01")):
        url = f"{base}/{symbol}/{symbol}-fundingRate-{month:%Y-%m}.zip"
        archive = zipfile.ZipFile(io.BytesIO(_get(url).content))
        frame = pd.read_csv(archive.open(archive.namelist()[0]))
        rate_col = next(c for c in frame if "rate" in c.lower())
        parts.append(f"{month:%Y-%m}: {len(frame)} rates, mean {frame[rate_col].mean():.5%}")
    return " · ".join(parts)


def binance_api(symbol: str) -> str:
    rows = _get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": symbol, "limit": 5}).json()
    return f"{len(rows)} rates, last {float(rows[-1]['fundingRate']):.5%}"


def binance_metrics(symbol: str) -> str:
    """Daily open interest file for the perpetual."""
    day = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=2)
    url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{day:%Y-%m-%d}.zip"
    archive = zipfile.ZipFile(io.BytesIO(_get(url).content))
    frame = pd.read_csv(archive.open(archive.namelist()[0]))
    oi = next((c for c in frame if "open_interest_value" in c), None)
    return f"{day:%Y-%m-%d}: {len(frame)} rows" + (f", OI {frame[oi].iloc[-1] / 1e9:,.1f} bn USD" if oi else "")


def kraken(symbol: str) -> str:
    rows = _get("https://futures.kraken.com/derivatives/api/v3/historicalfundingrates",
                params={"symbol": symbol}).json().get("rates", [])
    return _span([row["timestamp"] for row in rows])


def okx(inst: str) -> str:
    rows = _get("https://www.okx.com/api/v5/public/funding-rate-history",
                params={"instId": inst, "limit": 100}).json()["data"]
    oi = _get("https://www.okx.com/api/v5/public/open-interest", params={"instId": inst}).json()["data"]
    detail = _span(pd.to_datetime([int(r["fundingTime"]) for r in rows], unit="ms")) + " (one page)"
    if oi:
        detail += f" · OI {float(oi[0].get('oiUsd', 0)) / 1e9:,.1f} bn USD"
    return detail


def bybit(symbol: str) -> str:
    data = _get("https://api.bybit.com/v5/market/funding/history",
                params={"category": "linear", "symbol": symbol, "limit": 10}).json()
    rows = data["result"]["list"]
    return _span(pd.to_datetime([int(r["fundingRateTimestamp"]) for r in rows], unit="ms"))


def hyperliquid(coin: str) -> str:
    url = "https://api.hyperliquid.xyz/info"
    start = _ms(pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2))
    response = requests.post(url, json={"type": "fundingHistory", "coin": coin, "startTime": start},
                             headers=HEADERS, timeout=(10, 30))
    response.raise_for_status()
    return _span(pd.to_datetime([row["time"] for row in response.json()], unit="ms")) + " (last 48 h)"


def farside(coin: str) -> str:
    from market_data import fetch_etf_flows

    etf = fetch_etf_flows(coin)
    return f"{_span(etf.flows.index)}, {len(etf.flows.columns)} funds"


def roll_check(root: str, continuous: str, months: int = 8) -> str:
    """Which contract does the continuous series follow around each recent expiry?

    Compares the continuous close with the expiring and the next monthly contract on the days around each
    expiry: last day equal to the old contract, first day equal to the new one.
    """
    import yfinance as yf

    from derivatives import cme_expiry, contract_symbol

    def closes(symbol: str) -> pd.Series:
        history = yf.Ticker(symbol).history(period="2y", auto_adjust=False, timeout=20)
        if history.empty:
            return pd.Series(dtype=float)
        series = history["Close"].dropna()
        series.index = pd.DatetimeIndex(series.index).tz_localize(None).normalize()
        return series

    cont = closes(continuous)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    found, missing = [], []
    for back in range(months, 0, -1):
        period = today.to_period("M") - back
        expiry = cme_expiry(period.year, period.month)
        following = period + 1
        old_symbol = contract_symbol(root, expiry)
        new_symbol = contract_symbol(root, cme_expiry(following.year, following.month))
        old, new = closes(old_symbol), closes(new_symbol)
        if old.empty:
            missing.append(old_symbol.removesuffix(".CME"))
            continue
        days = cont.loc[expiry - pd.Timedelta(days=10):expiry + pd.Timedelta(days=5)]

        def matches(day, series):
            return day in series.index and abs(days[day] / series[day] - 1) < 1e-4

        last_old = next((d for d in reversed(days.index) if matches(d, old)), None)
        first_new = next((d for d in days.index if (last_old is None or d > last_old) and matches(d, new)), None)
        label = f"{old_symbol.removesuffix('.CME')} (expiry {expiry:%d %b %y})"
        if last_old is None or first_new is None:
            found.append(f"{label}: no clear match")
        else:
            found.append(f"{label}: old until {last_old:%d %b}, new from {first_new:%d %b}")
    if not found:
        raise RuntimeError(f"expired contracts not on Yahoo: {', '.join(missing)}")
    return " | ".join(found) + (f" · not on Yahoo: {', '.join(missing)}" if missing else "")


def binance_estimate_check(symbol: str) -> str:
    """Binance funding rebuilt from the 1-minute premium index vs the official rates, over the last full month."""
    import numpy as np

    from derivatives import _binance_file, binance_estimated_funding

    month = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M") - 1
    official = _binance_file(f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/"
                             f"{symbol}-fundingRate-{month}.zip")
    if official is None or official.empty:
        raise RuntimeError(f"no official file for {month}")
    time_col = next(c for c in official if "time" in c.lower())
    rate_col = next(c for c in official if "rate" in c.lower())
    times = pd.DatetimeIndex(pd.to_datetime(official[time_col], unit="ms")).round("min")
    actual = pd.Series(official[rate_col].astype(float).to_numpy(), index=times)
    hours = float(official["funding_interval_hours"].iloc[0]) if "funding_interval_hours" in official else 8.0
    estimate = binance_estimated_funding(symbol, times, hours=hours)
    pair = pd.concat([actual.rename("actual"), estimate.rename("estimate")], axis=1).dropna()
    if pair.empty:
        raise RuntimeError("no overlapping intervals")
    gap = (pair["estimate"] - pair["actual"]) * 100  # percentage points per interval
    per_year = 24 * 365 / hours
    exact = (gap.abs() < 0.00005).mean()
    return (f"{month}: {len(pair)} intervals · mean gap {gap.mean():+.5f} pp per {hours:.0f} h "
            f"(= {gap.mean() * per_year:+.2f} pp per year) · mean |gap| {gap.abs().mean():.5f} pp "
            f"(= {gap.abs().mean() * per_year:.2f} pp per year) · max |gap| {gap.abs().max():.5f} pp · "
            f"within 0.00005 pp: {exact:.0%} · correlation {np.corrcoef(pair['actual'], pair['estimate'])[0, 1]:.3f}")


def yahoo_close_check(symbol: str = "BTC=F") -> str:
    """Is Yahoo's daily close the 15:00 Chicago settlement? Two years of hourly bars: for each regular day,
    compare the close with the price at 15:00 (close of the 14:00 bar) and at 16:00 (close of the 15:00 bar)."""
    import yfinance as yf

    from derivatives import expiries, no_settlement_days

    ticker = yf.Ticker(symbol)
    daily = ticker.history(period="2y", auto_adjust=False, timeout=30)["Close"].dropna()
    hourly = ticker.history(period="730d", interval="60m", auto_adjust=False, timeout=30)["Close"].dropna()
    if daily.empty or hourly.empty:
        raise RuntimeError("no data")
    hourly.index = pd.DatetimeIndex(hourly.index).tz_convert("America/Chicago").tz_localize(None)
    daily.index = pd.DatetimeIndex(daily.index).tz_localize(None).normalize()
    skip = set(no_settlement_days(daily.index.min(), daily.index.max()).index)
    skip |= set(expiries(daily.index.min() - pd.Timedelta(days=40), daily.index.max()))
    at15 = at16 = 0
    odd = []
    for day, close in daily.items():
        if day in skip:
            continue
        p15 = hourly.get(day + pd.Timedelta(hours=14))
        p16 = hourly.get(day + pd.Timedelta(hours=15))
        if p15 is None or p16 is None or pd.isna(p15) or pd.isna(p16):
            continue
        g15, g16 = abs(close / p15 - 1), abs(close / p16 - 1)
        if g15 <= g16:
            at15 += 1
        else:
            at16 += 1
            odd.append(f"{day:%d %b %y} (close {close:,.0f}, 15:00 {p15:,.0f}, 16:00 {p16:,.0f})")
    total = at15 + at16
    if not total:
        raise RuntimeError("no day with hourly data")
    return (f"{total} regular days: close nearer the 15:00 price on {at15} ({at15 / total:.0%}), nearer 16:00 on "
            f"{at16}" + (f" · 16:00 days: {'; '.join(odd[-10:])}" if odd else ""))


def treasury_bills() -> str:
    """US Treasury daily bill rates: coupon equivalent (365-day yield) for 4, 6 and 8-week bills."""
    year = pd.Timestamp.now(tz="UTC").year
    url = (f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
           f"{year}/all?type=daily_treasury_bill_rates&field_tdr_date_value={year}&page&_format=csv")
    frame = pd.read_csv(io.StringIO(_get(url).text))
    dates = pd.to_datetime(frame["Date"], format="%m/%d/%Y")
    columns = [c for c in frame if "COUPON EQUIVALENT" in c.upper() and c.split()[0] in ("4", "6", "8")]
    last = frame.loc[dates.idxmax(), columns]
    return f"{_span(dates)} · last: " + ", ".join(f"{c.split()[0]} weeks {v}%" for c, v in last.items())


CHECKS = [
    ("CME basis", "Yahoo BTC=F (continuous)", lambda: yahoo_continuous("BTC=F")),
    ("CME basis", "Yahoo ETH=F (continuous)", lambda: yahoo_continuous("ETH=F")),
    ("CME basis", "Yahoo BTC monthly contracts", lambda: yahoo_contracts("BTC")),
    ("CME basis", "Yahoo ETH monthly contracts", lambda: yahoo_contracts("ETH")),
    ("CME close", "Yahoo daily close vs 15:00 / 16:00 prices, 2 years (BTC=F)", lambda: yahoo_close_check("BTC=F")),
    ("CME close", "Yahoo daily close vs 15:00 / 16:00 prices, 2 years (ETH=F)", lambda: yahoo_close_check("ETH=F")),
    ("CME roll", "BTC=F roll vs monthly contracts", lambda: roll_check("BTC", "BTC=F")),
    ("CME roll", "ETH=F roll vs monthly contracts", lambda: roll_check("ETH", "ETH=F")),
    ("Spot", "Coinbase hourly BTC-USD", lambda: coinbase_hourly("BTC-USD")),
    ("Rates", "US Treasury bill rates (4, 6, 8 weeks)", treasury_bills),
    ("Funding", "Binance files BTCUSDT", lambda: binance_files("BTCUSDT")),
    ("Funding", "Binance estimate vs official, BTCUSDT", lambda: binance_estimate_check("BTCUSDT")),
    ("Funding", "Binance estimate vs official, ETHUSDT", lambda: binance_estimate_check("ETHUSDT")),
    ("Funding", "Binance files ETHUSDT", lambda: binance_files("ETHUSDT")),
    ("Funding", "Binance API (expected blocked in US)", lambda: binance_api("BTCUSDT")),
    ("Open interest", "Binance files metrics BTCUSDT", lambda: binance_metrics("BTCUSDT")),
    ("Funding", "Kraken PF_XBTUSD", lambda: kraken("PF_XBTUSD")),
    ("Funding", "OKX BTC-USDT-SWAP", lambda: okx("BTC-USDT-SWAP")),
    ("Funding", "Bybit BTCUSDT (expected blocked in US)", lambda: bybit("BTCUSDT")),
    ("Funding", "Hyperliquid BTC", lambda: hyperliquid("BTC")),
    ("ETF flows", "Farside BTC", lambda: farside("BTC")),
    ("ETF flows", "Farside ETH", lambda: farside("ETH")),
]


def run_check(item) -> dict:
    group, name, check = item
    started = time.monotonic()
    try:
        detail, status = check(), "OK"
    except Exception as exc:
        detail, status = f"{type(exc).__name__}: {str(exc)[:200]}", "FAILED"
    return {"Group": group, "Source": name, "Status": status, "Detail": detail,
            "Seconds": round(time.monotonic() - started, 1)}


def run_all() -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=6) as pool:
        return pd.DataFrame(list(pool.map(run_check, CHECKS)))


def page() -> None:
    import streamlit as st

    st.title("Data source check")
    st.write("Tests each source from this machine. Run it locally and on the deployed app: "
             "cloud servers are often blocked by exchanges.")
    if st.button("Run checks", type="primary"):
        with st.spinner("Contacting sources…"):
            results = run_all()
        results.insert(0, "Run at (UTC)", f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}")
        st.dataframe(results.drop(columns="Run at (UTC)"), hide_index=True, width="stretch")
        st.download_button("Download results (CSV)", results.to_csv(index=False).encode("utf-8-sig"),
                           "data-source-check.csv", "text/csv")
        st.code(results.drop(columns="Run at (UTC)").to_string(index=False), language=None)
