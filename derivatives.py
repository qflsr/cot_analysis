"""CME basis and perpetual funding: downloads and calculations.

Basis: CME front-month futures close (Yahoo Finance) against the Coinbase spot price at the same hour.
Funding: perpetual funding rates from several venues, annualised (Binance is the reference).
"""
from __future__ import annotations

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from dateutil.easter import easter

from market_data import DataError

HEADERS = {"User-Agent": "Mozilla/5.0 (cot-positioning)"}
# CME daily settlement for crypto futures: 15:00 Chicago time. Expiry: 16:00 London on the last trade date.
SETTLEMENT = (15, "America/Chicago")
EXPIRY = (16, "Europe/London")
MIN_DAYS = 10  # below this, annualising a tiny premium over a few days is mostly noise
FUTURES = {"BTC": "BTC=F", "ETH": "ETH=F"}
SPOT = {"BTC": "BTC-USD", "ETH": "ETH-USD"}
CME_START = {"BTC": pd.Timestamp("2017-12-17"), "ETH": pd.Timestamp("2021-02-07")}
MONTH_CODES = "FGHJKMNQUVXZ"
VENUE_COLORS = {"Binance": "#e11d48", "OKX": "#0d9488", "Hyperliquid": "#7c3aed", "Bybit": "#2563eb"}
VENUES = {  # venue: (symbol per coin, first day of history to request)
    "Binance": ({"BTC": "BTCUSDT", "ETH": "ETHUSDT"}, pd.Timestamp("2019-09-01")),
    "OKX": ({"BTC": "BTC-USDT-SWAP", "ETH": "ETH-USDT-SWAP"}, None),
    "Hyperliquid": ({"BTC": "BTC", "ETH": "ETH"}, pd.Timestamp("2023-05-12")),
    "Bybit": ({"BTC": "BTCUSDT", "ETH": "ETHUSDT"}, pd.Timestamp("2020-03-25")),
}


def get_json(url: str, params: dict | None = None, payload: dict | None = None, attempts: int = 4):
    """GET (or POST with payload) a JSON document; waits and retries on rate limits and server errors."""
    host = requests.utils.urlparse(url).hostname
    for attempt in range(attempts):
        try:
            if payload is None:
                response = requests.get(url, params=params, headers=HEADERS, timeout=(10, 30))
            else:
                response = requests.post(url, json=payload, headers=HEADERS, timeout=(10, 30))
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < attempts - 1:
                    time.sleep(float(response.headers.get("Retry-After") or 2 ** attempt))
                    continue
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == attempts - 1:
                raise DataError(f"{host}: {exc}") from exc
            time.sleep(2 ** attempt)
        except (requests.RequestException, ValueError) as exc:
            detail = getattr(getattr(exc, "response", None), "text", "")[:200]
            raise DataError(f"{host}: {exc} {detail}".strip()) from exc
    raise DataError(f"{host}: no answer after {attempts} attempts")


def _ms(timestamp: pd.Timestamp) -> int:
    return int(pd.Timestamp(timestamp).tz_localize(None).timestamp() * 1000)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


# --- CME calendar ------------------------------------------------------------------------------------------

def cme_expiry(year: int, month: int) -> pd.Timestamp:
    """Last trade date: last Friday of the month, the day before if it is Christmas or Good Friday."""
    last_day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    friday = last_day - pd.Timedelta(days=(last_day.weekday() - 4) % 7)
    holidays = {pd.Timestamp(year=year, month=12, day=25), pd.Timestamp(easter(year)) - pd.Timedelta(days=2)}
    return friday - pd.Timedelta(days=1) if friday in holidays else friday


def expiries(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    months = pd.period_range(start.to_period("M"), (end + pd.DateOffset(months=2)).to_period("M"), freq="M")
    return pd.DatetimeIndex([cme_expiry(p.year, p.month) for p in months])


def at_local_hour(dates: pd.DatetimeIndex, rule: tuple[int, str]) -> pd.DatetimeIndex:
    """Each date at a local clock hour, as naive UTC."""
    hour, zone = rule
    local = (dates.normalize() + pd.Timedelta(hours=hour)).tz_localize(zone)
    return local.tz_convert("UTC").tz_localize(None)


def front_contracts(dates: pd.DatetimeIndex) -> pd.Series:
    """Expiry of the front month on each trade date: the first last-trade date after that day.

    On a last trade date the settlement (15:00 Chicago) comes after expiry (16:00 London), so the
    quoted front month is already the next contract.
    """
    if dates.empty:
        return pd.Series(dtype="datetime64[ns]")
    calendar = expiries(dates.min(), dates.max())
    position = calendar.searchsorted(dates.normalize(), side="right")
    return pd.Series(calendar[position], index=dates)


def no_settlement_days(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Trade dates without the regular 15:00 Chicago settlement of CME crypto futures, with the reason.

    US exchange holidays (no settlement), and the early 12:00 CT settlement on the day after Thanksgiving and
    on 24 December (CME holiday settlement schedules).
    """
    from pandas.tseries.holiday import (GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                        USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)

    # New Year's Day on a Saturday is not moved to Friday 31 December: CME stays open that day.
    rules = [Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr,
             USPresidentsDay, GoodFriday, USMemorialDay,
             Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay,
             USThanksgivingDay, Holiday("Christmas", month=12, day=25, observance=nearest_workday)]
    days = {}
    for rule in rules:
        for day in rule.dates(start - pd.Timedelta(days=7), end + pd.Timedelta(days=7)):
            days[pd.Timestamp(day)] = "US holiday: no settlement"
    for thanksgiving in USThanksgivingDay.dates(start - pd.Timedelta(days=7), end + pd.Timedelta(days=7)):
        days.setdefault(pd.Timestamp(thanksgiving) + pd.Timedelta(days=1), "Early settlement 12:00 CT")
    for year in range(start.year, end.year + 1):
        eve = pd.Timestamp(year=year, month=12, day=24)
        if eve.weekday() < 5:
            days.setdefault(eve, "Early settlement 12:00 CT")
    return pd.Series(days, dtype=object).sort_index()


def contract_symbol(root: str, expiry: pd.Timestamp) -> str:
    return f"{root}{MONTH_CODES[expiry.month - 1]}{expiry:%y}.CME"


# --- basis -------------------------------------------------------------------------------------------------

def basis_frame(futures: pd.Series, spot_hourly: pd.Series, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily CME basis.

    futures: front-month daily close by trade date. spot_hourly: spot price at the start of each UTC hour.
    Premium (%) = futures / spot - 1 with spot taken at the CME settlement hour.
    Annualised (%) = premium x 365 / days to expiry; left empty within MIN_DAYS of expiry.
    No premium on days whose Yahoo close is not a 15:00 Chicago price of the front month: expiry days (the
    close is the expiring contract's final settlement at 16:00 London) and days without the regular
    settlement (US holidays, early settlements), weekend rows, and the session still in progress (its close is
    the latest trade, not a settlement). The reason is in the "Excluded" column.
    """
    futures = futures.dropna().sort_index()
    futures = futures.loc[~futures.index.duplicated(keep="last")]
    settle = at_local_hour(futures.index, SETTLEMENT)
    spot = spot_hourly.dropna().sort_index()
    spot = spot.loc[~spot.index.duplicated(keep="last")].reindex(settle).to_numpy()
    expiry = front_contracts(futures.index)
    expiry_time = at_local_hour(pd.DatetimeIndex(expiry.to_numpy()), EXPIRY)
    days = (expiry_time - settle) / pd.Timedelta(days=1)
    frame = pd.DataFrame({"Futures": futures.to_numpy(), "Spot": spot, "Expiry": expiry.to_numpy(),
                          "Days to expiry": days}, index=futures.index)
    excluded = pd.Series("", index=frame.index, dtype=object)
    if len(frame):
        special = no_settlement_days(frame.index.min(), frame.index.max())
        excluded.loc[frame.index.isin(special.index)] = special.reindex(frame.index).dropna()
        calendar = expiries(frame.index.min() - pd.Timedelta(days=40), frame.index.max())
        excluded.loc[frame.index.isin(calendar)] = "Expiry day: final settlement of the expiring contract"
        finished = last_completed_session(_now() if now is None else now)
        excluded.loc[frame.index > finished] = "Session not finished: latest trade, not a settlement"
        excluded.loc[frame.index.weekday >= 5] = "Weekend: no CME settlement"
    frame["Excluded"] = excluded
    frame["Premium (%)"] = (100 * (frame["Futures"] / frame["Spot"] - 1)).where(excluded == "")
    frame["Annualised basis (%)"] = (frame["Premium (%)"] * 365 / frame["Days to expiry"]).where(
        frame["Days to expiry"] >= MIN_DAYS)
    return frame


def fetch_futures(coin: str, since: pd.Timestamp | None) -> pd.DataFrame:
    from market_data import yahoo_daily

    start = CME_START[coin] if since is None else since
    return yahoo_daily(FUTURES[coin], start, _now().normalize())


def fetch_spot_hourly(coin: str, since: pd.Timestamp | None, start: pd.Timestamp) -> pd.DataFrame:
    """Coinbase hourly candles (open price at the start of each hour).

    Coinbase refuses requests spanning more than 300 candles, and both ends count: windows of 299 hours.
    """
    url = f"https://api.exchange.coinbase.com/products/{SPOT[coin]}/candles"
    first = (start if since is None else since).floor("h")
    end = _now().floor("h")
    chunks = []
    cursor = first
    while cursor < end:
        stop = min(end, cursor + pd.Timedelta(hours=298))
        chunks.append((cursor, stop))
        cursor = stop + pd.Timedelta(hours=1)

    def page(window):
        a, b = window
        return get_json(url, {"granularity": 3600, "start": f"{a:%Y-%m-%dT%H:%M:%SZ}", "end": f"{b:%Y-%m-%dT%H:%M:%SZ}"})

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for result in pool.map(page, chunks) for row in result]
    if not rows:
        raise DataError(f"Coinbase returned no hourly prices for {SPOT[coin]}.")
    candles = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    result = candles[["open"]].set_index(pd.DatetimeIndex(pd.to_datetime(candles["time"], unit="s"), name="time"))
    return result.loc[~result.index.duplicated()].sort_index()


def curve_table(quotes: list[tuple[str, pd.Timestamp, pd.Timestamp, float]], spot_hourly: pd.Series,
                now: pd.Timestamp) -> pd.DataFrame:
    """quotes: (contract, expiry, trade date of the last price, last price).

    Only finished sessions are used (option a): each contract's daily close is compared with spot at the
    settlement hour of the same day. Deferred months trade rarely, so their last close can be days old; those
    rows are flagged.
    """
    spot = spot_hourly.dropna().sort_index()
    newest = max((q[2] for q in quotes), default=None)
    rows = []
    for contract, expiry, date, price in quotes:
        priced_at = min(at_local_hour(pd.DatetimeIndex([date]), SETTLEMENT)[0], now)
        reference = spot.asof(priced_at) if not spot.empty and priced_at >= spot.index[0] else float("nan")
        days = (at_local_hour(pd.DatetimeIndex([expiry]), EXPIRY)[0] - priced_at) / pd.Timedelta(days=1)
        special = no_settlement_days(date, date)
        irregular = date in special.index or date == expiry
        premium = float("nan") if irregular else 100 * (price / reference - 1)
        note = ("no regular settlement that day" if irregular else "") or ("stale price" if date < newest else "")
        rows.append({"Contract": contract, "Expiry": expiry, "Days": days, "Price": price,
                     "Price date": date, "Spot then": reference, "Premium (%)": premium,
                     "Annualised basis (%)": premium * 365 / days if days >= MIN_DAYS else float("nan"),
                     "Note": note})
    return pd.DataFrame(rows)


def curve(coin: str, spot_hourly: pd.Series, months: int = 6) -> pd.DataFrame:
    """Current CME curve from the individual monthly contracts on Yahoo Finance."""
    import yfinance as yf

    today = _now().normalize()
    calendar = [e for e in expiries(today, today + pd.DateOffset(months=months)) if e >= today][:months]
    last_session = last_completed_session(_now())
    quotes = []
    for expiry in calendar:
        symbol = contract_symbol(coin, expiry)
        try:
            history = yf.Ticker(symbol).history(period="1mo", auto_adjust=False, timeout=10)
        except Exception:
            continue
        history = history.dropna(subset=["Close"])
        history.index = pd.DatetimeIndex(history.index).tz_localize(None).normalize()
        history = history.loc[history.index <= last_session]
        if history.empty:
            continue
        quotes.append((symbol.removesuffix(".CME"), expiry, history.index[-1], float(history["Close"].iloc[-1])))
    return curve_table(quotes, spot_hourly, _now())


def last_completed_session(now: pd.Timestamp) -> pd.Timestamp:
    """Trade date of the last finished CME session (it closes at 16:00 Chicago): today after 16:15, else the day
    before; weekends roll back to Friday (no session settles on Saturday or Sunday)."""
    local = now.tz_localize("UTC").tz_convert("America/Chicago")
    date = local.normalize().tz_localize(None)
    if local.hour * 60 + local.minute < 16 * 60 + 15:
        date -= pd.Timedelta(days=1)
    while date.weekday() >= 5:
        date -= pd.Timedelta(days=1)
    return date


def spot_at_settlement(spot_hourly: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Spot at the 15:00 Chicago settlement hour of each date (NaN when that hour is missing)."""
    spot = spot_hourly.dropna().sort_index()
    spot = spot.loc[~spot.index.duplicated(keep="last")]
    return pd.Series(spot.reindex(at_local_hour(dates, SETTLEMENT)).to_numpy(), index=dates)


TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
            "{year}/all?type=daily_treasury_bill_rates&field_tdr_date_value={year}&page&_format=csv")


def to_365_days(dates: pd.DatetimeIndex, yields: pd.Series) -> pd.Series:
    """Treasury coupon equivalents use a 366-day year when the year after the date contains 29 February;
    restate those on 365 days, the day count of the annualised basis."""
    def leap_ahead(day: pd.Timestamp) -> bool:
        for year in (day.year, day.year + 1):
            try:
                feb29 = pd.Timestamp(year=year, month=2, day=29)
            except ValueError:
                continue
            if day < feb29 <= day + pd.DateOffset(years=1):
                return True
        return False

    factor = pd.Series([365 / 366 if leap_ahead(d) else 1.0 for d in dates], index=yields.index)
    return yields * factor


def treasury_bill_frame(text: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text))
    column = next(c for c in frame if c.upper().startswith("4 WEEKS") and "COUPON" in c.upper())
    dates = pd.DatetimeIndex(pd.to_datetime(frame["Date"], format="%m/%d/%Y"), name="date")
    values = pd.Series(pd.to_numeric(frame[column], errors="coerce").to_numpy(), index=dates)
    values = to_365_days(dates, values)
    return values.rename("close").to_frame().dropna().sort_index()


def fetch_rates(since: pd.Timestamp | None) -> pd.DataFrame:
    """US Treasury 4-week bill, coupon equivalent (yield on the purchase price), on a 365-day year (%)."""
    first = 2017 if since is None else since.year
    frames = []
    for year in range(first, _now().year + 1):
        try:
            response = requests.get(TREASURY.format(year=year), headers=HEADERS, timeout=(10, 30))
            response.raise_for_status()
        except requests.RequestException as exc:
            raise DataError(f"home.treasury.gov: {exc}") from exc
        frames.append(treasury_bill_frame(response.text))
    if not frames:
        raise DataError("US Treasury: no bill rates.")
    return pd.concat(frames).sort_index()


# --- funding -----------------------------------------------------------------------------------------------
# Each fetcher returns raw events: index = funding time (UTC), column "hourly" = rate per hour of exposure.

def _events(times, rates, hours, estimated: bool = False) -> pd.DataFrame:
    """Funding events: rate per hour of exposure. Times are rounded to the minute so the same funding time
    from two sources (official file, estimate) is one row. 'estimated' marks rates rebuilt by this app."""
    frame = pd.DataFrame({"hourly": pd.to_numeric(pd.Series(list(rates)), errors="coerce").to_numpy()
                          / pd.Series(list(hours), dtype=float).to_numpy(),
                          "hours": pd.Series(list(hours), dtype=float).to_numpy(),
                          "estimated": estimated},
                         index=pd.DatetimeIndex(pd.to_datetime(list(times), unit="ms"), name="time").round("min"))
    frame = frame.dropna(subset=["hourly"])
    return frame.loc[~frame.index.duplicated(keep="last")].sort_index()


def _binance_file(url: str) -> pd.DataFrame | None:
    try:
        response = requests.get(url, headers=HEADERS, timeout=(10, 30))
    except requests.RequestException as exc:
        raise DataError(f"data.binance.vision: {exc}") from exc
    if response.status_code == 404:
        return None
    try:
        response.raise_for_status()
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        frame = pd.read_csv(archive.open(archive.namelist()[0]))
    except (requests.RequestException, zipfile.BadZipFile, ValueError) as exc:
        raise DataError(f"data.binance.vision: {exc}") from exc
    if not str(frame.columns[0]).replace("_", "").isalpha():  # some files have no header row
        frame = pd.read_csv(archive.open(archive.namelist()[0]), header=None,
                            names=["calc_time", "funding_interval_hours", "last_funding_rate"])
    return frame


def binance_funding(symbol: str, since: pd.Timestamp | None, first: pd.Timestamp) -> pd.DataFrame:
    """Binance API (official, up to date; refused from US servers). Otherwise the official monthly files,
    then, for the days after the last published month, rates rebuilt from the daily premium index files
    (marked estimated; replaced by official rates once Binance publishes the month)."""
    try:
        return binance_api_funding(symbol, since, first)
    except DataError:
        pass
    try:
        official = binance_file_funding(symbol, since, first)
    except DataError:
        official = pd.DataFrame(columns=["hourly", "hours", "estimated"])
    if official.empty:
        if since is None:
            raise DataError(f"Binance: no funding data for {symbol}.")
        last, hours = since.floor("h"), 8.0
    else:
        last, hours = official.index.max(), float(official["hours"].iloc[-1])
    step = pd.Timedelta(hours=hours)
    times = pd.date_range(last + step, _now().floor("h"), freq=step)
    estimate = pd.Series(dtype=float)
    if len(times):
        try:
            estimate = binance_estimated_funding(symbol, times, hours=hours)
        except DataError:
            estimate = pd.Series(dtype=float)
    estimated = _events([_ms(t) for t in estimate.index], estimate.to_numpy(), [hours] * len(estimate),
                        estimated=True)
    parts = [p for p in (official, estimated) if not p.empty]
    if not parts:
        return official
    combined = pd.concat(parts)
    return combined.loc[~combined.index.duplicated(keep="first")].sort_index()


def binance_api_funding(symbol: str, since: pd.Timestamp | None, first: pd.Timestamp) -> pd.DataFrame:
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    cursor, rows = _ms(first if since is None else since), []
    for _ in range(100):
        page = get_json(url, {"symbol": symbol, "startTime": cursor, "limit": 1000})
        if not page:
            break
        rows += page
        cursor = int(page[-1]["fundingTime"]) + 1
        if len(page) < 1000:
            break
    if not rows:
        raise DataError(f"Binance API: no funding data for {symbol}.")
    times = pd.Series([int(r["fundingTime"]) for r in rows])
    hours = times.diff().div(3.6e6).round().bfill().clip(lower=1).fillna(8)
    return _events(times, [r["fundingRate"] for r in rows], hours)


def bybit_funding(symbol: str, since: pd.Timestamp | None, first: pd.Timestamp) -> pd.DataFrame:
    """Bybit pages backwards from the end time, 200 rates per call. Refused from US servers."""
    url = "https://api.bybit.com/v5/market/funding/history"
    stop, end, rows = _ms(first if since is None else since), _ms(_now()), []
    for _ in range(100):
        data = get_json(url, {"category": "linear", "symbol": symbol, "endTime": end, "limit": 200})
        page = data.get("result", {}).get("list", [])
        if not page:
            break
        rows += page
        oldest = min(int(r["fundingRateTimestamp"]) for r in page)
        if oldest <= stop or len(page) < 200:
            break
        end = oldest - 1
    if not rows:
        raise DataError(f"Bybit: no funding data for {symbol}.")
    times = pd.Series(sorted(int(r["fundingRateTimestamp"]) for r in rows))
    step = times.diff().median() / 3.6e6 if len(times) > 1 else 8
    return _events([int(r["fundingRateTimestamp"]) for r in rows], [r["fundingRate"] for r in rows],
                   [step] * len(rows))


def binance_file_funding(symbol: str, since: pd.Timestamp | None, first: pd.Timestamp) -> pd.DataFrame:
    """Binance public data files: one per month, published after the month ends (there are no daily files)."""
    base = "https://data.binance.vision/data/futures/um"
    start = (first if since is None else since).to_period("M")
    urls = [f"{base}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{p}.zip"
            for p in pd.period_range(start, _now().to_period("M") - 1, freq="M")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = [f for f in pool.map(_binance_file, urls) if f is not None and not f.empty]
    if not frames:
        raise DataError(f"Binance files: no funding data for {symbol}.")
    data = pd.concat(frames)
    time = next(c for c in data if "time" in c.lower())
    rate = next(c for c in data if "rate" in c.lower())
    hours = data["funding_interval_hours"] if "funding_interval_hours" in data else pd.Series(8, index=data.index)
    return _events(data[time], data[rate], hours)


def _premium_minutes(symbol: str, day: pd.Timestamp) -> pd.Series | None:
    """Binance premium index, 1-minute klines for one UTC day: close of each minute, indexed by minute start."""
    url = (f"https://data.binance.vision/data/futures/um/daily/premiumIndexKlines/{symbol}/1m/"
           f"{symbol}-1m-{day:%Y-%m-%d}.zip")
    try:
        response = requests.get(url, headers=HEADERS, timeout=(10, 30))
    except requests.RequestException as exc:
        raise DataError(f"data.binance.vision: {exc}") from exc
    if response.status_code == 404:
        return None
    try:
        response.raise_for_status()
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        frame = pd.read_csv(archive.open(archive.namelist()[0]), header=None)
    except (requests.RequestException, zipfile.BadZipFile, ValueError) as exc:
        raise DataError(f"data.binance.vision: {exc}") from exc
    frame = frame.loc[pd.to_numeric(frame[0], errors="coerce").notna()]  # drop a header row if present
    times = pd.to_numeric(frame[0]).astype("int64")
    unit = "us" if times.iloc[0] > 1e14 else "ms"
    return pd.Series(pd.to_numeric(frame[4]).to_numpy(),
                     index=pd.DatetimeIndex(pd.to_datetime(times, unit=unit), name="time")).sort_index()


def binance_estimated_funding(symbol: str, times: pd.DatetimeIndex, hours: float = 8,
                              interest: float = 0.0001, clamp: float = 0.0005) -> pd.Series:
    """Funding rate per interval rebuilt with Binance's formula from its published premium index.

    F = [P + clamp(I - P, -0.05%, +0.05%)] / (8 / N), P = time-weighted average premium index over the interval
    (weights 1, 2, ..., n). Binance samples the premium index every 5 seconds; the public files only have one
    value per minute (its close), so this is an estimate. Caps are not applied (they bind only in extremes).
    """
    if len(times) == 0:
        return pd.Series(dtype=float)
    span = pd.Timedelta(hours=hours)
    days = pd.date_range((times.min() - span).normalize(), times.max().normalize())
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = [p for p in pool.map(lambda d: _premium_minutes(symbol, d), days) if p is not None]
    if not parts:
        raise DataError(f"Binance premium index files: none for {symbol}.")
    minutes = pd.concat(parts)
    minutes = minutes.loc[~minutes.index.duplicated()].sort_index()
    expected = int(span / pd.Timedelta(minutes=1))
    rates = {}
    for time in times:
        window = minutes.loc[(minutes.index >= time - span) & (minutes.index < time)]
        if len(window) < 0.99 * expected:  # incomplete day file: no estimate rather than a partial one
            continue
        weights = pd.Series(range(1, len(window) + 1), index=window.index, dtype=float)
        premium = float((window * weights).sum() / weights.sum())
        rates[time] = (premium + min(max(interest - premium, -clamp), clamp)) / (8 / hours)
    return pd.Series(rates, dtype=float)


def okx_funding(inst: str, since: pd.Timestamp | None, first: pd.Timestamp | None) -> pd.DataFrame:
    """OKX keeps about three months; pages go backwards in time."""
    url = "https://www.okx.com/api/v5/public/funding-rate-history"
    rows, after = [], None
    for _ in range(10):
        params = {"instId": inst, "limit": 100} | ({"after": after} if after else {})
        page = get_json(url, params).get("data", [])
        if not page:
            break
        rows += page
        after = page[-1]["fundingTime"]
        if since is not None and int(after) <= _ms(since):
            break
    if not rows:
        raise DataError(f"OKX: no funding data for {inst}.")
    times = sorted(int(r["fundingTime"]) for r in rows)
    step = pd.Series(times).diff().median() / 3.6e6 if len(times) > 1 else 8
    return _events([int(r["fundingTime"]) for r in rows], [r.get("realizedRate") or r["fundingRate"] for r in rows],
                   [step] * len(rows))


def hyperliquid_funding(coin: str, since: pd.Timestamp | None, first: pd.Timestamp) -> pd.DataFrame:
    """Hourly funding, at most 500 rates per answer: windows of 480 hours fetched in parallel.

    A window that comes back full (possible if Hyperliquid ever pays more often) is completed page by page.
    """
    url = "https://api.hyperliquid.xyz/info"
    start, end = (first if since is None else since), _now()
    windows = []
    while start < end:
        stop = min(end, start + pd.Timedelta(hours=480))
        windows.append((start, stop))
        start = stop

    def window(bounds):
        a, b = _ms(bounds[0]), _ms(bounds[1])
        rows = []
        while a < b:
            page = get_json(url, payload={"type": "fundingHistory", "coin": coin, "startTime": a, "endTime": b})
            if not page:
                break
            rows += page
            if len(page) < 500:
                break
            a = max(int(r["time"]) for r in page) + 1
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for result in pool.map(window, windows) for row in result]
    if not rows:
        raise DataError(f"Hyperliquid: no funding data for {coin}.")
    return _events([r["time"] for r in rows], [r["fundingRate"] for r in rows], [1] * len(rows))


FETCHERS = {"Binance": binance_funding, "OKX": okx_funding, "Hyperliquid": hyperliquid_funding,
            "Bybit": bybit_funding}


def fetch_funding(venue: str, coin: str, since: pd.Timestamp | None) -> pd.DataFrame:
    symbols, first = VENUES[venue]
    return FETCHERS[venue](symbols[coin], since, first)


def roll_consistency(basis: pd.DataFrame) -> pd.DataFrame:
    """Premium on the last trading day before each expiry.

    Near expiry the front month converges to spot, so this should be close to 0. A premium similar to the
    next contract's instead would mean the continuous series had already moved to the next month.
    """
    if basis.empty:
        return pd.DataFrame()
    rows = []
    for expiry, group in basis.dropna(subset=["Premium (%)"]).groupby("Expiry"):
        last = group.loc[group.index < expiry]
        if last.empty:
            continue
        day = last.index[-1]
        rows.append({"Expiry": expiry, "Last day before expiry": day,
                     "Days to expiry": last["Days to expiry"].iloc[-1], "Premium (%)": last["Premium (%)"].iloc[-1]})
    return pd.DataFrame(rows)


def estimated_days(events: pd.DataFrame) -> pd.DatetimeIndex:
    """UTC days containing at least one estimated rate."""
    if events.empty or "estimated" not in events:
        return pd.DatetimeIndex([])
    flags = events["estimated"].astype(bool)
    return pd.DatetimeIndex(flags.loc[flags].index.normalize().unique())


def daily_funding(events: pd.DataFrame) -> pd.Series:
    """Annualised funding (%) per UTC day: mean hourly rate x 24 x 365."""
    if events.empty:
        return pd.Series(dtype=float)
    return 100 * 24 * 365 * events["hourly"].resample("D").mean().dropna()


