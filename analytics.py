import pandas as pd

from market_data import OI
from theme import AMBER, BLUE, ROSE, TEAL, VIOLET

OTHER = ("Other reportables", AMBER, "other_rept_positions_long", "other_rept_positions_short", "other_rept_positions_spread")
NON = ("Non-reportables", VIOLET, "nonrept_positions_long_all", "nonrept_positions_short_all", "")
ACTORS = {
    "TFF": (
        ("Asset managers", BLUE, "asset_mgr_positions_long", "asset_mgr_positions_short", "asset_mgr_positions_spread"),
        ("Leveraged funds", ROSE, "lev_money_positions_long", "lev_money_positions_short", "lev_money_positions_spread"),
        ("Dealers", TEAL, "dealer_positions_long_all", "dealer_positions_short_all", "dealer_positions_spread_all"),
        OTHER, NON,
    ),
    "Disaggregated": (
        ("Managed money", ROSE, "m_money_positions_long_all", "m_money_positions_short_all", "m_money_positions_spread"),
        ("Producers / merchants", BLUE, "prod_merc_positions_long", "prod_merc_positions_short", ""),
        ("Swap dealers", TEAL, "swap_positions_long_all", "swap__positions_short_all", "swap__positions_spread_all"),
        OTHER, NON,
    ),
}

PERIODS = {
    "1W": pd.DateOffset(weeks=1),
    "1M": pd.DateOffset(months=1),
    "6M": pd.DateOffset(months=6),
    "1Y": pd.DateOffset(years=1),
}
OI_ROW = "Open interest (%)"
PRICE_ROW = "Price (%)"


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(float("nan"), index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").astype(float)


def positions(raw: pd.DataFrame, family: str) -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    oi = numeric(raw, OI)
    result = {}
    for label, _, long_col, short_col, spread_col in ACTORS[family]:
        long, short = numeric(raw, long_col), numeric(raw, short_col)
        net = long - short
        data = {"Long": long, "Short": short, "Net": net, "Net / OI": 100 * net / oi.where(oi > 0)}
        if spread_col and spread_col in raw:
            data["Spreading"] = numeric(raw, spread_col)
        result[label] = pd.DataFrame(data)
    return oi, result


def comparison(combined: pd.Series, futures: pd.Series) -> pd.DataFrame:
    frame = pd.concat([combined.rename("Combined"), futures.rename("Futures only")], axis=1, join="inner")
    frame["Options"] = frame["Combined"] - frame["Futures only"]
    frame["Options share (%)"] = 100 * frame["Options"] / frame["Combined"].where(frame["Combined"] > 0)
    return frame


def reference_date(index: pd.DatetimeIndex, target: pd.Timestamp) -> pd.Timestamp | None:
    available = index[index <= target]
    if not len(available) or target - available[-1] > pd.Timedelta(days=8):
        return None
    return available[-1]


def changes(nets: pd.DataFrame, oi: pd.Series, price: pd.Series) -> tuple[pd.DataFrame, dict]:
    latest = nets.index[-1]
    values = {}
    dates = {}
    for label, offset in PERIODS.items():
        base = reference_date(nets.index, latest - offset)
        dates[label] = base
        if base is None:
            values[label] = {**{name: float("nan") for name in nets}, OI_ROW: float("nan"), PRICE_ROW: float("nan")}
            continue
        delta = (nets.loc[latest] - nets.loc[base]).to_dict()
        for name, series in [(OI_ROW, oi), (PRICE_ROW, price)]:
            before, after = series.get(base), series.get(latest)
            delta[name] = 100 * (after / before - 1) if pd.notna(before) and pd.notna(after) and before > 0 else float("nan")
        values[label] = delta
    return pd.DataFrame(values), dates


def cot_index(series: pd.Series) -> pd.Series:
    values = []
    for end, current in series.items():
        start = end - pd.DateOffset(years=3)
        window = series.loc[start:end].dropna()
        low, high = window.min(), window.max()
        enough_history = series.index[0] <= start and len(window) >= 130
        values.append(100 * (current - low) / (high - low) if enough_history and high > low else float("nan"))
    return pd.Series(values, index=series.index, dtype=float, name="COT index")


def holders(groups: dict[str, pd.DataFrame], oi: pd.Series, side: str) -> pd.DataFrame:
    """Share of open interest held by each actor on one side; long (or short) + spreading sums to 100%."""
    shares = {}
    for name, data in groups.items():
        held = data[side] + data["Spreading"].fillna(0) if "Spreading" in data else data[side]
        shares[name] = 100 * held / oi.where(oi > 0)
    return pd.DataFrame(shares)


def trader_counts(raw: pd.DataFrame, family: str, actor: str) -> pd.DataFrame:
    """Number of traders for an actor, found by the CFTC naming rule traders_<actor prefix>_<side>."""
    long_col = next(a[2] for a in ACTORS[family] if a[0] == actor)
    prefix = long_col.split("_positions")[0].rstrip("_")
    result = {}
    for side in ("long", "short", "spread"):
        cols = [c for c in raw if c.startswith(f"traders_{prefix}_") and f"_{side}" in c]
        if cols:
            result[side.capitalize() if side != "spread" else "Spreading"] = numeric(raw, cols[0])
    return pd.DataFrame(result, index=raw.index).dropna(axis=1, how="all")


LOW_LOOKBACK = pd.Timedelta(days=730)
MIN_LEAD = pd.Timedelta(days=60)


def cycle_windows(btc: pd.Series, halvings: tuple[pd.Timestamp, ...]) -> list[dict]:
    """Bitcoin cycles found by rule.

    Cycle low: lowest daily close in the two years before a halving.
    A cycle runs from its low to the next cycle low (or the last price for the current cycle).
    A low is kept only if price history starts well before it, so a truncated window cannot fake a low.
    """
    btc = btc.dropna().sort_index()
    if btc.empty:
        return []
    lows = []
    for number, halving in enumerate(halvings, start=1):
        window = btc.loc[halving - LOW_LOOKBACK:halving]
        if window.empty:
            continue
        low = window.idxmin()
        if low - btc.index[0] >= MIN_LEAD:
            lows.append((low, halving, number))
    windows = []
    for i, (low, halving, number) in enumerate(lows):
        end = lows[i + 1][0] if i + 1 < len(lows) else btc.index[-1]
        windows.append({"low": low, "end": end, "halving": halving, "number": number,
                        "current": i + 1 == len(lows),
                        "label": f"{low.year}–{'today' if i + 1 == len(lows) else end.year}"})
    return windows


def cycle_paths(price: pd.Series, windows: list[dict], base: pd.Series | None = None) -> pd.DataFrame:
    """Price (or price/base) from each cycle low, indexed by days since the low."""
    price = price.dropna().sort_index()
    paths = {}
    for w in windows:
        series = price.loc[w["low"]:w["end"]]
        if series.empty or series.index[0] > w["low"] + pd.Timedelta(days=3):
            continue
        if base is None:
            series = series / series.iloc[0]
        else:
            series = (series / base.reindex(series.index)).dropna()
        series.index = (series.index - w["low"]).days
        paths[w["label"]] = series
    return pd.DataFrame(paths)


def cycle_table(price: pd.Series, windows: list[dict], reward: bool) -> pd.DataFrame:
    price = price.dropna().sort_index()
    columns = {}
    for w in windows:
        series = price.loc[w["low"]:w["end"]]
        if series.empty or series.index[0] > w["low"] + pd.Timedelta(days=3):
            continue
        low_price = series.iloc[0]
        top = series.idxmax()
        after_top = series.loc[top:]
        halving_price = price.asof(w["halving"]) if w["halving"] >= price.index[0] else float("nan")
        col = {
            "Cycle low": series.index[0], "Halving": w["halving"], "Cycle top": top,
            "Low → top (months)": (top - series.index[0]).days / 30.44,
            "Cycle length (months)": (series.index[-1] - series.index[0]).days / 30.44,
            "Price at cycle low ($)": low_price, "Price at halving ($)": halving_price,
            "Price at top ($)": series.max(), "Max multiple": series.max() / low_price,
            "Worst drawdown after cycle top (%)": 100 * (after_top.min() / series.max() - 1),
        }
        if reward:
            col["Block reward after halving (BTC)"] = 50 / 2 ** w["number"]
        columns[w["label"]] = col
    table = pd.DataFrame(columns)
    done = [w["label"] for w in windows if not w["current"] and w["label"] in table]
    current = next((w["label"] for w in windows if w["current"] and w["label"] in table), None)
    if current and done:
        comparison_rows = {}
        for row in ("Low → top (months)", "Cycle length (months)", "Max multiple"):
            average = table.loc[row, done].astype(float).mean()
            if pd.notna(average) and average != 0:
                comparison_rows[row] = table.loc[row, current] / average
        drawdown = "Worst drawdown after cycle top (%)"
        comparison_rows[drawdown] = table.loc[drawdown, current] - table.loc[drawdown, done].astype(float).mean()
        table["Current vs. average"] = pd.Series(comparison_rows)
    return table


# --- Spot ETF flows -----------------------------------------------------------------------------------

ETF_HORIZONS = {"1D": None, "1W": pd.DateOffset(weeks=1), "2W": pd.DateOffset(weeks=2),
                "3W": pd.DateOffset(weeks=3), "1M": pd.DateOffset(months=1), "2M": pd.DateOffset(months=2)}


def etf_changes(flows: pd.DataFrame, price: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Net flow (US$m) per column over each horizon, plus the price change (%) over the same dates.

    Each horizon runs from the last flow date on or before (latest - horizon), exclusive, to the latest date.
    """
    latest = flows.index[-1]
    cumulative = flows.fillna(0).cumsum()
    price = price.dropna().sort_index()
    values, refs = {}, {}
    for label, offset in ETF_HORIZONS.items():
        base = (flows.index[-2] if len(flows) > 1 else None) if offset is None \
            else reference_date(flows.index, latest - offset)
        refs[label] = base
        if base is None:
            values[label] = {**{name: float("nan") for name in flows}, PRICE_ROW: float("nan")}
            continue
        delta = (cumulative.loc[latest] - cumulative.loc[base]).to_dict()
        before = price.asof(base) if not price.empty and base >= price.index[0] else float("nan")
        after = price.asof(latest) if not price.empty and latest >= price.index[0] else float("nan")
        delta[PRICE_ROW] = 100 * (after / before - 1) if pd.notna(before) and pd.notna(after) and before > 0 \
            else float("nan")
        values[label] = delta
    return pd.DataFrame(values), refs


def etf_summary(flows: pd.DataFrame, window: slice) -> pd.DataFrame:
    """Per fund: cumulative since launch, then total / average / max / min daily flow within the window.

    Averages, like Excel's AVERAGE on Farside's '-' cells, skip days without a published value.
    """
    period = flows.loc[window]
    return pd.DataFrame({
        "Cumulative since launch": flows.sum(min_count=1),
        "Period total": period.sum(min_count=1),
        "Average day": period.mean(),
        "Best day": period.max(),
        "Worst day": period.min(),
        "Last day": flows.iloc[-1],
    })


def at_report_dates(daily: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Last daily value on or before each report date; NaN before the series starts."""
    daily = daily.dropna().sort_index()
    if daily.empty:
        return pd.Series(float("nan"), index=dates)
    values = daily.reindex(daily.index.union(dates)).ffill().reindex(dates)
    return values.where(dates >= daily.index[0])


def weekly_correlation(a: pd.Series, b: pd.Series, minimum: int = 8) -> float:
    pair = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(pair) < minimum or pair.std().eq(0).any():
        return float("nan")
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
