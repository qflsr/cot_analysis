import logging
from functools import partial
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analytics import (ACTORS, OI_ROW, PRICE_ROW, changes, comparison, cot_index, cycle_paths, cycle_table,
                       cycle_windows, holders, numeric, positions, trader_counts)
import theme
from market_data import (CRYPTO, FEATURED, HALVINGS, REPORTS, DataError, History, Market, catalog, contract_size,
                         fetch_cot, fetch_crypto_history, fetch_price)

st.set_page_config(page_title="COT positioning", page_icon="📊", layout="wide")

LOGGER = logging.getLogger(__name__)
VIEWS = ["Overview", "Actor detail", "Options impact", "All report fields"]
PRESETS = {"6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1), "3Y": pd.DateOffset(years=3),
           "5Y": pd.DateOffset(years=5), "Max": None}
CHART_CONFIG = {"displayModeBar": False}
CSS = f"""
<style>
.block-container {{padding-top: 2.5rem; max-width: 1500px;}}
h1 {{font-weight: 700; letter-spacing: -0.02em; color: {theme.INK};}}
h3, h5 {{color: {theme.INK};}}
.cards {{display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr)); gap: 1rem; margin: 0.5rem 0 1.75rem;}}
.card {{background: {theme.SURFACE}; border: 1px solid {theme.BORDER}; border-radius: 16px; padding: 1.1rem 1.4rem; display: grid; grid-row: span 3; grid-template-rows: subgrid; row-gap: 0.3rem; align-items: start;}}
.card .label {{font-size: 1rem; color: {theme.MUTED};}}
.card .value {{font-size: 2rem; font-weight: 650; color: {theme.INK}; line-height: 1.2; font-variant-numeric: tabular-nums;}}
.card .delta {{font-size: 1rem; font-weight: 550; color: {theme.MUTED}; font-variant-numeric: tabular-nums;}}
.card .up {{color: {theme.UP};}} .card .down {{color: {theme.DOWN};}}
</style>
"""


@st.cache_resource(max_entries=128)
def report_cache(family: str, code: str, combined: bool) -> History:
    return History()


@st.cache_resource(max_entries=24)
def price_cache(ticker: str) -> History:
    return History(overlap_days=3)


@st.cache_data(ttl=86400)
def cached_catalog(family: str) -> list[Market]:
    return catalog(family)


def fmt(value: float, digits: int = 0) -> str:
    return "—" if pd.isna(value) else f"{value:,.{digits}f}"


def price_digits(value: float) -> int:
    return 4 if pd.notna(value) and abs(value) < 10 else 2


def cards(items: list[tuple[str, str, float, str]]) -> None:
    """Each item: label, formatted value, signed change (for colour), formatted change."""
    blocks = []
    for label, value, change, change_text in items:
        tone = "up" if pd.notna(change) and change > 0 else "down" if pd.notna(change) and change < 0 else ""
        arrow = "▲ " if tone == "up" else "▼ " if tone == "down" else ""
        delta = f'<div class="delta {tone}">{arrow}{escape(change_text)}</div>'
        blocks.append(f'<div class="card"><div class="label">{escape(label)}</div>'
                      f'<div class="value">{escape(value)}</div>{delta}</div>')
    st.markdown(f'<div class="cards">{"".join(blocks)}</div>', unsafe_allow_html=True)


def week_change(series: pd.Series, digits: int = 0, relative: bool = False, suffix: str = "") -> tuple[float, str]:
    clean = series.dropna()
    if len(clean) < 2:
        return float("nan"), ""
    before, after = clean.iloc[-2], clean.iloc[-1]
    if relative:
        change = 100 * (after / before - 1) if before else float("nan")
        return change, f"{abs(change):.1f}% this week"
    change = after - before
    if change == 0:
        return change, "Unchanged this week"
    return change, f"{abs(change):,.{digits}f}{suffix} this week"


def figure(height: int = 430, percent: bool = False) -> go.Figure:
    """Positions on the left axis; the price, when added, gets its own right axis."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.update_layout(height=height)
    fig.update_yaxes(ticksuffix="%" if percent else "", nticks=7, secondary_y=False)
    fig.update_yaxes(visible=False, showgrid=False, secondary_y=True)
    return fig


def line(fig: go.Figure, series: pd.Series, name: str, color: str, digits: int = 0,
         dash: str = "solid", width: float = 2.6, suffix: str = "") -> None:
    fig.add_trace(go.Scatter(x=series.index, y=series, name=name, mode="lines",
                             line=dict(color=color, width=width, dash=dash),
                             hovertemplate=f"%{{y:,.{digits}f}}{suffix}<extra></extra>"), secondary_y=False)


def price_line(fig: go.Figure, price: pd.Series, label: str, quote_unit: str) -> None:
    clean = price.dropna()
    if clean.empty:
        return
    digits = price_digits(clean.iloc[-1])
    suffix = f" {quote_unit}" if quote_unit else ""
    fig.add_trace(go.Scatter(x=clean.index, y=clean, name=label, mode="lines",
                             line=dict(color=theme.PRICE, width=1.5),
                             hovertemplate=f"%{{y:,.{digits}f}}{suffix}<extra></extra>"), secondary_y=True)
    fig.update_yaxes(visible=True, side="right", showgrid=False, tickfont_color=theme.PRICE, nticks=6,
                     title_text=quote_unit or None, title_font_color=theme.PRICE, secondary_y=True)


def zero_line(fig: go.Figure) -> None:
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y", y0=0, y1=0,
                  line=dict(color=theme.AXIS, width=1), layer="below")


def band(fig: go.Figure, y0: float, y1: float, color: str) -> None:
    fig.add_shape(type="rect", xref="paper", x0=0, x1=1, yref="y", y0=y0, y1=y1,
                  fillcolor=theme.rgba(color, 0.10), line_width=0, layer="below")


def composition_chart(shares: pd.DataFrame, colors: dict, price: pd.Series, label: str, quote_unit: str) -> go.Figure:
    fig = figure(height=400, percent=True)
    for name in shares:
        fig.add_trace(go.Scatter(x=shares.index, y=shares[name], name=name, mode="lines", stackgroup="one",
                                 line=dict(width=0.8, color="white"), fillcolor=theme.rgba(colors[name], 0.62),
                                 hovertemplate="%{y:.1f}%<extra></extra>"), secondary_y=False)
    price_line(fig, price, label, quote_unit)
    fig.update_traces(line=dict(color=theme.PRICE, width=2), selector=dict(name=label))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(range=[0, 100], showgrid=False, secondary_y=False)
    return fig


def legend(items: dict[str, str], line_item: str | None = None) -> None:
    swatches = "".join(
        f'<span style="margin-right:1.4rem;white-space:nowrap"><span style="display:inline-block;width:12px;'
        f'height:12px;border-radius:3px;background:{theme.rgba(color, 0.62)};margin-right:.45rem;'
        f'vertical-align:-1px"></span>{escape(name)}</span>' for name, color in items.items())
    if line_item:
        swatches += (f'<span style="white-space:nowrap"><span style="display:inline-block;width:18px;height:0;'
                     f'border-top:2px solid {theme.PRICE};margin-right:.45rem;vertical-align:4px"></span>'
                     f'{escape(line_item)}</span>')
    st.markdown(f'<div style="font-size:1rem;color:{theme.TEXT};margin:.2rem 0 .6rem">{swatches}</div>',
                unsafe_allow_html=True)


def cycle_chart(paths: pd.DataFrame, current: str | None, log: bool, digits: int, suffix: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(height=460)
    past = iter(theme.CYCLES)
    for name in paths:
        series = paths[name].dropna()
        is_current = name == current
        color = theme.CURRENT_CYCLE if is_current else next(past)
        fig.add_trace(go.Scatter(x=series.index, y=series, name=name, mode="lines",
                                 line=dict(color=color, width=3.2 if is_current else 1.8),
                                 hovertemplate=f"%{{y:,.{digits}f}}{suffix}<extra></extra>"))
        top = series.idxmax()
        fig.add_trace(go.Scatter(x=[top], y=[series.max()], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(color=color, size=10, line=dict(color="white", width=1.5))))
        if is_current:
            fig.add_trace(go.Scatter(x=[series.index[-1]], y=[series.iloc[-1]], mode="markers", showlegend=False,
                                     hoverinfo="skip", marker=dict(color="white", size=11,
                                                                   line=dict(color=color, width=3))))
    fig.update_xaxes(ticksuffix=" d")
    fig.update_yaxes(type="log" if log else "linear", ticksuffix=suffix)
    if log:
        values = paths.stack()
        low, high = values.min(), values.max()
        ticks = [m * 10 ** e for e in range(-3, 6) for m in (1, 2, 5) if low * 0.8 <= m * 10 ** e <= high * 1.25]
        fig.update_yaxes(tickvals=ticks, ticktext=[f"{t:g}{suffix}" for t in ticks])
    return fig


def show(fig: go.Figure, *, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG, key=key)


def data_warning(message: str, detail: str | DataError) -> None:
    LOGGER.warning("%s %s", message, detail)
    st.warning(message)


def crypto_history(ticker: str, force: bool) -> pd.Series:
    def fetch(since: pd.Timestamp | None) -> pd.DataFrame:
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        return fetch_crypto_history(ticker, since, today - pd.Timedelta(days=1))

    quotes, warning = price_cache(f"history:{ticker}").read(fetch, force=force)
    if warning:
        data_warning(f"{CRYPTO[ticker]} price feed unavailable. Showing cached prices.", warning)
    return quotes["close"]


def keep_selection(key: str, fallback: str) -> None:
    # Segmented controls and single pills can be deselected; restore the previous choice.
    if st.session_state.get(key) is None:
        st.session_state[key] = st.session_state.get(f"_{key}", fallback)
    st.session_state[f"_{key}"] = st.session_state[key]


def apply_preset() -> None:
    first, last = st.session_state["bounds"]
    preset = st.session_state.get("preset")
    if preset:
        offset = PRESETS[preset]
        start = first if offset is None else max(first, (pd.Timestamp(last) - offset).date())
        st.session_state["dates"] = (start, last)
    else:
        dates = st.session_state.get("dates") or (first, last)
        if len(dates) == 2:
            start = min(max(dates[0], first), last)
            st.session_state["dates"] = (start, min(max(dates[1], start), last))


def clear_preset() -> None:
    st.session_state["preset"] = None


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    force = st.session_state.pop("force", False)

    with st.sidebar:
        markets = list(FEATURED)
        if st.toggle("Search full CFTC catalog"):
            for family in REPORTS:
                try:
                    markets.extend(cached_catalog(family))
                except DataError as exc:
                    data_warning(f"{family} catalog unavailable. Featured markets are still selectable.", exc)
        market = st.selectbox("Market", markets, format_func=lambda m: m.label)
        if market is None:
            st.stop()
        combined = st.radio("Report", [True, False],
                            format_func=lambda b: "Futures + options" if b else "Futures only")

    def report(mode: bool) -> pd.DataFrame:
        frame, warning = report_cache(market.family, market.code, mode).read(
            partial(fetch_cot, market, mode), force=force)
        if warning:
            source = "Futures + options" if mode else "Futures only"
            data_warning(f"CFTC refresh failed for {source}. Showing cached positions.", warning)
        return frame

    try:
        with st.spinner("Loading CFTC positions…"):
            raw = report(combined)
    except DataError as exc:
        data_warning("CFTC report unavailable. No cached positions for this selection.", exc)
        st.button("Check for new report", on_click=lambda: st.session_state.update(force=True))
        return
    if raw.empty:
        st.info("No data for this market in the selected report. Try the other report.")
        return

    daily_price = pd.Series(dtype=float)
    if market.price:
        price_start = raw.index[0]

        def prices(since: pd.Timestamp | None) -> pd.DataFrame:
            today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
            return fetch_price(market, price_start if since is None else since, today - pd.Timedelta(days=1))

        try:
            with st.spinner("Loading prices…"):
                if market.price in CRYPTO:
                    daily_price = crypto_history(market.price, force)
                else:
                    quotes, warning = price_cache(f"{market.price}:{price_start:%Y-%m-%d}").read(prices, force=force)
                    if warning:
                        data_warning("Price feed unavailable. Showing cached prices.", warning)
                    daily_price = quotes.get("close", daily_price)
        except DataError as exc:
            data_warning("Price feed unavailable. COT data is still available without prices.", exc)

    first, last = raw.index[0].date(), raw.index[-1].date()
    st.session_state["bounds"] = (first, last)
    market_key = f"{market.family}:{market.code}:{combined}"
    if st.session_state.get("market_key") != market_key:
        st.session_state["market_key"] = market_key
        st.session_state.setdefault("preset", "3Y")
        apply_preset()
    elif st.session_state.get("preset") is None:
        apply_preset()

    size = contract_size(raw)
    coin = CRYPTO.get(market.price) if market.ticker in ("BTC", "ETH") else None
    units = ["% of open interest", "Contracts"] + ([coin] if coin and size else []) \
        + (["USD"] if size and not daily_price.empty else [])

    with st.sidebar:
        st.segmented_control("Period", list(PRESETS), key="preset", on_change=apply_preset)
        dates = st.date_input("From – to", key="dates", min_value=first, max_value=last, on_change=clear_preset)
        unit = st.radio("Net position unit", units,
                        help="Contracts: long minus short. % of open interest: the same net divided by total open "
                             "interest, comparable when the market grows. Underlying and USD: contracts × contract "
                             "size (× price at the report date), in millions for USD.")
        percent = unit == "% of open interest"
        st.button("Check for new report", on_click=lambda: st.session_state.update(force=True),
                  help="Data refreshes automatically at most once an hour. This checks the CFTC and price source "
                       "now, fetching only data after the last loaded report. New reports are published on "
                       "Fridays at 15:30 New York time.")

    start = pd.Timestamp(dates[0]) if dates else raw.index[0]
    end = pd.Timestamp(dates[1]) if len(dates) > 1 else raw.index[-1]
    hist = raw.loc[:end]
    latest = hist.index[-1]
    window = slice(start, latest)
    oi, groups = positions(hist, market.family)
    price_label = f"{market.ticker} price" if market.ticker else "Price"
    weekly_price = daily_price.reindex(hist.index, method="ffill", tolerance=pd.Timedelta(days=4)) \
        if not daily_price.empty else pd.Series(float("nan"), index=hist.index)
    price = daily_price.loc[start:latest] if not daily_price.empty else daily_price
    quote_unit = market.price_unit
    price_comparison = f" vs. {price_label}" if price.notna().any() else ""
    names = [actor[0] for actor in ACTORS[market.family]]
    colors = {actor[0]: actor[1] for actor in ACTORS[market.family]}
    # Amounts for the chosen unit; % of open interest keeps contracts for long/short amounts.
    factor = {"USD": (size or 1) * weekly_price / 1e6, coin: size}.get(unit, 1)
    amount_unit = {"USD": "USD m", coin: coin}.get(unit, "contracts")
    amount_digits = 1 if unit == coin and size and size < 1 else 0

    title = st.empty()
    views = VIEWS + (["Cycles"] if market.ticker in ("BTC", "ETH") else [])
    if st.session_state.get("view") not in views:
        st.session_state["view"] = "Overview"
    view = st.segmented_control("View", views, key="view", label_visibility="collapsed",
                                on_change=keep_selection, args=("view", "Overview")) or "Overview"
    title.title(f"{market.name} · as of {latest:%d %b %Y}")
    st.write("")

    if view == "Overview":
        unit_name = "% of open interest" if percent else amount_unit
        nets = pd.DataFrame({name: group["Net / OI"] if percent else group["Net"] * factor
                             for name, group in groups.items()})
        net_digits = 1 if percent else amount_digits
        p_digits = price_digits(weekly_price.iloc[-1])
        price_change = week_change(weekly_price, relative=True)
        oi_change = week_change(oi, relative=True)
        traders = numeric(hist, "traders_tot_all")
        traders_change = week_change(traders)
        items = [("Open interest", fmt(oi.iloc[-1]), *oi_change),
                 ("Reportable traders", fmt(traders.iloc[-1]), *traders_change)]
        if pd.notna(weekly_price.iloc[-1]):
            items.insert(0, (f"{price_label} on report date ({quote_unit})",
                             fmt(weekly_price.iloc[-1], p_digits), *price_change))
        cards(items)

        st.subheader(f"Net position ({unit_name}){price_comparison}")
        actors = st.pills("Actors", names, selection_mode="multi", default=names[:2],
                          key=f"actors_{market.family}", label_visibility="collapsed")
        fig = figure(percent=percent)
        for actor in actors:
            line(fig, nets[actor].loc[window], actor, colors[actor], net_digits, suffix="%" if percent else "")
        zero_line(fig)
        price_line(fig, price, price_label, quote_unit)
        show(fig)

        st.subheader("Change in net position",
                     help="Change since the report closest to each horizon (date in the column header). "
                          "In % of open interest mode, changes are percentage points. In USD, changes also "
                          "reflect the price move.")
        table, refs = changes(nets, oi, weekly_price)
        if table.loc[PRICE_ROW].isna().all():
            table = table.drop(PRICE_ROW)
        table.columns = [f"{key} · {refs[key]:%d %b %y}" if refs[key] is not None else key
                         for key in table.columns]
        actor_rows = [name for name in names if name in table.index]
        pct_rows = [row for row in (OI_ROW, PRICE_ROW) if row in table.index]
        styled = (table.style
                  .format(f"{{:+,.{net_digits}f}}", subset=pd.IndexSlice[actor_rows, :], na_rep="—")
                  .format("{:+,.1f}%", subset=pd.IndexSlice[pct_rows, :], na_rep="—")
                  .map(lambda v: f"color: {theme.UP}; font-weight: 600" if v > 0
                       else f"color: {theme.DOWN}; font-weight: 600" if v < 0 else ""))
        st.table(styled)

        st.subheader(f"Who holds the longs and the shorts{price_comparison}",
                     help="Share of open interest held by each actor: long (or short) plus spreading positions. "
                          "Each chart sums to 100%.")
        legend(colors, price_label if price_comparison else None)
        for column, side in zip(st.columns(2), ("Long", "Short")):
            with column:
                st.markdown(f"##### {side}s")
                show(composition_chart(holders(groups, oi, side).loc[window], colors, price, price_label, quote_unit),
                     key=f"ownership_{side}")

        st.subheader(f"Open interest (contracts){price_comparison}")
        fig = figure(height=360)
        line(fig, oi.loc[window], "Open interest", theme.OPEN_INTEREST)
        price_line(fig, price, price_label, quote_unit)
        show(fig)

    elif view == "Actor detail":
        st.session_state.setdefault(f"actor_{market.family}", names[0])
        actor = st.pills("Actor", names, selection_mode="single", key=f"actor_{market.family}",
                         label_visibility="collapsed", on_change=keep_selection,
                         args=(f"actor_{market.family}", names[0])) or names[0]
        data = groups[actor]
        index = cot_index(data["Net / OI"])
        scale = 1 if percent else factor
        amounts = data[["Long", "Short", "Net"] + (["Spreading"] if "Spreading" in data else [])].mul(scale, axis=0)
        unit_name, digits = ("contracts", 0) if percent else (amount_unit, amount_digits)
        items = [(f"Net position ({unit_name})", fmt(amounts["Net"].iloc[-1], digits),
                  *week_change(amounts["Net"], digits)),
                 (f"Long ({unit_name})", fmt(amounts["Long"].iloc[-1], digits), *week_change(amounts["Long"], digits)),
                 (f"Short ({unit_name})", fmt(amounts["Short"].iloc[-1], digits),
                  *week_change(amounts["Short"], digits))]
        if pd.notna(index.iloc[-1]):
            items.append(("COT index (3 years)", fmt(index.iloc[-1]), *week_change(index)))
        cards(items)

        basis_note = ("Leveraged funds' shorts can hedge spot or ETF holdings (basis trade); "
                      "the report does not reveal intent.") if actor == "Leveraged funds" else None
        st.subheader(f"Long and short positions ({unit_name}){price_comparison}", help=basis_note)
        fig = figure()
        line(fig, amounts["Long"].loc[window], "Long", theme.LONG, digits)
        line(fig, amounts["Short"].loc[window], "Short", theme.SHORT, digits)
        if "Spreading" in amounts:
            line(fig, amounts["Spreading"].loc[window], "Spreading", theme.SPREAD, digits, dash="dash", width=2)
        price_line(fig, price, price_label, quote_unit)
        show(fig)

        st.subheader(f"Weekly change in positions ({unit_name})")
        fig = figure(height=320)
        for col, color in [("Long", theme.LONG), ("Short", theme.SHORT)]:
            diff = amounts[col].diff().loc[window]
            fig.add_trace(go.Bar(x=diff.index, y=diff, name=col, marker_color=color, opacity=0.85,
                                 hovertemplate=f"%{{y:+,.{digits}f}}<extra></extra>"), secondary_y=False)
        fig.update_layout(barmode="group")
        zero_line(fig)
        show(fig)

        counts = trader_counts(hist, market.family, actor)
        if not counts.empty:
            st.subheader(f"Number of traders{price_comparison}",
                         help="Reportable traders in this category holding long, short or spreading positions. "
                              "Compare with positions to tell broad moves from a few large traders.")
            fig = figure(height=360)
            for col, color in (("Long", theme.LONG), ("Short", theme.SHORT), ("Spreading", theme.SPREAD)):
                if col in counts:
                    line(fig, counts[col].loc[window], col, color,
                         dash="dash" if col == "Spreading" else "solid", width=2 if col == "Spreading" else 2.6)
            price_line(fig, price, price_label, quote_unit)
            show(fig)

        if index.loc[window].notna().any():
            st.subheader(f"COT index{price_comparison}",
                         help="Where the actor's net position (% of open interest) sits within its own range over "
                              "the previous 3 years: 0 = most short/least long of the period, 100 = most long. "
                              "Shaded bands mark the 10% extremes on each side.")
            fig = figure(height=380)
            for y0, y1, color in [(0, 10, theme.SHORT), (90, 100, theme.LONG)]:
                band(fig, y0, y1, color)
            line(fig, index.loc[window], "COT index", colors[actor])
            fig.update_yaxes(range=[-4, 104], tickvals=[0, 10, 50, 90, 100], secondary_y=False)
            price_line(fig, price, price_label, quote_unit)
            show(fig)

    elif view == "Cycles":
        try:
            with st.spinner("Loading price history…"):
                btc = crypto_history("BTC-USD", force)
                asset = btc if market.price == "BTC-USD" else crypto_history("ETH-USD", force)
        except DataError as exc:
            data_warning("Price history unavailable. Cycles require daily prices.", exc)
            return
        coin = CRYPTO[market.price]
        is_btc = coin == "BTC"
        windows = cycle_windows(btc, HALVINGS)
        paths = cycle_paths(asset, windows)
        if paths.empty:
            st.info("Not enough price history to identify cycles.")
            return
        title.title(f"{coin} cycles · as of {asset.index[-1]:%d %b %Y}")
        current = windows[-1]
        now = asset.loc[current["low"]:]
        top = now.idxmax()
        p_digits = price_digits(now.iloc[-1])
        done = [w for w in windows if not w["current"] and w["label"] in paths]
        avg_length = sum((w["end"] - w["low"]).days for w in done) / len(done) if done else float("nan")
        day = (now.index[-1] - current["low"]).days
        cards([
            ("Day of current cycle", f"{day:,}", float("nan"),
             f"{day / avg_length:.0%} of average cycle" if done else ""),
            ("Multiple since cycle low", f"{now.iloc[-1] / now.iloc[0]:.2f}×", float("nan"),
             f"Low {fmt(now.iloc[0], p_digits)} {quote_unit} on {current['low']:%d %b %Y}"),
            ("Drawdown from cycle top", f"{100 * (now.iloc[-1] / now.max() - 1):.0f}%", float("nan"),
             f"Top {fmt(now.max(), p_digits)} {quote_unit} on {top:%d %b %Y}"),
        ])

        rules = ("Cycle low: lowest daily close in the two years before a Bitcoin halving. "
                 "A cycle runs to the next cycle low. Dots mark each cycle top; the ring marks today.")
        anchor = "" if is_btc else " (Bitcoin cycles)"
        st.subheader(f"{coin} price multiple since cycle low{anchor}, by days since the low", help=rules)
        show(cycle_chart(paths, current["label"], log=True, digits=2, suffix="×"))

        if not is_btc:
            ratio = cycle_paths(asset, windows, base=btc)
            st.subheader("ETH/BTC ratio since Bitcoin cycle low",
                         help="ETH price divided by BTC price; rising means ETH outperforms BTC.")
            show(cycle_chart(ratio, current["label"], log=False, digits=4, suffix=""))

        st.subheader("Cycle summary",
                     help="Computed from daily closes. The current cycle shows values so far. "
                          "'Current vs. average' uses completed cycles: ratios for timing and peak multiples, "
                          "percentage-point difference for the worst drawdown after the cycle top.")
        table = cycle_table(asset, windows, reward=is_btc)
        shown = pd.DataFrame(index=table.index, columns=table.columns, dtype=object)
        for row in table.index:
            for col in table.columns:
                value = table.loc[row, col]
                if pd.isna(value):
                    shown.loc[row, col] = ""
                elif col == "Current vs. average":
                    shown.loc[row, col] = f"{value:+.0f} pp" if "(%)" in row else f"{value:.2f}×"
                elif isinstance(value, pd.Timestamp):
                    shown.loc[row, col] = f"{value:%d %b %Y}"
                elif "($)" in row:
                    shown.loc[row, col] = fmt(value, 0 if value >= 100 else 2)
                elif row == "Max multiple":
                    shown.loc[row, col] = f"{value:,.1f}×"
                elif "(%)" in row:
                    shown.loc[row, col] = f"{value:.0f}%"
                elif "reward" in row:
                    shown.loc[row, col] = f"{value:g}"
                else:
                    shown.loc[row, col] = f"{value:.1f}"
        st.table(shown.rename(index=lambda row: row.replace("($)", f"({quote_unit})")), width="content")

    elif view == "Options impact":
        try:
            other = report(not combined).loc[:end]
        except DataError as exc:
            data_warning("Options impact requires both CFTC reports. The other report is unavailable.", exc)
            return
        if other.empty:
            st.info("The other report has no data for this market.")
            return
        other_oi, other_groups = positions(other, market.family)
        comb_groups, fut_groups = (groups, other_groups) if combined else (other_groups, groups)
        frame = comparison(*((oi, other_oi) if combined else (other_oi, oi))).loc[window]
        if frame.empty:
            st.info("The two reports have no common dates in the selected period.")
            return
        common_latest = frame.index[-1]
        title.title(f"{market.name} · as of {common_latest:%d %b %Y}")
        matched_price = price.loc[:common_latest] if not price.empty else price
        matched_comparison = f" vs. {price_label}" if matched_price.notna().any() else ""
        weekly = frame.tail(2)
        if len(weekly) == 2 and weekly.index[-1] - weekly.index[0] != pd.Timedelta(days=7):
            weekly = weekly.tail(1)
        share = frame["Options share (%)"].iloc[-1]
        share_value = f"{share:.2f}%" if pd.notna(share) else "—"
        cards([("Options share of open interest", share_value,
                *week_change(weekly["Options share (%)"], 2, suffix=" pp")),
               ("Options open interest (futures eq.)", fmt(frame["Options"].iloc[-1]),
                *week_change(weekly["Options"])),
               ("Open interest, futures + options", fmt(frame["Combined"].iloc[-1]),
                *week_change(weekly["Combined"], relative=True)),
               ("Open interest, futures only", fmt(frame["Futures only"].iloc[-1]),
                *week_change(weekly["Futures only"], relative=True))])

        st.subheader(f"Options share of open interest (%){matched_comparison}",
                     help="Options open interest divided by combined open interest. "
                          "The share can rise even if options open interest stays flat, when futures open interest falls.")
        fig = figure(height=360, percent=True)
        line(fig, frame["Options share (%)"], "Options share", theme.OPTIONS, 2, suffix="%")
        price_line(fig, matched_price, price_label, quote_unit)
        show(fig)

        st.subheader("Options open interest (futures equivalents)",
                     help="Combined minus futures-only open interest. This exposure is delta-adjusted: "
                          "the number can change without new trades and is not a count of option contracts.")
        fig = figure(height=320)
        line(fig, frame["Options"], "Options open interest", theme.OPTIONS, suffix=" futures eq.")
        show(fig)

        st.subheader("Net position added by options (futures equivalents)",
                     help="Net position in futures + options minus net position in futures only.")
        actors = st.pills("Actors", names, selection_mode="multi", default=names[:2],
                          key=f"option_actors_{market.family}", label_visibility="collapsed")
        fig = figure()
        for actor in actors:
            diff = (comb_groups[actor]["Net"] - fut_groups[actor]["Net"]).reindex(frame.index)
            line(fig, diff, actor, colors[actor])
        zero_line(fig)
        price_line(fig, matched_price, price_label, quote_unit)
        show(fig)

    else:
        groups_of_fields = {
            "Positions and open interest": [c for c in raw if "positions_" in c or c.startswith("open_interest_")],
            "Weekly changes": [c for c in raw if c.startswith("change_in_")],
            "Share of open interest": [c for c in raw if c.startswith("pct_")],
            "Number of traders": [c for c in raw if c.startswith("traders_")],
            "Concentration": [c for c in raw if c.startswith("conc_")],
        }
        left, right = st.columns([1, 2])
        family = left.selectbox("Field group", list(groups_of_fields),
                                help="Concentration is the share of open interest held by the 4 or 8 largest "
                                     "traders in the whole market, not by one actor type.")
        fields = sorted(groups_of_fields[family])
        selected = right.multiselect("Fields", fields, default=fields[:1],
                                     key=f"fields_{market.family}_{combined}_{family}")
        if selected:
            st.subheader(f"Selected fields{price_comparison}")
            fig = figure()
            for i, field in enumerate(selected):
                line(fig, numeric(hist, field).loc[window], field, ([theme.BLUE] + theme.CYCLES)[i % 5], 1)
            price_line(fig, price, price_label, quote_unit)
            show(fig)
        st.subheader("Report rows")
        st.dataframe(hist.loc[window].sort_index(ascending=False), width="stretch")
        st.download_button("Download CSV", hist.to_csv().encode("utf-8-sig"),
                           f"cot-{market.code}-{'combined' if combined else 'futures'}.csv", "text/csv")


if __name__ == "__main__":
    main()
