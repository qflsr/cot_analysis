# COT positioning

Streamlit dashboard for public CFTC Commitments of Traders reports: positioning by trader type, open interest and a reference price. **BTC = CME Bitcoin futures**, not the global spot market. **MBT** (CME Micro Bitcoin) is available under **Search full CFTC catalog** only. Its positions are separate from standard Bitcoin, and it has no Cycles view.

## Run on Windows

From this folder (Python 3.10+):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. No account, token or subscription is needed.

## Views

- **Overview**: price, open interest and reportable traders; net position by actor overlaid on price; changes over 1 week, 1 month, 6 months and 1 year (column headers show the reference report date); who holds the longs and the shorts (each actor's long or short plus spreading as a share of open interest, summing to 100%); open interest vs. price.
- **Actor detail**: long, short and spreading (when published) vs. price, weekly changes, number of traders (long, short, spreading), and the COT index (net position in % of open interest within its rolling 3-year range).
- **Options impact**: compares the two reports on shared dates within the selected period. It shows options open interest in delta-adjusted futures equivalents (`combined − futures only`), its share of combined open interest, and the net position attributed to options for each actor. The share can rise when futures-only open interest falls, even if options open interest is unchanged.
- **All report fields**: any numeric CFTC column vs. price, raw rows and CSV export.
- **ETF flows** (BTC and ETH only): daily net flows of US spot ETFs from [Farside Investors](https://farside.co.uk/btc/) (US$ millions): latest day, cumulative since launch, last 7 days and month; net flows by day, week or month vs. price; cumulative flow by fund; a per-fund table (ticker, fee, cumulative, period total, average, best and worst day); flows over 1D–2M horizons vs. the price change; and ETF flows vs. the CME net position of the actors you pick (levels, or weekly changes with their correlation). New funds listed by Farside appear automatically.
- **Basis & funding** (BTC and ETH only): annualised CME basis (front-month close from Yahoo Finance vs Coinbase spot at the 15:00 Chicago settlement hour, not annualised within 10 days of expiry) vs the US Treasury 4-week bill (coupon equivalent, restated on a 365-day year when the Treasury uses 366); perpetual funding, annualised: Binance as the reference (API, or monthly public files on US servers), with OKX, Hyperliquid and Bybit shown by venue; today's CME curve from the monthly contracts; basis vs CME positioning, optionally with weekly ETF flows. Bybit and Binance's API block US servers such as Streamlit Cloud. A hidden source check is at `?diag=1`.
- **Cycles** (BTC and ETH only): price multiple since each Bitcoin cycle low by days since the low (log scale), ETH/BTC ratio for ETH, and a cycle summary table.

The sidebar sets the market, report (futures + options or futures only), period (presets or a custom from–to range) and net position unit. All figures, including the title date, reflect the last report within the selected range.

Net position units: **contracts** = long − short; **% of open interest** = the same net divided by total open interest, so periods remain comparable when the market grows (changes are percentage points); **BTC / ETH** = contracts × contract size; **USD** = contracts × contract size × price at the report date, in millions. The contract size is the first number of the CFTC `contract_units` text (5 for Bitcoin, 0.1 for Micro Bitcoin, 50 for Ether, 100 oz for gold…).

## Cycle rules

The only fixed inputs are the four Bitcoin halving dates (protocol facts). Everything else is derived from daily closes:

- **Cycle low**: lowest close in the two years before a halving. A low is kept only if price history starts at least 60 days before it.
- **Cycle**: from a cycle low to the next one; the last cycle runs to today.
- **Cycle top**: highest close within the cycle (so far, for the current cycle).
- **Current vs. average**: timing and peak multiple are ratios to the mean of completed cycles. Worst drawdown after the cycle top is compared in percentage points. Nominal prices, dates and protocol rewards are not averaged for this comparison.
- **ETH** is measured on Bitcoin's cycles; ETH/BTC is the ratio of daily closes.
- **Block reward** after the n-th halving: 50 / 2ⁿ BTC.

Price history: Coinbase Exchange (BTC from July 2015, ETH from May 2016), plus a one-off Yahoo Finance request for BTC from September 2014 to July 2015, made only on the first load. The 2011 cycle predates free daily data and is not shown.

Prices: Coinbase Exchange daily close (UTC) for BTC and ETH, extended with Yahoo Finance before July 2015 for BTC; Yahoo Finance for other preset markets (continuous front futures for indices and commodities). Markets from the full CFTC catalog have no price.

## Prices, cache and theme

The report-date price is, for BTC and ETH, the Coinbase price at the 15:00 Chicago CME settlement of the CFTC positions date (usually Tuesday); for other markets, the daily close on or before that date, with a maximum four-day lookback. Charts show daily closes up to the last selected report date. The Cycles view uses the latest available completed daily close.

Price cards and chart axes use the reference series' quote unit, not the futures contract size: USD/BTC, USD/ETH, USD/EUR, index points (E-mini S&P 500), USD/troy oz (gold), USD/barrel (WTI), or USD/MMBtu (natural gas). Price changes are still percentages.

The first visit to a market and report loads its history. Afterwards the in-memory Streamlit cache checks for updates at most once an hour while the app is used, requesting only rows from the last loaded report date onwards; this catches up missed weeks and replaces a revised latest row. **Check for new report** forces that check immediately. There is no Parquet file or scheduled refresh; a restart or cache eviction triggers a new initial load.

If a price feed is unavailable, COT views remain usable with cached prices or without price overlays on a cold load. A failed CFTC refresh keeps cached positions if available; without a cached report, the app shows a retry button.

## Hosting

Use a dedicated repository with only the app files (no virtual environment, workbooks or passwords). Connect it to [Streamlit Community Cloud](https://share.streamlit.io/) with `app.py` as entry point, or use a [Render Web Service](https://render.com/docs/web-services) with the Python runtime:

- Build command: `pip install -r requirements.txt`
- Start command: `python -m streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`

[Render Free](https://render.com/docs/free) stops the service after 15 minutes without traffic. The next visitor wakes it, and the app reloads its data because the cache is in memory. Streamlit Community Cloud also hibernates inactive apps. Test price-feed access from the deployed environment before sharing the URL.

ETF flows are read from Farside's "all data" pages, which have no API: the app downloads the page at most once an hour when the ETF flows view is opened, and keeps the last good copy if a refresh fails. If Farside blocks the server (it uses bot protection), only that view is affected. Farside's data is "All rights reserved": the view credits the source; consider keeping a public deployment private.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

All chart colours come from `theme.py` (one Plotly template and palette for every view).
