import json
import unittest
from unittest.mock import patch

import pandas as pd
from curl_cffi.requests.exceptions import DNSError
from streamlit.testing.v1 import AppTest

from analytics import (OI_ROW, PRICE_ROW, at_report_dates, changes, comparison, cot_index, cycle_paths, cycle_table,
                       cycle_windows, etf_changes, etf_summary, holders, positions, trader_counts, weekly_correlation)
from market_data import (CODE, DATE, FEATURED, NAME, OI, DataError, History, Snapshot, catalog, contract_size,
                         fetch_cot, flow_value, parse_farside, yahoo_daily)


BTC_PAGE = """<html><body><table class="etf">
<thead>
<tr><th></th><th><img src="ishares.png"></th><th><img src="f.png"></th><th><img src="g.png"></th><th></th></tr>
<tr><th></th><th>Blackrock</th><th>&nbsp;&nbsp;Fidelity</th><th>&nbsp;&nbsp;&nbsp;&nbsp;Grayscale</th><th></th></tr>
<tr><th></th><th>IBIT</th><th>FBTC</th><th>GBTC</th><th>Total</th></tr>
<tr><td><span>Fee</span></td><td>0.25%</td><td>0.25%</td><td>1.50%</td><td></td></tr>
</thead>
<tbody>
<tr><td>11 Jan 2024</td><td>111.7</td><td>227.0</td><td>(95.1)</td><td>243.6</td></tr>
<tr><td>12 Jan 2024</td><td>386.0</td><td>-</td><td>(484.1)</td><td>(98.1)</td></tr>
<tr><td>15 Jan 2024</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
<tr><td>16 Jan 2024</td><td>1,119.9</td><td>0.0</td><td>(594.4)</td><td>525.5</td></tr>
<tr><td>Total</td><td>1,617.6</td><td>227.0</td><td>(1,173.6)</td><td>671.0</td></tr>
<tr><td>Average</td><td>539.2</td><td>113.5</td><td>(391.2)</td><td>223.7</td></tr>
</tbody></table></body></html>"""

ETH_PAGE = """<table><tr><td></td><td>ETHA</td><td>ETHB</td><td>ETHE</td><td>Total</td></tr>
<tr><td>Fee</td><td>0.25%</td><td>0.25%</td><td>2.50%</td><td></td></tr>
<tr><td>Seed</td><td>10.0</td><td>-</td><td>*</td><td></td></tr>
<tr><td>23 Jul 2024</td><td>266.5</td><td>-</td><td>(484.1)</td><td>(217.6)</td></tr>
<tr><td>24 Jul 2024</td><td>17.4</td><td>-</td><td>(326.9)</td><td>(309.5)</td></tr>
<tr><td>Maximum</td><td>266.5</td><td>-</td><td>(326.9)</td><td></td></tr></table>"""


def frame(rows):
    return pd.DataFrame.from_dict(rows, orient="index").set_axis(pd.DatetimeIndex(rows, name="date"))


class COTTests(unittest.TestCase):
    def test_yahoo_dns_failure_reuses_cached_prices(self):
        start, end = pd.Timestamp("2026-11-03"), pd.Timestamp("2026-11-10")
        prices = frame({"2026-11-03": {"Close": 3.1}, "2026-11-10": {"Close": 3.2}})
        history = History()

        def fetch(since):
            return yahoo_daily("NG=F", start if since is None else since, end)

        with patch("yfinance.Ticker") as ticker:
            ticker.return_value.history.side_effect = DNSError("DNS unavailable")
            with self.assertRaises(DataError):
                fetch(None)
            ticker.return_value.history.side_effect = [prices, DNSError("DNS unavailable")]
            initial, _ = history.read(fetch)
            cached, warning = history.read(fetch, force=True)
        self.assertIn("DNS unavailable", warning)
        pd.testing.assert_frame_equal(cached, initial)

    def test_cot_and_matched_options_still_render_without_prices(self):
        gas = next(m for m in FEATURED if m.ticker == "NG")
        combined = frame({"2026-11-03": {OI: 100}, "2026-11-10": {OI: 80}, "2026-11-17": {OI: 90}})
        futures = frame({"2026-11-03": {OI: 80}, "2026-11-10": {OI: 60}})
        with (patch("market_data.FEATURED", (gas,)),
              patch("market_data.fetch_cot", side_effect=lambda m, mode, since: combined if mode else futures),
              patch("yfinance.Ticker") as ticker):
            ticker.return_value.history.side_effect = DNSError("private diagnostic")
            app = AppTest.from_file("app.py").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("without prices" in warning.value for warning in app.warning))
            self.assertFalse(any("private diagnostic" in warning.value for warning in app.warning))
            self.assertTrue(any("Open interest" in md.value for md in app.markdown))
            app.segmented_control(key="view").set_value("Options impact").run()
        self.assertFalse(app.exception)
        self.assertIn("10 Nov 2026", app.title[0].value)
        share, equivalent, _ = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
        self.assertEqual(len(share["data"]), 1)
        self.assertEqual(share["data"][0]["name"], "Options share")
        self.assertEqual(equivalent["data"][0]["name"], "Options open interest")
        self.assertTrue(any("25.00%" in md.value for md in app.markdown))

    def test_reference_price_units_follow_the_feed(self):
        self.assertEqual({market.price: market.price_unit for market in FEATURED}, {
            "BTC-USD": "USD/BTC", "ETH-USD": "USD/ETH", "EURUSD=X": "USD/EUR",
            "ES=F": "index points", "GC=F": "USD/troy oz", "CL=F": "USD/barrel",
            "NG=F": "USD/MMBtu",
        })

    def test_micro_bitcoin_is_searchable_only_in_full_catalog(self):
        rows = [{CODE: "133741", NAME: "BITCOIN"}, {CODE: "133742", NAME: "MICRO BITCOIN"},
                {CODE: "133742", NAME: "OLDER MICRO BITCOIN NAME"}]
        with patch("market_data.json_rows", return_value=rows):
            micro, = catalog("TFF")
        self.assertNotIn(micro.code, {market.code for market in FEATURED})
        self.assertEqual((micro.code, micro.label), ("133742", "MBT · MICRO BITCOIN"))
        self.assertFalse(micro.price)
        self.assertFalse(micro.price_unit)

    def test_api_query_is_incremental_and_preserves_contract_code(self):
        source = [{DATE: "2026-11-10T00:00:00.000", OI: "19484"}]
        with patch("market_data.json_rows", return_value=source) as get:
            result = fetch_cot(FEATURED[0], True, pd.Timestamp("2026-11-03"))
        url, params = get.call_args.args
        self.assertIn("yw9f-hn96", url)
        self.assertEqual(params["cftc_contract_market_code"], "133741")
        self.assertEqual(params["$where"], f"{DATE} >= '2026-11-03T00:00:00.000'")
        self.assertEqual(result.loc["2026-11-10", OI], "19484")

    def test_cache_keeps_history_upserts_and_survives_failed_refresh(self):
        initial = frame({"2026-10-27": {OI: 21064}, "2026-11-03": {OI: 17700, "traders": "5"}})
        update = frame({"2026-11-03": {OI: 17703}, "2026-11-10": {OI: 19484}})
        calls = []

        def fetch(since):
            calls.append(since)
            return initial if since is None else update

        history = History()
        history.read(fetch)
        history.read(fetch)
        result, warning = history.read(fetch, force=True)
        self.assertEqual(calls, [None, pd.Timestamp("2026-11-03")])
        self.assertIsNone(warning)
        self.assertEqual(list(result[OI]), [21064, 17703, 19484])
        self.assertTrue(pd.isna(result.loc["2026-11-03", "traders"]))

        def fail(since):
            raise DataError("API indisponible")

        stale, warning = history.read(fail, force=True)
        self.assertEqual(warning, "API indisponible")
        pd.testing.assert_frame_equal(stale, result)

    def test_actor_classification_and_optional_fields(self):
        sample = frame({"2026-11-10": {
            OI: "19484", "lev_money_positions_long": "6291", "lev_money_positions_short": "7590",
            "lev_money_positions_spread": "1423", "nonrept_positions_long_all": "905",
            "nonrept_positions_short_all": "1105",
        }})
        _, actors = positions(sample, "TFF")
        self.assertEqual(len(actors), 5)
        self.assertEqual(actors["Leveraged funds"]["Net"].iloc[0], -1299)
        self.assertAlmostEqual(actors["Leveraged funds"]["Net / OI"].iloc[0], -129900 / 19484)
        self.assertNotIn("Spreading", actors["Non-reportables"])
        self.assertTrue(actors["Asset managers"]["Net"].isna().all())

    def test_options_weight_uses_common_date_and_combined_denominator(self):
        combined = frame({"2026-11-10": {OI: 19484}, "2026-11-17": {OI: 20000}})[OI]
        futures = frame({"2026-11-10": {OI: 19265}})[OI]
        result = comparison(combined, futures)
        self.assertEqual(len(result), 1)
        self.assertEqual(result["Options"].iloc[0], 219)
        self.assertAlmostEqual(result["Options share (%)"].iloc[0], 21900 / 19484)

    def test_variations_use_reference_dates_and_dont_invent_prices(self):
        data = frame({"2026-10-06": {"a": 2, OI: 100}, "2026-11-03": {"a": 5, OI: 110},
                      "2026-11-10": {"a": 8, OI: 121}})
        result, refs = changes(data[["a"]], data[OI], pd.Series(dtype=float))
        self.assertEqual(refs["1M"], pd.Timestamp("2026-10-06"))
        self.assertEqual(result.loc["a", "1W"], 3)
        self.assertAlmostEqual(result.loc[OI_ROW, "1W"], 10)
        self.assertTrue(pd.isna(result.loc[PRICE_ROW, "1W"]))
        self.assertIsNone(refs["6M"])

    def test_index_needs_three_years_and_nonflat_history(self):
        dates = pd.date_range("2022-01-04", periods=164, freq="7D")
        net = pd.Series(range(len(dates)), index=dates)
        self.assertTrue(cot_index(net.iloc[:100]).isna().all())
        self.assertEqual(cot_index(net).iloc[-1], 100)
        self.assertTrue(cot_index(net * 0).isna().all())

    def test_contract_size_reads_first_number(self):
        for text, size in [("(5 Bitcoins)", 5), ("(Bitcoin X $0.10)", 0.1), ("(CONTRACTS OF EUR 125,000)", 125000),
                           ("($50 X S&P 500 INDEX)", 50), ("no number", None)]:
            self.assertEqual(contract_size(pd.DataFrame({"contract_units": [text]})), size)

    def test_holders_sum_to_100_with_spreading(self):
        sample = frame({"2026-11-10": {
            OI: 100, "dealer_positions_long_all": 30, "dealer_positions_spread_all": 2,
            "asset_mgr_positions_long": 20, "asset_mgr_positions_spread": 3,
            "lev_money_positions_long": 30, "lev_money_positions_spread": 7,
            "other_rept_positions_long": 1, "other_rept_positions_spread": 0,
            "nonrept_positions_long_all": 7,
        }})
        oi, groups = positions(sample, "TFF")
        self.assertAlmostEqual(holders(groups, oi, "Long").sum(axis=1).iloc[0], 100)

    def test_trader_columns_follow_naming_rule(self):
        sample = frame({"2026-11-10": {"traders_lev_money_long_all": 28, "traders_lev_money_short_all": 37,
                                       "traders_lev_money_spread": 15, "traders_other_rept_long_all": 5}})
        self.assertEqual(list(trader_counts(sample, "TFF", "Leveraged funds").iloc[0]), [28, 37, 15])
        self.assertEqual(list(trader_counts(sample, "TFF", "Other reportables")), ["Long"])
        self.assertTrue(trader_counts(sample, "TFF", "Non-reportables").empty)

    def test_cycle_low_is_lowest_close_before_halving_and_needs_history(self):
        dates = pd.date_range("2014-01-01", "2026-01-01", freq="D")
        price = pd.Series(100.0, index=dates)
        for low in ("2015-01-14", "2018-12-15", "2022-11-21"):
            price.loc[low] = 10
        price.loc["2021-11-08"] = 1000
        halvings = (pd.Timestamp("2012-11-28"), pd.Timestamp("2016-07-09"), pd.Timestamp("2020-05-11"),
                    pd.Timestamp("2024-04-20"))
        windows = cycle_windows(price, halvings)
        self.assertEqual([w["low"] for w in windows],
                         [pd.Timestamp("2015-01-14"), pd.Timestamp("2018-12-15"), pd.Timestamp("2022-11-21")])
        self.assertEqual(windows[1]["end"], pd.Timestamp("2022-11-21"))
        self.assertTrue(windows[-1]["current"])
        table = cycle_table(price, windows, reward=True)
        self.assertEqual(table.loc["Cycle top", windows[1]["label"]], pd.Timestamp("2021-11-08"))
        self.assertEqual(table.loc["Max multiple", windows[1]["label"]], 100)
        self.assertEqual(table.loc["Block reward after halving (BTC)", windows[0]["label"]], 12.5)
        self.assertEqual(cycle_paths(price, windows).iloc[0].tolist(), [1.0, 1.0, 1.0])
        # Without history long enough before the first halving window, that cycle is dropped.
        self.assertEqual(len(cycle_windows(price.loc["2015-01-01":], halvings)), 2)

    def test_cycle_comparison_uses_completed_cycles_and_points_for_drawdowns(self):
        prices = pd.Series([10., 40., 20., 20., 60., 48.], index=pd.date_range("2022-01-01", periods=6))
        windows = [
            {"low": prices.index[i], "end": prices.index[i + 2], "halving": prices.index[i + 1],
             "number": j + 1, "current": j == 1, "label": label}
            for j, (i, label) in enumerate(((0, "Past"), (3, "Current")))
        ]
        table = cycle_table(prices, windows, reward=True)
        comparison_col = table["Current vs. average"]
        self.assertAlmostEqual(comparison_col["Max multiple"], 0.75)
        self.assertAlmostEqual(comparison_col["Worst drawdown after cycle top (%)"], 30)
        self.assertTrue(pd.isna(comparison_col["Price at top ($)"]))
        self.assertTrue(pd.isna(comparison_col["Block reward after halving (BTC)"]))


    def test_farside_values_use_parentheses_for_outflows(self):
        self.assertEqual(flow_value("(95.1)"), -95.1)
        self.assertEqual(flow_value("1,119.9"), 1119.9)
        self.assertTrue(pd.isna(flow_value("-")))
        self.assertTrue(pd.isna(flow_value("")))

    def test_farside_table_reads_tickers_fees_and_skips_closed_days(self):
        etf = parse_farside(BTC_PAGE)
        self.assertEqual(list(etf.flows.columns), ["IBIT", "FBTC", "GBTC"])
        self.assertEqual(list(etf.flows.index), [pd.Timestamp(d) for d in ("2024-01-11", "2024-01-12", "2024-01-16")])
        self.assertEqual(etf.flows.loc["2024-01-16", "IBIT"], 1119.9)
        self.assertEqual(etf.flows.loc["2024-01-11", "GBTC"], -95.1)
        self.assertTrue(pd.isna(etf.flows.loc["2024-01-12", "FBTC"]))
        self.assertEqual(etf.total.loc["2024-01-12"], -98.1)
        self.assertAlmostEqual(etf.fees["GBTC"], 0.015)
        self.assertEqual(etf.names["IBIT"], "BlackRock")

    def test_farside_table_without_name_row_and_new_fund(self):
        etf = parse_farside(ETH_PAGE)
        self.assertEqual(list(etf.flows.columns), ["ETHA", "ETHB", "ETHE"])
        self.assertEqual(len(etf.flows), 2)
        self.assertTrue(etf.flows["ETHB"].isna().all())
        self.assertEqual(etf.names["ETHB"], "")
        self.assertEqual(list(etf.total), [-217.6, -309.5])
        with self.assertRaises(DataError):
            parse_farside("<html><p>Just a moment...</p></html>")

    def test_snapshot_keeps_last_download_when_refresh_fails(self):
        snapshot = Snapshot()
        value, warning = snapshot.read(lambda: "first")
        self.assertEqual((value, warning), ("first", None))

        def fail():
            raise DataError("blocked")

        value, warning = snapshot.read(fail, force=True)
        self.assertEqual((value, warning), ("first", "blocked"))
        with self.assertRaises(DataError):
            Snapshot().read(fail)

    def test_etf_changes_sum_flows_since_reference_dates(self):
        dates = pd.bdate_range("2026-10-01", "2026-12-11")
        flows = pd.DataFrame({"IBIT": 10.0, "GBTC": -1.0}, index=dates)
        flows.loc[dates[-3], "IBIT"] = float("nan")
        price = pd.Series(100.0, index=pd.date_range("2026-09-01", "2026-12-11"))
        price.loc["2026-12-11"] = 110.0
        table, refs = etf_changes(flows, price)
        self.assertEqual(refs["1D"], pd.Timestamp("2026-12-10"))
        self.assertEqual(table.loc["IBIT", "1D"], 10)
        self.assertEqual(refs["1W"], pd.Timestamp("2026-12-04"))
        self.assertEqual(table.loc["IBIT", "1W"], 40)
        self.assertEqual(table.loc["GBTC", "1W"], -5)
        self.assertAlmostEqual(table.loc[PRICE_ROW, "1W"], 10)
        summary = etf_summary(flows, slice("2026-12-07", "2026-12-11"))
        self.assertEqual(summary.loc["IBIT", "Period total"], 40)
        self.assertEqual(summary.loc["IBIT", "Average day"], 10)

    def test_etf_flows_align_to_report_dates(self):
        cumulative = pd.Series([1.0, 3.0, 6.0], index=pd.to_datetime(["2024-01-11", "2024-01-12", "2024-01-16"]))
        reports = pd.to_datetime(["2024-01-09", "2024-01-16", "2024-01-23"])
        self.assertEqual(at_report_dates(cumulative, pd.DatetimeIndex(reports)).tolist()[1:], [6.0, 6.0])
        self.assertTrue(pd.isna(at_report_dates(cumulative, pd.DatetimeIndex(reports)).iloc[0]))
        a = pd.Series(range(10), dtype=float)
        self.assertAlmostEqual(weekly_correlation(a, -a), -1)
        self.assertTrue(pd.isna(weekly_correlation(a.iloc[:5], a.iloc[:5])))

    def test_etf_view_renders_flows_and_positions(self):
        btc = next(m for m in FEATURED if m.ticker == "BTC")
        dates = pd.date_range("2024-01-02", "2026-12-08", freq="7D")
        cot = pd.DataFrame({OI: 20000, "lev_money_positions_long": 5000, "lev_money_positions_short": 9000,
                            "asset_mgr_positions_long": 6000, "asset_mgr_positions_short": 1000,
                            "contract_units": "(5 Bitcoins)"}, index=pd.DatetimeIndex(dates, name="date"))
        days = pd.date_range("2014-09-17", "2026-12-12")
        prices = pd.DataFrame({"close": 100.0}, index=pd.DatetimeIndex(days, name="date"))
        etf = parse_farside(BTC_PAGE.replace("16 Jan 2024", "11 Dec 2026"))
        hourly = pd.DataFrame({"open": 100.0}, index=pd.DatetimeIndex(
            pd.date_range("2017-12-18", "2026-12-17", freq="h"), name="time"))
        with (patch("market_data.FEATURED", (btc,)),
              patch("derivatives.fetch_spot_hourly", return_value=hourly),
              patch("market_data.fetch_cot", return_value=cot),
              patch("market_data.fetch_crypto_history", return_value=prices),
              patch("market_data.fetch_etf_flows", return_value=etf)):
            app = AppTest.from_file("app.py", default_timeout=30).run()
            app.segmented_control(key="view").set_value("ETF flows").run()
            self.assertFalse(app.exception)
            self.assertIn("ETF flows · as of 11 Dec 2026", app.title[0].value)
            charts = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
            self.assertEqual(len(charts), 3)
            names = {trace.get("name") for trace in charts[2]["data"]}
            self.assertTrue({"Asset managers", "Leveraged funds", "ETF cumulative flow"} <= names)
            app.segmented_control(key="etf_mode").set_value("Weekly changes").run()
        self.assertFalse(app.exception)
        names = {trace.get("name") for trace in json.loads(app.get("plotly_chart")[2].proto.spec)["data"]}
        self.assertIn("ETF net flow, week", names)

    def test_diagnostic_page_is_reachable_and_expiries_are_last_fridays(self):
        from diagnostic import last_fridays, run_check

        for friday in last_fridays(3):
            self.assertEqual(friday.weekday(), 4)
            self.assertNotEqual((friday + pd.Timedelta(days=7)).month, friday.month)
        failed = run_check(("Test", "broken", lambda: 1 / 0))
        self.assertEqual(failed["Status"], "FAILED")
        app = AppTest.from_file("app.py", default_timeout=30)
        app.query_params["diag"] = "1"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Data source check")

    def test_cme_expiry_is_last_friday_moved_for_christmas_and_good_friday(self):
        from derivatives import cme_expiry, front_contracts

        cases = {(2026, 4): "2026-04-24", (2026, 9): "2026-09-25", (2025, 12): "2025-12-26",
                 (2026, 12): "2026-12-24", (2024, 3): "2024-03-28", (2026, 2): "2026-02-27"}
        for (year, month), expected in cases.items():
            self.assertEqual(cme_expiry(year, month), pd.Timestamp(expected))
        fronts = front_contracts(pd.DatetimeIndex(["2026-12-17", "2026-12-24"]))
        self.assertEqual(list(fronts), [pd.Timestamp("2026-12-24"), pd.Timestamp("2027-01-29")])

    def test_basis_uses_spot_at_settlement_hour_and_skips_last_days(self):
        from derivatives import basis_frame

        futures = pd.Series([101.0, 101.0, 100.2], index=pd.DatetimeIndex(["2026-12-01", "2026-07-01", "2026-12-21"]))
        hours = pd.date_range("2026-06-30", "2026-12-22", freq="h")
        spot = pd.Series(50.0, index=hours)
        spot.loc["2026-12-01 21:00"] = 100.0   # 15:00 Chicago in winter (CST)
        spot.loc["2026-07-01 20:00"] = 100.0   # 15:00 Chicago in summer (CDT)
        spot.loc["2026-12-21 21:00"] = 100.0
        frame = basis_frame(futures, spot)
        self.assertEqual(list(frame["Spot"]), [100.0, 100.0, 100.0])
        winter = frame.loc["2026-12-01"]
        self.assertEqual(winter["Expiry"], pd.Timestamp("2026-12-24"))
        self.assertAlmostEqual(winter["Premium (%)"], 1.0)
        self.assertAlmostEqual(winter["Annualised basis (%)"], 365 / winter["Days to expiry"])
        self.assertTrue(22.7 < winter["Days to expiry"] < 22.9)
        self.assertTrue(pd.isna(frame.loc["2026-12-21", "Annualised basis (%)"]))

    def test_funding_is_annualised_per_day(self):
        from derivatives import _events, daily_funding

        events = _events([0, 8 * 3_600_000, 16 * 3_600_000], ["0.0001", "0.0001", "0.0001"], [8, 8, 8])
        self.assertAlmostEqual(daily_funding(events).iloc[0], 100 * 0.0001 * 3 * 365)

    def test_binance_files_are_read_and_missing_days_skipped(self):
        import io as bytes_io
        import zipfile

        from derivatives import binance_funding

        buffer = bytes_io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("f.csv", "calc_time,funding_interval_hours,last_funding_rate\n"
                                      "1764547200000,8,0.0001\n1764576000000,8,-0.0002\n")
        content = buffer.getvalue()

        class Reply:
            def __init__(self, url):
                self.status_code = 200 if "monthly" in url else 404
                self.content = content

            def raise_for_status(self):
                pass

        with patch("derivatives.requests.get", side_effect=lambda url, **kw: Reply(url)), \
                patch("derivatives.get_json", side_effect=DataError("451")), \
                patch("derivatives._now", return_value=pd.Timestamp("2027-01-05")):
            events = binance_funding("BTCUSDT", pd.Timestamp("2026-12-03"), pd.Timestamp("2019-09-01"))
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(events["hourly"].iloc[1], -0.0002 / 8)

    def test_basis_view_renders_with_available_sources(self):
        btc = next(m for m in FEATURED if m.ticker == "BTC")
        dates = pd.date_range("2024-01-02", "2026-12-15", freq="7D")
        cot = pd.DataFrame({OI: 20000, "lev_money_positions_long": 5000, "lev_money_positions_short": 9000,
                            "asset_mgr_positions_long": 6000, "asset_mgr_positions_short": 1000,
                            "contract_units": "(5 Bitcoins)"}, index=pd.DatetimeIndex(dates, name="date"))
        days = pd.date_range("2017-12-18", "2026-12-16")
        prices = pd.DataFrame({"close": 100.0}, index=pd.DatetimeIndex(days, name="date"))
        futures = pd.DataFrame({"close": 101.0}, index=pd.DatetimeIndex(days, name="date"))
        hours = pd.date_range("2017-12-18", "2026-12-17", freq="h")
        spot = pd.DataFrame({"open": 100.0}, index=pd.DatetimeIndex(hours, name="time"))
        rates = pd.DataFrame({"close": 4.0}, index=pd.DatetimeIndex(days, name="date"))
        funding = pd.DataFrame({"hourly": 0.00001}, index=pd.DatetimeIndex(hours[-2000:], name="time"))

        def fetch_funding(venue, coin, since):
            if venue == "OKX":
                raise DataError("blocked")
            return funding

        curve = pd.DataFrame([{"Contract": "BTCF27", "Expiry": pd.Timestamp("2027-01-29"), "Days": 43.0,
                               "Price": 101.0, "Price date": pd.Timestamp("2026-12-16"), "Spot then": 100.0,
                               "Premium (%)": 1.0, "Annualised basis (%)": 8.5, "Note": ""}])
        with (patch("market_data.FEATURED", (btc,)),
              patch("market_data.fetch_cot", return_value=cot),
              patch("market_data.fetch_crypto_history", return_value=prices),
              patch("derivatives.fetch_futures", return_value=futures),
              patch("derivatives.fetch_spot_hourly", return_value=spot),
              patch("derivatives.fetch_rates", return_value=rates),
              patch("derivatives.fetch_funding", side_effect=fetch_funding),
              patch("derivatives.curve", return_value=curve)):
            app = AppTest.from_file("app.py", default_timeout=60).run()
            app.segmented_control(key="view").set_value("Basis & funding").run()
        self.assertFalse(app.exception)
        self.assertIn("basis & funding", app.title[0].value)
        names = {trace.get("name") for trace in json.loads(app.get("plotly_chart")[0].proto.spec)["data"]}
        self.assertTrue({"CME basis (annualised)", "Funding, Binance", "4-week T-bill"} <= names)
        self.assertFalse(any("all venues" in str(n) for n in names))
        self.assertTrue(any("CME basis, front month" in md.value for md in app.markdown))
        self.assertTrue(any("Funding, Binance (7-day avg" in md.value for md in app.markdown))

    def test_binance_api_and_bybit_pages(self):
        from derivatives import binance_api_funding, bybit_funding

        start = pd.Timestamp("2024-03-01")
        api = [{"fundingTime": _ms, "fundingRate": "0.0005"} for _ms in
               (int(start.timestamp() * 1000) + i * 8 * 3_600_000 for i in range(3))]
        with patch("derivatives.get_json", return_value=api):
            events = binance_api_funding("BTCUSDT", None, start)
        self.assertEqual(len(events), 3)
        self.assertAlmostEqual(events["hourly"].iloc[0] * 24 * 365 * 100, 54.75)
        page = {"result": {"list": [{"fundingRateTimestamp": str(t), "fundingRate": "0.0001"}
                                    for t in (16_000_000_000 * 100, 16_000_000_000 * 100 - 28_800_000)]}}
        with patch("derivatives.get_json", return_value=page):
            events = bybit_funding("BTCUSDT", None, pd.Timestamp("2020-03-25"))
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(events["hourly"].iloc[0], 0.0001 / 8)

    def test_coinbase_hourly_windows_stay_under_300_candles(self):
        from derivatives import fetch_spot_hourly

        seen = []

        def reply(url, params=None, payload=None):
            a, b = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
            seen.append((b - a) / pd.Timedelta(hours=1) + 1)
            return [[int(a.timestamp()), 1, 1, 100.0, 1, 1]]

        with patch("derivatives.get_json", side_effect=reply), \
                patch("derivatives._now", return_value=pd.Timestamp("2026-01-31 10:30")):
            frame = fetch_spot_hourly("BTC", None, pd.Timestamp("2026-01-01"))
        self.assertTrue(all(count <= 300 for count in seen))
        self.assertEqual(len(frame), len(seen))

    def test_curve_compares_each_contract_with_spot_at_its_own_price_time(self):
        from derivatives import curve_table

        hours = pd.date_range("2026-12-10", "2026-12-17 14:00", freq="h")
        spot = pd.Series(45000.0, index=hours)
        spot.loc["2026-12-16 21:00"] = 45500.0  # settlement hour (15:00 Chicago) on 16 Dec
        quotes = [("BTCZ26", pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-16"), 45500.0),
                  ("BTCH27", pd.Timestamp("2027-03-25"), pd.Timestamp("2026-12-11"), 45450.0)]
        table = curve_table(quotes, spot, pd.Timestamp("2026-12-17 14:30"))
        self.assertAlmostEqual(table.loc[0, "Premium (%)"], 0)
        self.assertTrue(pd.isna(table.loc[0, "Annualised basis (%)"]))
        self.assertAlmostEqual(table.loc[1, "Premium (%)"], 1.0)
        self.assertEqual(list(table["Note"]), ["", "stale price"])

    def test_treasury_four_week_coupon_equivalent_on_365_days(self):
        from derivatives import treasury_bill_frame

        text = ('Date,"4 WEEKS BANK DISCOUNT","4 WEEKS COUPON EQUIVALENT","6 WEEKS BANK DISCOUNT"\n'
                "12/24/2026,4.16,4.23,4.23\n03/02/2027,4.00,4.10,4.10\n")
        frame = treasury_bill_frame(text)
        # 24 Dec 2026: the next year has no 29 February (2027) -> unchanged.
        self.assertAlmostEqual(frame.loc["2026-12-24", "close"], 4.23)
        # 2 Mar 2027: the year after contains 29 Feb 2028 -> restated on 365 days.
        self.assertAlmostEqual(frame.loc["2027-03-02", "close"], 4.10 * 365 / 366)
    def test_binance_estimate_follows_the_published_formula(self):
        from derivatives import binance_estimated_funding

        minutes = pd.date_range("2026-11-30", "2026-12-02", freq="min", inclusive="left")
        flat = pd.Series(0.0002, index=minutes)

        def day_file(symbol, day):
            return flat.loc[flat.index.normalize() == day]

        with patch("derivatives._premium_minutes", side_effect=day_file):
            times = pd.DatetimeIndex(["2026-12-01 08:00", "2026-12-01 16:00"])
            rates = binance_estimated_funding("BTCUSDT", times)
            # premium 0.02% above the 0.01% interest: clamp(0.01% - 0.02%) = -0.01% -> funding 0.01%
            self.assertTrue(all(abs(r - 0.0001) < 1e-12 for r in rates))
            high = flat * 10  # premium 0.2%: clamp at -0.05% -> 0.15%
            with patch("derivatives._premium_minutes",
                       side_effect=lambda symbol, day: high.loc[high.index.normalize() == day]):
                self.assertAlmostEqual(binance_estimated_funding("BTCUSDT", times[:1]).iloc[0], 0.0015)

    def test_curve_uses_finished_sessions_only(self):
        from derivatives import last_completed_session

        # 21:00 UTC = 15:00 Chicago (winter): session not finished, use the day before.
        self.assertEqual(last_completed_session(pd.Timestamp("2026-12-17 21:00")), pd.Timestamp("2026-12-16"))
        # 22:30 UTC = 16:30 Chicago: today's session is finished.
        self.assertEqual(last_completed_session(pd.Timestamp("2026-12-17 22:30")), pd.Timestamp("2026-12-17"))

    def test_hyperliquid_windows_and_roll_consistency(self):
        from derivatives import basis_frame, hyperliquid_funding, roll_consistency

        calls = []

        def reply(url, params=None, payload=None):
            calls.append(payload)
            return [{"time": payload["startTime"], "fundingRate": "0.0000125"}]

        with patch("derivatives.get_json", side_effect=reply), \
                patch("derivatives._now", return_value=pd.Timestamp("2026-02-01")):
            events = hyperliquid_funding("BTC", None, pd.Timestamp("2026-01-01"))
        self.assertTrue(all(c["endTime"] - c["startTime"] <= 480 * 3_600_000 for c in calls))
        self.assertEqual(len(events), len(calls))
        futures = pd.Series([100.0, 100.05], index=pd.DatetimeIndex(["2026-12-22", "2026-12-23"]))
        spot = pd.Series(100.0, index=pd.date_range("2026-12-20", "2026-12-25", freq="h"))
        rolls = roll_consistency(basis_frame(futures, spot))
        self.assertEqual(rolls["Last day before expiry"].iloc[0], pd.Timestamp("2026-12-23"))
        self.assertAlmostEqual(rolls["Premium (%)"].iloc[0], 0.05)

    def test_binance_online_adds_marked_estimates_after_the_last_official_month(self):
        from derivatives import _events, binance_funding, estimated_days

        official = _events([int(pd.Timestamp("2026-11-30 16:00").timestamp() * 1000)], [0.0001], [8])

        def estimate(symbol, times, hours=8):
            return pd.Series(0.0002, index=times[:3])

        with patch("derivatives.binance_api_funding", side_effect=DataError("451")), \
                patch("derivatives.binance_file_funding", return_value=official), \
                patch("derivatives.binance_estimated_funding", side_effect=estimate), \
                patch("derivatives._now", return_value=pd.Timestamp("2026-12-02 10:00")):
            events = binance_funding("BTCUSDT", None, pd.Timestamp("2019-09-01"))
        self.assertEqual(list(events.index), list(pd.to_datetime(["2026-11-30 16:00", "2026-12-01 00:00",
                                                                  "2026-12-01 08:00", "2026-12-01 16:00"])))
        self.assertEqual(list(events["estimated"]), [False, True, True, True])
        self.assertEqual(list(estimated_days(events)), [pd.Timestamp("2026-12-01")])
        # Once Binance publishes December, the official rate replaces the estimate at the same time.
        history = History()
        history.read(lambda since: events)
        replaced = _events([int(pd.Timestamp("2026-12-01 00:00").timestamp() * 1000)], [0.00015], [8])
        merged, _ = history.read(lambda since: replaced, force=True)
        self.assertFalse(merged.loc["2026-12-01 00:00", "estimated"])
        self.assertAlmostEqual(merged.loc["2026-12-01 00:00", "hourly"], 0.00015 / 8)

    def test_basis_skips_expiry_days_holidays_and_early_settlements(self):
        from derivatives import basis_frame, no_settlement_days

        special = no_settlement_days(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
        self.assertEqual(special.loc["2025-12-24"], "Early settlement 12:00 CT")
        self.assertEqual(special.loc["2025-11-28"], "Early settlement 12:00 CT")
        self.assertEqual(special.loc["2025-05-26"], "US holiday: no settlement")
        self.assertEqual(special.loc["2025-04-18"], "US holiday: no settlement")  # Good Friday
        self.assertNotIn(pd.Timestamp("2025-10-13"), special.index)  # Columbus Day: CME open
        dates = pd.DatetimeIndex(["2025-05-23", "2025-05-26", "2025-05-30", "2025-06-02"])
        futures = pd.Series(101.0, index=dates)
        spot = pd.Series(100.0, index=pd.date_range("2025-05-20", "2025-06-05", freq="h"))
        frame = basis_frame(futures, spot)
        self.assertTrue(pd.notna(frame.loc["2025-05-23", "Premium (%)"]))
        self.assertTrue(pd.isna(frame.loc["2025-05-26", "Premium (%)"]))  # Memorial Day
        self.assertTrue(pd.isna(frame.loc["2025-05-30", "Premium (%)"]))  # May expiry
        self.assertTrue(frame.loc["2025-05-30", "Excluded"].startswith("Expiry day"))
        self.assertTrue(pd.notna(frame.loc["2025-06-02", "Premium (%)"]))

    def test_review_fixes_ghost_rows_new_year_sessions_and_report_date_price(self):
        import requests

        from derivatives import _binance_file, basis_frame, no_settlement_days, spot_at_settlement

        # A2: a row the source moved (26 Dec relabelled 28 Dec) does not stay in the cache.
        first = frame({"2026-12-23": {"close": 1.0}, "2026-12-26": {"close": 2.0}})
        moved = frame({"2026-12-23": {"close": 1.0}, "2026-12-28": {"close": 3.0}})
        history = History(overlap_days=3)
        history.read(lambda since: first)
        cached, _ = history.read(lambda since: moved, force=True)
        self.assertEqual(list(cached.index), [pd.Timestamp("2026-12-23"), pd.Timestamp("2026-12-28")])
        # A3: CME is open on Friday 31 December when New Year's Day is a Saturday.
        special = no_settlement_days(pd.Timestamp("2021-12-01"), pd.Timestamp("2022-01-31"))
        self.assertNotIn(pd.Timestamp("2021-12-31"), special.index)
        # A1: weekend rows and the unfinished session get no premium.
        dates = pd.DatetimeIndex(["2026-12-23", "2026-12-26", "2026-12-28"])
        spot = pd.Series(100.0, index=pd.date_range("2026-12-20", "2026-12-29", freq="h"))
        basis = basis_frame(pd.Series(101.0, index=dates), spot, now=pd.Timestamp("2026-12-28 17:00"))
        self.assertTrue(basis.loc["2026-12-26", "Excluded"].startswith("Weekend"))
        self.assertTrue(basis.loc["2026-12-28", "Excluded"].startswith("Session not finished"))
        self.assertTrue(pd.notna(basis.loc["2026-12-23", "Premium (%)"]))
        # A6: the report-date price is spot at the 15:00 Chicago settlement (21:00 UTC in winter).
        spot.loc["2026-12-22 21:00"] = 123.0
        self.assertEqual(spot_at_settlement(spot, pd.DatetimeIndex(["2026-12-22"])).iloc[0], 123.0)
        # A4: a network failure on Binance files is a DataError, not a crash.
        with patch("derivatives.requests.get", side_effect=requests.ConnectionError("reset")):
            with self.assertRaises(DataError):
                _binance_file("https://data.binance.vision/x.zip")

if __name__ == "__main__":
    unittest.main()
