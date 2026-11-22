import json
import unittest
from unittest.mock import patch

import pandas as pd
from curl_cffi.requests.exceptions import DNSError
from streamlit.testing.v1 import AppTest

from analytics import (OI_ROW, PRICE_ROW, changes, comparison, cot_index, cycle_paths, cycle_table, cycle_windows,
                       holders, positions, trader_counts)
from market_data import CODE, DATE, FEATURED, NAME, OI, DataError, History, catalog, contract_size, fetch_cot, yahoo_daily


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


if __name__ == "__main__":
    unittest.main()
