"""
Search-URL price snapping to a portal's preset price_steps. The portal
ignores values that aren't dropdown options, so max rounds up, min rounds
down, and a value outside the steps drops its parameter. Tier 1 keeps the
exact config limits. Nothing is fetched and nothing is sent to the API.
"""

import unittest
from urllib.parse import parse_qs, urlparse

from connectors.base import SearchCriteria
from connectors.generic_navigator import (
    GenericNavigator, _drop_query_param, get_portal_config, snap_price,
)
from pipeline.filter import _check_price
from utils.config import criteria_dict, load_config

STEPS = get_portal_config("rightmove_commercial")["price_steps"]

TEMPLATE = (
    "https://www.example.com/find.html?locationIdentifier=REGION%5E1019"
    "&maxPrice={max_price}&minPrice={min_price}&index={index}"
)
PAGINATION = {"type": "url", "url_param": "index", "increment": 24}


def criteria(min_gbp, max_gbp, buffer_pct=0):
    return SearchCriteria(
        price_min_pence=min_gbp * 100, price_max_pence=max_gbp * 100,
        price_buffer_pct=buffer_pct, postcode_prefixes=["NG"],
        property_types=["retail"],
    )


def navigator(steps=STEPS):
    cfg = {"id": "test_portal"}
    if steps is not None:
        cfg["price_steps"] = steps
    return GenericNavigator(cfg)


def build(min_gbp, max_gbp, steps=STEPS, template=TEMPLATE, buffer_pct=0):
    url = navigator(steps)._build_url(
        template, criteria(min_gbp, max_gbp, buffer_pct), 0, PAGINATION)
    return url, parse_qs(urlparse(url).query)


class SnapPriceTest(unittest.TestCase):

    def test_exact_step_is_kept_both_ways(self):
        self.assertEqual(snap_price(500000, STEPS, "up"), 500000)
        self.assertEqual(snap_price(500000, STEPS, "down"), 500000)
        self.assertEqual(snap_price(190000, STEPS, "down"), 190000)

    def test_between_steps_max_rounds_up(self):
        self.assertEqual(snap_price(504000, STEPS, "up"), 550000)
        self.assertEqual(snap_price(176000, STEPS, "up"), 180000)

    def test_between_steps_min_rounds_down(self):
        self.assertEqual(snap_price(185000, STEPS, "down"), 180000)
        self.assertEqual(snap_price(504000, STEPS, "down"), 500000)

    def test_across_the_gap(self):
        # No steps between 220000 and 270000
        self.assertEqual(snap_price(245000, STEPS, "down"), 220000)
        self.assertEqual(snap_price(245000, STEPS, "up"), 270000)

    def test_range_edges_are_kept(self):
        self.assertEqual(snap_price(1000000, STEPS, "up"), 1000000)
        self.assertEqual(snap_price(50000, STEPS, "down"), 50000)

    def test_outside_the_range_gives_none(self):
        self.assertIsNone(snap_price(1000001, STEPS, "up"))
        self.assertIsNone(snap_price(49999, STEPS, "down"))

    def test_unsorted_steps(self):
        self.assertEqual(snap_price(260000, [300000, 100000, 250000], "down"), 250000)


class DropQueryParamTest(unittest.TestCase):

    def test_middle(self):
        self.assertEqual(
            _drop_query_param("u?a=1&maxPrice={max_price}&b=2", "max_price"),
            "u?a=1&b=2")

    def test_last(self):
        self.assertEqual(
            _drop_query_param("u?a=1&minPrice={min_price}", "min_price"), "u?a=1")

    def test_first(self):
        self.assertEqual(
            _drop_query_param("u?maxPrice={max_price}&a=1", "max_price"), "u?a=1")

    def test_only(self):
        self.assertEqual(
            _drop_query_param("u?maxPrice={max_price}", "max_price"), "u")


class BuildUrlTest(unittest.TestCase):

    def test_real_config_criteria(self):
        config = load_config()
        sc = config.search_criteria
        crit = SearchCriteria(
            price_min_pence=int(sc.price_min * 100),
            price_max_pence=int(sc.price_max * 100),
            price_buffer_pct=sc.price_buffer_pct,
            postcode_prefixes=sc.postcode_prefixes,
            property_types=sc.property_types,
        )
        portal = get_portal_config("rightmove_commercial")
        url = GenericNavigator(portal)._build_url(
            portal["search_locations"][0]["url"], crit, 0, portal["pagination"])
        self.assertIn("maxPrice=550000&minPrice=190000", url)

    def test_exact_steps(self):
        _, q = build(300000, 500000)
        self.assertEqual(q["minPrice"], ["300000"])
        self.assertEqual(q["maxPrice"], ["500000"])

    def test_between_steps(self):
        _, q = build(185000, 504000)
        self.assertEqual(q["minPrice"], ["180000"])
        self.assertEqual(q["maxPrice"], ["550000"])

    def test_above_top_step_omits_max(self):
        url, q = build(300000, 1200000)
        self.assertNotIn("maxPrice", q)
        self.assertEqual(q["minPrice"], ["300000"])
        self.assertNotIn("{", url)

    def test_below_bottom_step_omits_min(self):
        url, q = build(40000, 500000)
        self.assertNotIn("minPrice", q)
        self.assertEqual(q["maxPrice"], ["500000"])
        self.assertNotIn("{", url)

    def test_both_outside_omits_both(self):
        url, q = build(40000, 1200000)
        self.assertNotIn("minPrice", q)
        self.assertNotIn("maxPrice", q)
        self.assertEqual(q["index"], ["0"])
        self.assertNotIn("&&", url)

    def test_no_price_steps_keeps_exact_values(self):
        _, q = build(200000, 480000, steps=None, buffer_pct=5)
        self.assertEqual(q["minPrice"], ["190000"])
        self.assertEqual(q["maxPrice"], ["504000"])

    def test_logs_requested_and_actual_once_per_location(self):
        nav = navigator()
        crit = criteria(200000, 480000, buffer_pct=5)
        with self.assertLogs("connectors.generic_navigator", "INFO") as logs:
            nav._build_url(TEMPLATE, crit, 0, PAGINATION)
            nav._build_url(TEMPLATE, crit, 1, PAGINATION)
        price_lines = [l for l in logs.output if "Price search" in l]
        self.assertEqual(len(price_lines), 1)
        self.assertIn("£190,000–£504,000", price_lines[0])
        self.assertIn("minPrice=190000, maxPrice=550000", price_lines[0])

    def test_log_says_omitted(self):
        with self.assertLogs("connectors.generic_navigator", "INFO") as logs:
            navigator()._build_url(TEMPLATE, criteria(300000, 1200000), 0, PAGINATION)
        self.assertIn("maxPrice=omitted", logs.output[0])


class Tier1UnchangedTest(unittest.TestCase):

    def test_tier1_uses_exact_config_limits(self):
        crit = criteria_dict(load_config().search_criteria)
        # Inside the widened search (up to £550k) but over the config max + 5%
        self.assertIsNotNone(_check_price({"price_pence": 52_000_000}, crit))
        # Inside the search (from £190k) but under min - 5% (£190,000)
        self.assertIsNotNone(_check_price({"price_pence": 18_900_000}, crit))
        self.assertIsNone(_check_price({"price_pence": 45_000_000}, crit))


class ConfigTest(unittest.TestCase):

    def test_rightmove_steps_are_sorted_ints(self):
        self.assertTrue(all(isinstance(s, int) for s in STEPS))
        self.assertEqual(STEPS, sorted(STEPS))
        self.assertEqual(len(STEPS), len(set(STEPS)))
        self.assertIn(190000, STEPS)
        self.assertIn(220000, STEPS)


if __name__ == "__main__":
    unittest.main()
