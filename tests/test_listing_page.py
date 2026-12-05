"""
Safety of the Tier 3 listing-page loads: delay and per-run cap, failed and
blocked pages, pages about another property, and text about other properties.
No calls to Rightmove, Playwright or the Anthropic API.
"""

import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from pipeline.extract import ListingPageFetcher, extract_listing
from utils.config import load_config
from tests.helpers import (
    FakeLLM, block_network, fixture_text, listing_from_card, llm_response,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ELDON_URL = "https://www.rightmove.co.uk/properties/94990938"
ELDON_TITLE = "Eldon Chambers, 2-3 Wheeler Gate, Nottingham, NG1 2NS"


class _FakeNavigator:
    def __init__(self, fetch_fn, last_error=None):
        self.fetch_listing_page = fetch_fn
        self.last_error = last_error


class ListingPageFetcherTests(unittest.TestCase):

    def setUp(self):
        self.sleeps = []
        self.calls = []

    def make(self, delay=1.5, max_fetches=3):
        return ListingPageFetcher(delay, max_fetches, sleep=self.sleeps.append)

    def fetch_fn(self, url):
        self.calls.append(url)
        return "<html>page</html>"

    def test_waits_delay_before_every_load(self):
        pages = self.make(delay=1.5)
        pages.fetch(self.fetch_fn, "u1")
        pages.fetch(self.fetch_fn, "u2")
        self.assertEqual(self.sleeps, [1.5, 1.5])
        self.assertEqual(self.calls, ["u1", "u2"])

    def test_stops_loading_at_cap(self):
        pages = self.make(max_fetches=2)
        results = [pages.fetch(self.fetch_fn, f"u{i}") for i in range(4)]
        self.assertEqual(self.calls, ["u0", "u1"])
        self.assertEqual(results[2:], [None, None])
        self.assertEqual(len(self.sleeps), 2)   # no wait when over the cap

    def test_cap_is_shared_across_sources(self):
        pages = self.make(max_fetches=2)
        a = pages.for_source(_FakeNavigator(self.fetch_fn))
        b = pages.for_source(_FakeNavigator(self.fetch_fn))
        a("u1"); b("u2"); a("u3")
        self.assertEqual(self.calls, ["u1", "u2"])
        self.assertIn("cap of 2", a.last_reason)

    def test_reason_comes_from_navigator_error(self):
        nav = _FakeNavigator(lambda url: None, last_error="HTTP 403")
        fetcher = self.make().for_source(nav)
        self.assertIsNone(fetcher("u1"))
        self.assertEqual(fetcher.last_reason, "HTTP 403")

    def test_reason_for_exception(self):
        def broken(url):
            raise RuntimeError("timeout")
        fetcher = self.make().for_source(_FakeNavigator(broken))
        fetcher("u1")
        self.assertEqual(fetcher.last_reason, "load failed: timeout")

    def test_reason_cleared_after_success(self):
        pages = self.make()
        pages.last_reason = "old"
        pages.fetch(self.fetch_fn, "u1")
        self.assertIsNone(pages.last_reason)

    def test_failed_load_returns_none_and_counts_towards_cap(self):
        def broken(url):
            self.calls.append(url)
            raise RuntimeError("timeout")
        pages = self.make(max_fetches=1)
        self.assertIsNone(pages.fetch(broken, "u1"))
        self.assertIsNone(pages.fetch(broken, "u2"))
        self.assertEqual(self.calls, ["u1"])

    def test_no_navigator_gives_no_fetcher(self):
        self.assertIsNone(self.make().for_source(None))

    def test_cap_of_zero_never_loads(self):
        pages = self.make(max_fetches=0)
        self.assertIsNone(pages.fetch(self.fetch_fn, "u1"))
        self.assertEqual(self.calls, [])


class ConfigTests(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        with open(REPO_ROOT / "config.yaml", encoding="utf-8") as f:
            self.raw = yaml.safe_load(f)

    def load(self):
        path = Path(self.tmpdir) / "config.yaml"
        path.write_text(yaml.safe_dump(self.raw), encoding="utf-8")
        return load_config(str(path))

    def test_cap_read_from_config(self):
        self.raw["run"]["max_listing_page_fetches"] = 7
        self.assertEqual(self.load().max_listing_page_fetches, 7)

    def test_cap_defaults_when_missing(self):
        self.raw["run"].pop("max_listing_page_fetches", None)
        self.assertEqual(self.load().max_listing_page_fetches, 20)


class PageContentTests(unittest.TestCase):
    """extract_listing must only use page text that is this listing's own."""

    def setUp(self):
        block_network(self)
        self.listing = listing_from_card(
            fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE,
            postcode="NG12NS")
        self.llm = FakeLLM(llm_response())

    def run_with_page(self, fixture):
        html = fixture_text(fixture)
        return extract_listing(
            self.listing, self.llm, "fake-model", "unused-brochures-dir",
            "test-agent", request_delay=0, listing_page_fetcher=lambda url: html,
        )

    def test_block_page_is_not_used(self):
        status, data = self.run_with_page("blocked_page.html")
        self.assertEqual(status, "pass")
        self.assertFalse(data["is_auction"])
        self.assertNotIn("verify you are human", self.llm.prompts[0])
        self.assertIn("block or error page", data["t3_notes"])

    def test_page_about_another_property_is_not_used(self):
        _, data = self.run_with_page("other_listing_page.html")
        self.assertFalse(data["is_auction"])
        self.assertNotIn("Lenton Lane", self.llm.prompts[0])
        self.assertIn("doesn't mention this listing", data["t3_notes"])

    def test_similar_properties_section_is_dropped(self):
        _, data = self.run_with_page("eldon_listing_page_with_similar.html")
        self.assertFalse(data["is_auction"])
        prompt = self.llm.prompts[0]
        self.assertIn("five-storey restaurant", prompt)   # own page text kept
        self.assertNotIn("Lenton Lane", prompt)
        self.assertNotIn("18,000", prompt)               # other property's rent

    def test_own_page_matched_by_postcode(self):
        _, data = self.run_with_page("eldon_chambers_listing_page.html")
        self.assertTrue(data["is_auction"])
        self.assertNotIn("listing page not used", data.get("t3_notes") or "")

    def test_empty_page_is_noted(self):
        _, data = extract_listing(
            self.listing, self.llm, "fake-model", "unused-brochures-dir",
            "test-agent", request_delay=0, listing_page_fetcher=lambda url: None,
        )
        self.assertFalse(data["is_auction"])
        self.assertIn("listing page not used", data["t3_notes"])

    # The gap seen in run 181f1b0f: ~100 chars of page text was added with no note.

    def test_title_only_page_is_not_used_and_noted(self):
        _, data = self.run_with_page("title_only_page.html")
        self.assertIn("only", data["t3_notes"])
        self.assertIn("chars of page text", data["t3_notes"])
        # Script data is stripped, so its "auction": true must not count either.
        self.assertFalse(data["is_auction"])

    def test_heading_above_description_is_ignored(self):
        # "Recently viewed" sits above the listing's own description, so it
        # must not cut; the page's own auction wording is then seen.
        _, data = self.run_with_page("early_heading_page.html")
        self.assertIn("Old Market Square", self.llm.prompts[0])
        self.assertTrue(data["is_auction"])
        self.assertNotIn("listing page not used", data.get("t3_notes") or "")

    def test_cut_to_almost_nothing_is_noted_with_heading(self):
        # Without a card description to locate, a heading line anywhere counts.
        self.listing["description"] = ""
        _, data = self.run_with_page("early_heading_page.html")
        self.assertIn("cut at 'recently viewed'", data["t3_notes"])
        self.assertIn("stripped page", data["t3_notes"])
        self.assertFalse(data["is_auction"])

    def test_similar_section_cut_keeps_own_text_without_note(self):
        _, data = self.run_with_page("eldon_listing_page_with_similar.html")
        self.assertIn("Old Market Square", self.llm.prompts[0])
        self.assertNotIn("listing page not used", data.get("t3_notes") or "")

    def test_navigator_reason_reaches_note(self):
        from pipeline.extract import ListingPageFetcher
        nav = _FakeNavigator(lambda url: None, last_error="HTTP 403")
        fetcher = ListingPageFetcher(0, 5, sleep=lambda s: None).for_source(nav)
        _, data = extract_listing(
            self.listing, self.llm, "fake-model", "unused-brochures-dir",
            "test-agent", request_delay=0, listing_page_fetcher=fetcher,
        )
        self.assertIn("listing page not used: HTTP 403", data["t3_notes"])

    def test_no_fetcher_is_noted(self):
        _, data = extract_listing(
            self.listing, self.llm, "fake-model", "unused-brochures-dir",
            "test-agent", request_delay=0, listing_page_fetcher=None,
        )
        self.assertIn("no listing-page fetcher", data["t3_notes"])

    def test_llm_failure_keeps_page_note(self):
        class BrokenLLM:
            def extract(self, prompt, model):
                raise RuntimeError("API down")
        _, data = extract_listing(
            self.listing, BrokenLLM(), "fake-model", "unused-brochures-dir",
            "test-agent", request_delay=0, listing_page_fetcher=lambda url: None,
        )
        self.assertIn("listing page not used", data["t3_notes"])
        self.assertIn("LLM extraction failed", data["t3_notes"])


class RealRightmovePageTests(unittest.TestCase):
    """
    Stripped text of a real saved Rightmove listing page (89793087, Unit 2
    Commodore Court), as written by the navigator in run 181f1b0f's follow-up.
    strip_html leaves this text unchanged, so it can stand in for the HTML.
    """

    URL = "https://www.rightmove.co.uk/properties/89793087"
    # As stored in raw_listings for this listing
    LISTING = {
        "listing_id": "58a1977b-ecd",
        "url": URL,
        "title": "Unit 2 Commodore Court, Nuthall Road, Nottingham, Nottinghamshire, NG8 5DQ",
        "description": (
            "Prominent, modern roadside retail unit extending to 3,015 sq. ft. "
            "(280.20 sq m). Very busy arterial route out of Nottingham (A610), which "
            "links the City to the J26 of the M1. Nottingham is one of the UK's "
            "largest cities and is consistently in the top ten centres ranked "
            "nationally by size of shopping catchment."
        ),
        "postcode": "NG85DQ",
        "brochure_url": None,
        "is_auction": 0,
    }

    def setUp(self):
        block_network(self)
        self.page = fixture_text("rightmove_listing_89793087.txt")
        self.llm = FakeLLM(llm_response())

    def run_page(self, page=None, **listing_changes):
        page = self.page if page is None else page
        listing = dict(self.LISTING, **listing_changes)
        with self.assertLogs("pipeline.extract", level="INFO") as cm:
            status, data = extract_listing(
                listing, self.llm, "fake-model", "unused-brochures-dir",
                "test-agent", request_delay=0, listing_page_fetcher=lambda url: page,
            )
        self.logs = cm.output
        return status, data

    def page_part(self):
        """The page text that was sent to the model."""
        prompt = self.llm.prompts[0]
        start = prompt.index("High street retail property for sale in Unit 2")
        return prompt[start:]

    def page_lines_between(self, first, last):
        lines = self.page.split("\n")
        i = next(n for n, l in enumerate(lines) if l.strip() == first)
        j = next(n for n, l in enumerate(lines) if l.strip() == last)
        return lines[i:j + 1]

    def test_cut_is_at_nearest_stations(self):
        self.run_page()
        self.assertTrue(any("cut at 'nearest stations'" in l for l in self.logs))

    def test_everything_before_nearest_stations_is_kept(self):
        # Title, price, key features, full description, tenure, VAT, service
        # charge, legal costs, AML, location block: every line up to Street View.
        self.run_page()
        sent = self.page_part()
        for line in self.page_lines_between(
                "High street retail property for sale in Unit 2 Commodore Court, "
                "Nuthall Road, Nottingham, Nottinghamshire, NG8 5DQ, NG8",
                "Street View"):
            self.assertIn(line.strip(), sent)

    def test_description_facts_reach_model(self):
        self.run_page()
        sent = self.page_part()
        for fact in [
            "For Sale by private treaty.",
            "Offers based on £350,000 are sought for the Long Leasehold interest",
            "A new 999 year lease will be granted on completion at a peppercorn ground rent.",
            "We are advised that VAT is payable.",
            "There is a service charge payable towards the upkeep of the communal areas.",
            "occupies a prominent roadside location on the busy A610",
        ]:
            self.assertIn(fact, sent)

    def test_agent_blurb_and_disclaimer_do_not_reach_model(self):
        self.run_page()
        sent = self.page_part()
        for text in ["NEAREST STATIONS", "property Auctions",
                     "Bond Wolfe is a multi-disciplined", "MARKETED BY",
                     "More properties from Bond Wolfe", "Rightmove.co.uk makes no warranty"]:
            self.assertNotIn(text, sent)

    def test_not_an_auction_and_no_note(self):
        status, data = self.run_page()
        self.assertEqual(status, "pass")
        self.assertFalse(data["is_auction"])
        self.assertNotIn("listing page not used", data.get("t3_notes") or "")

    def test_see_similar_properties_link_does_not_cut(self):
        self.run_page()
        self.assertIn("See similar properties", self.page_part())

    def test_same_cut_when_description_not_found(self):
        self.run_page(description="")
        sent = self.page_part()
        self.assertIn("We are advised that VAT is payable.", sent)
        self.assertNotIn("property Auctions", sent)

    def test_similar_section_after_description_is_cut(self):
        other = ("Similar properties\n"
                 "Unit 9, Lenton Lane, Nottingham, NG7 2PW\n"
                 "For Sale by Public Auction. Let at a passing rent of £18,000 pa.")
        page = self.page.replace(
            "Read full description", other + "\nRead full description", 1)
        _, data = self.run_page(page)
        sent = self.page_part()
        self.assertIn("We are advised that VAT is payable.", sent)
        self.assertNotIn("Lenton Lane", sent)
        self.assertNotIn("18,000", sent)
        self.assertFalse(data["is_auction"])
        self.assertTrue(any("cut at 'similar properties'" in l for l in self.logs))

    def test_heading_above_description_does_not_cut(self):
        page = self.page.replace(
            "See similar properties", "See similar properties\nSimilar properties", 1)
        self.run_page(page)
        self.assertIn("We are advised that VAT is payable.", self.page_part())


class PageTextLoggingTests(unittest.TestCase):
    """Every listing logs how much page text was added, or why none was."""

    def setUp(self):
        block_network(self)
        self.listing = listing_from_card(
            fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE,
            postcode="NG12NS")

    def logs_for(self, fetcher, listing=None):
        with self.assertLogs("pipeline.extract", level="INFO") as cm:
            extract_listing(
                listing or self.listing, FakeLLM(llm_response()), "fake-model",
                "unused-brochures-dir", "test-agent", request_delay=0,
                listing_page_fetcher=fetcher,
            )
        return [l for l in cm.output if "listing page:" in l]

    def test_logs_chars_added(self):
        html = fixture_text("eldon_chambers_listing_page.html")
        lines = self.logs_for(lambda url: html)
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"test-listing: listing page: added \d+ chars")

    def test_logs_reason_when_none_added(self):
        html = fixture_text("title_only_page.html")
        lines = self.logs_for(lambda url: html)
        self.assertEqual(len(lines), 1)
        self.assertIn("none added — only", lines[0])

    def test_logs_reason_when_brochure_used(self):
        listing = dict(self.listing, brochure_url="https://example.invalid/b.pdf")
        with mock.patch("pipeline.extract._download_brochure", return_value=None):
            lines = self.logs_for(lambda url: self.fail("page must not be fetched"),
                                  listing)
        self.assertEqual(len(lines), 1)
        self.assertIn("none added — brochure found", lines[0])


# ── GenericNavigator: listing-page loads ──────────────────────────────────────

class _FakeResponse:
    def __init__(self, status):
        self.status = status


class _FakePage:
    def __init__(self, status, html, goto_error=None):
        self.response = None if status is None else _FakeResponse(status)
        self.html = html
        self.goto_error = goto_error
        self.clicks = []

    async def goto(self, url, **kwargs):
        if self.goto_error:
            raise self.goto_error
        return self.response

    async def wait_for_timeout(self, ms):
        pass

    async def content(self):
        return self.html

    async def click(self, selector, **kwargs):
        self.clicks.append(selector)

    def locator(self, selector):
        self.clicks.append(selector)
        raise AssertionError("listing pages must not use locators")


class _FakeBrowser:
    def __init__(self, page):
        self.page = page
        self.closed = False

    async def new_context(self, **kwargs):
        return self

    async def new_page(self):
        return self.page

    async def close(self):
        self.closed = True


class _FakePlaywright:
    def __init__(self, browser):
        self.chromium = self
        self.browser = browser

    async def launch(self, **kwargs):
        return self.browser

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


# Same brochure settings as rightmove_commercial in portal_config.yaml
RIGHTMOVE_LIKE_CONFIG = {
    "id": "test_portal",
    "actions": [],
    "brochure": {
        "enabled": True,
        "click": "[data-test='brochure-button']",
        "skip": "text=Skip to brochure",
        "timeout_ms": 3000,
    },
}
PAGE_HTML = fixture_text("eldon_chambers_listing_page.html")


class NavigatorListingPageTests(unittest.TestCase):

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        patcher = mock.patch("connectors.navigator.HTML_DIR", self.tmpdir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fetch(self, status, html=PAGE_HTML, goto_error=None):
        from connectors.generic_navigator import GenericNavigator
        self.page = _FakePage(status, html, goto_error)
        browser = _FakeBrowser(self.page)
        self.nav = GenericNavigator(dict(RIGHTMOVE_LIKE_CONFIG), delay=0)
        with mock.patch("connectors.generic_navigator.async_playwright",
                        lambda: _FakePlaywright(browser)):
            result = asyncio.run(self.nav._fetch_listing(ELDON_URL))
        return result, browser

    def saved(self):
        return sorted(p.name for p in self.tmpdir.rglob("*") if p.is_file())

    def test_ok_page_returns_html(self):
        html, _ = self.fetch(200)
        self.assertEqual(html, PAGE_HTML)
        self.assertIsNone(self.nav.last_error)

    def test_no_brochure_click_on_listing_pages(self):
        self.fetch(200)
        self.assertEqual(self.page.clicks, [])

    def test_ok_page_saved_as_html_and_text(self):
        self.fetch(200)
        self.assertEqual(self.saved(), ["listing_94990938.html", "listing_94990938.txt"])
        txt = next(self.tmpdir.rglob("listing_94990938.txt")).read_text(encoding="utf-8")
        self.assertIn("For Sale by Public Auction", txt)
        self.assertNotIn("<p>", txt)

    def test_saved_under_source_and_date(self):
        self.fetch(200)
        path = next(self.tmpdir.rglob("listing_94990938.html"))
        self.assertEqual(path.parent.parent.name, "test_portal")

    def test_blocked_status_returns_none_and_saves_error_page(self):
        for status in (403, 404, 429, 503):
            with self.subTest(status=status):
                html, browser = self.fetch(status, html="<html>Access denied</html>")
                self.assertIsNone(html)
                self.assertTrue(browser.closed)
                self.assertEqual(self.nav.last_error, f"HTTP {status}")
                self.assertIn(f"listing_94990938_http{status}.html", self.saved())

    def test_no_response_returns_none(self):
        html, _ = self.fetch(None)
        self.assertIsNone(html)
        self.assertEqual(self.nav.last_error, "no response")
        self.assertEqual(self.saved(), [])

    def test_load_error_returns_none_with_reason(self):
        html, _ = self.fetch(200, goto_error=RuntimeError("Timeout 30000ms exceeded"))
        self.assertIsNone(html)
        self.assertEqual(self.nav.last_error, "load error: Timeout 30000ms exceeded")

    def test_save_failure_does_not_lose_page(self):
        with mock.patch("connectors.generic_navigator.save_html",
                        side_effect=OSError("disk full")):
            html, _ = self.fetch(200)
        self.assertEqual(html, PAGE_HTML)


if __name__ == "__main__":
    unittest.main()
