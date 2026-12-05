"""
Auction detection in Tier 3, and updating the stored listing.
Uses saved text and a hand-written listing page; no calls to Rightmove or the
Anthropic API.
"""

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from pipeline.extract import extract_listing, _is_auction_text
from utils.db import (
    create_run, init_schema, insert_raw_listing, mark_listing_auction, upsert_sources,
)
from tests.helpers import (
    FakeLLM, block_network, fixture_text, listing_from_card, llm_response,
)

ELDON_URL = "https://www.rightmove.co.uk/properties/94990938"
ELDON_TITLE = "Eldon Chambers, 2-3 Wheeler Gate, Nottingham, NG1 2NS"


class AuctionTextTests(unittest.TestCase):

    def test_agent_name_alone_is_not_an_auction(self):
        # The Eldon search card only mentions "Marketed by Auction Estates Ltd".
        self.assertFalse(_is_auction_text(fixture_text("eldon_chambers_card.txt")))

    def test_public_auction_wording_is_an_auction(self):
        self.assertTrue(_is_auction_text(
            fixture_text("eldon_chambers_listing_page.html")))

    def test_method_of_sale_auction_is_an_auction(self):
        self.assertTrue(_is_auction_text(fixture_text("aura_card.txt")))

    def test_let_property_is_not_an_auction(self):
        self.assertFalse(_is_auction_text(fixture_text("hockley_arts_club_card.txt")))

    def test_other_sale_wording(self):
        for text in ["To be offered at auction on 10 December",
                     "Sold via online auction", "Auction date: 10/12/2026",
                     "Lot number 14"]:
            with self.subTest(text=text):
                self.assertTrue(_is_auction_text(text))


class ExtractListingAuctionTests(unittest.TestCase):

    def setUp(self):
        block_network(self)
        self.listing = listing_from_card(
            fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE)
        self.llm = FakeLLM(llm_response())

    def run_extract(self, fetcher=None):
        return extract_listing(
            self.listing, self.llm, "fake-model", "unused-brochures-dir",
            "test-agent", request_delay=0, listing_page_fetcher=fetcher,
        )

    def test_listing_page_wording_marks_auction(self):
        page_html = fixture_text("eldon_chambers_listing_page.html")
        fetched = []

        def fetcher(url):
            fetched.append(url)
            return page_html

        _, data = self.run_extract(fetcher)

        self.assertEqual(fetched, [ELDON_URL])
        self.assertTrue(data["is_auction"])
        self.assertIn("For Sale by Public Auction", self.llm.prompts[0])

    def test_card_text_only_is_not_an_auction(self):
        _, data = self.run_extract(None)
        self.assertFalse(data["is_auction"])

    def test_failed_page_fetch_falls_back_to_card(self):
        def fetcher(url):
            raise RuntimeError("page timed out")

        status, data = self.run_extract(fetcher)

        self.assertEqual(status, "pass")
        self.assertFalse(data["is_auction"])

    def test_connector_auction_flag_is_kept(self):
        self.listing["is_auction"] = 1
        _, data = self.run_extract(None)
        self.assertTrue(data["is_auction"])

    def test_detected_auction_triggers_vat_check(self):
        self.llm = FakeLLM(llm_response(vat_elected=True))
        page_html = fixture_text("eldon_chambers_listing_page.html")

        status, _ = self.run_extract(lambda url: page_html)

        self.assertEqual(status, "fail")


class MarkListingAuctionTests(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.db = str(Path(self.tmpdir) / "test.db")
        init_schema(self.db)

    def test_mark_listing_auction_updates_raw_listing(self):
        upsert_sources(self.db, [{"id": "rightmove_commercial", "name": "Rightmove Commercial"}])
        run_id = create_run(self.db)
        lid = insert_raw_listing(self.db, run_id, {
            "source_id": "rightmove_commercial", "external_id": "94990938",
            "url": ELDON_URL, "title": ELDON_TITLE, "is_auction": False,
        })

        self.assertIsNotNone(lid)

        mark_listing_auction(self.db, lid)

        conn = sqlite3.connect(self.db)
        try:
            (flag,) = conn.execute(
                "SELECT is_auction FROM raw_listings WHERE listing_id = ?", (lid,)
            ).fetchone()
        finally:
            conn.close()
        self.assertEqual(flag, 1)


if __name__ == "__main__":
    unittest.main()
