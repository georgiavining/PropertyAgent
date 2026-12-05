"""
Eldon Chambers (Rightmove 94990938) using an excerpt of the real listing page,
not a hand-written stand-in. The excerpt is the page's stripped text, cut down;
the full saved page is not in git. No calls to Rightmove or the Anthropic API.
"""

import unittest

from connectors.navigator import strip_html
from pipeline.extract import (
    extract_listing, _drop_other_properties, _is_auction_text,
)
from tests.helpers import (
    FakeLLM, block_network, fixture_text, listing_from_card, llm_response,
)

FIXTURE = "rightmove_listing_94990938_excerpt.txt"
ELDON_URL = "https://www.rightmove.co.uk/properties/94990938"
ELDON_TITLE = "Eldon Chambers, 2-3 Wheeler Gate, Nottingham, NG1 2NS"


def eldon_listing():
    return listing_from_card(
        fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE)


class RealPageCutTests(unittest.TestCase):

    def setUp(self):
        text = strip_html(fixture_text(FIXTURE))
        self.kept, self.heading = _drop_other_properties(text, eldon_listing())

    def test_cut_at_nearest_stations_keeps_auction_wording(self):
        self.assertEqual(self.heading, "nearest stations")
        self.assertIn("For Sale by Public Auction on 10/12/2026", self.kept)
        self.assertNotIn("Auction Fees", self.kept)

    def test_see_similar_properties_link_is_not_a_cut(self):
        # The link sits above the description, so it must not cut the page.
        self.assertIn("See similar properties", self.kept)
        self.assertIn("Description", self.kept)

    def test_description_alone_is_detected_as_auction(self):
        # Rightmove's "to be sold via auction" disclaimer has been cut,
        # so this relies on the listing's own wording.
        self.assertTrue(_is_auction_text(self.kept))


class RealPageExtractTests(unittest.TestCase):

    def setUp(self):
        block_network(self)
        self.page = fixture_text(FIXTURE)

    def run_extract(self, llm):
        return extract_listing(
            eldon_listing(), llm, "fake-model", "unused-brochures-dir",
            "test-agent", request_delay=0,
            listing_page_fetcher=lambda url: self.page,
        )

    def test_detected_as_auction(self):
        llm = FakeLLM(llm_response())

        status, data = self.run_extract(llm)

        self.assertEqual(status, "pass")
        self.assertTrue(data["is_auction"])
        self.assertIn("For Sale by Public Auction", llm.prompts[0])
        self.assertNotIn("Auction Fees", llm.prompts[0])

    def test_to_let_asking_rent_is_not_passing_rent(self):
        # The model wrongly returns the "To Let at £27,500 pax" asking rent.
        llm = FakeLLM(llm_response(passing_rent_pa=27500, tenant_name=None))

        status, data = self.run_extract(llm)

        self.assertEqual(status, "pass")
        self.assertIsNone(data["passing_rent_pa"])
        self.assertIn("To Let at £27,500 pax", llm.prompts[0])


if __name__ == "__main__":
    unittest.main()
