"""
passing_rent_pa must be rent paid under an existing lease, never an asking rent.
Uses saved Rightmove card text; no calls to Rightmove or the Anthropic API.
"""

import unittest

from pipeline.extract import EXTRACTION_PROMPT, extract_listing, _guard_passing_rent
from tests.helpers import (
    FakeLLM, block_network, fixture_text, listing_from_card, llm_response,
)

ELDON_URL = "https://www.rightmove.co.uk/properties/94990938"
ELDON_TITLE = "Eldon Chambers, 2-3 Wheeler Gate, Nottingham, NG1 2NS"
HOCKLEY_URL = "https://www.rightmove.co.uk/properties/760585663527472"
HOCKLEY_TITLE = "Hockley Arts Club, 25 Warser Gate, Nottingham, Nottinghamshire"


def run_extract(listing, llm):
    return extract_listing(
        listing, llm, "fake-model", "unused-brochures-dir", "test-agent",
        request_delay=0,
    )


class PassingRentTests(unittest.TestCase):

    def setUp(self):
        block_network(self)

    def test_asking_rent_on_vacant_property_is_dropped(self):
        # The model makes the mistake seen in run e91627ea: it returns the
        # "offered To Let at £27,500 pax" asking rent as passing rent.
        listing = listing_from_card(
            fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE)
        llm = FakeLLM(llm_response(passing_rent_pa=27500, tenant_name=None))

        status, data = run_extract(listing, llm)

        self.assertEqual(status, "pass")
        self.assertIsNone(data["passing_rent_pa"])

    def test_rent_paid_by_existing_tenant_is_kept(self):
        listing = listing_from_card(
            fixture_text("hockley_arts_club_card.txt"), HOCKLEY_URL, HOCKLEY_TITLE)
        llm = FakeLLM(llm_response(
            passing_rent_pa=56723, tenant_name="Nonagon Limited"))

        status, data = run_extract(listing, llm)

        self.assertEqual(data["passing_rent_pa"], 56723)

    def test_null_rent_stays_null(self):
        listing = listing_from_card(
            fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE)
        llm = FakeLLM(llm_response(passing_rent_pa=None))

        _, data = run_extract(listing, llm)

        self.assertIsNone(data["passing_rent_pa"])

    def test_guard_also_covers_partial_json_fallback(self):
        # A malformed response goes through _partial_json_extract, which can
        # still pick up a rent; the guard runs after it.
        listing = listing_from_card(
            fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE)
        llm = FakeLLM({})
        llm.response = '{"passing_rent_pa": 27500, "tenant_name": null,'  # truncated

        _, data = run_extract(listing, llm)

        self.assertIsNone(data["passing_rent_pa"])

    def test_guard_keeps_rent_when_text_has_no_vacancy_wording(self):
        data = {"passing_rent_pa": 30000, "tenant_name": None}
        _guard_passing_rent(data, "Let to a local trader at £30,000 pa.")
        self.assertEqual(data["passing_rent_pa"], 30000)

    def test_prompt_defines_passing_rent_strictly(self):
        prompt = EXTRACTION_PROMPT.lower()
        for phrase in ["existing lease", "vacant", "to let", "asking", "erv"]:
            self.assertIn(phrase, prompt)

    def test_prompt_sent_to_model_includes_listing_text(self):
        listing = listing_from_card(
            fixture_text("eldon_chambers_card.txt"), ELDON_URL, ELDON_TITLE)
        llm = FakeLLM(llm_response())

        run_extract(listing, llm)

        self.assertIn("offered To Let at £27,500 pax", llm.prompts[0])


if __name__ == "__main__":
    unittest.main()
