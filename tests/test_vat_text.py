"""
VAT wording checked in code, without relying on the model: heading-then-value
layouts, negative values, VAT on fees / rent ignored, TOGC, and the
ambiguous-VAT manual check. Uses an excerpt of the saved Rightmove page for
listing 787736429176432 (run 2cc49db1). No network, no Anthropic API.
"""

import unittest

from pipeline.enrich import enrich_listing
from pipeline.extract import EXTRACTION_PROMPT, extract_listing
from pipeline.report import _vat_str
from pipeline.score import calculate_scores
from pipeline.tiers import record_t3_result
from utils.db import get_t3_passes
from utils.vat import togc_sentence, vat_text_check
from tests.helpers import FakeLLM, block_network, fixture_text, llm_response
from tests.test_vat_rules import DbFlowCase, criteria, patch_lookups

FIXTURE = "rightmove_listing_787736429176432_excerpt.txt"
URL = "https://www.rightmove.co.uk/properties/787736429176432"
# As stored in raw_listings (test4.db)
LISTING = {
    "external_id": "787736429176432",
    "url": URL,
    "title": "Unit 2, Trent Bridge Quays, Meadow Lane, Nottingham",
    "description": "Prime New Build Ground Floor Commercial Investment Opportunity",
    "postcode": "NG23HR",
    "price_pence": 25000000,
    "price_text": "Offers in the region of £250,000",
}
# What the real model returned in run 2cc49db1 (extracted_data, test4.db)
MODEL_RESPONSE = llm_response(
    passing_rent_pa=20000, tenant_name="Second Look Medical Group Ltd",
    tenure_type="leasehold", location_type="out_of_town",
    vat_elected=None, vat_ambiguous=True,
    vat_raw_text="Applicable. however, it is envisaged the transaction will be dealt with as a TOGC.",
)
VAT_LINES = ("VAT\nApplicable. however, it is envisaged the transaction will be "
             "dealt with as a TOGC.")


class VatTextCheckTests(unittest.TestCase):

    def check(self, text):
        return vat_text_check(text).status

    def test_heading_then_value_on_saved_page(self):
        finding = vat_text_check(fixture_text(FIXTURE))
        self.assertEqual(finding.status, "elected")
        self.assertIn("VAT Applicable.", finding.evidence)
        self.assertIn("TOGC", finding.evidence)

    def test_label_layouts_elected(self):
        for text in ["VAT\nApplicable", "VAT:\n\nApplicable", "VAT: Applicable",
                     "VAT - Payable", "VAT applicable: Yes", "VAT is applicable? Yes",
                     "VAT\nThe property has been elected for VAT."]:
            with self.subTest(text=text):
                self.assertEqual(self.check(text), "elected")

    def test_not_applicable_is_clear(self):
        for text in ["VAT: Not applicable", "VAT\nNot applicable", "VAT: N/A",
                     "VAT\nThe property has not been elected for VAT.",
                     "VAT: None", "VAT is not applicable."]:
            with self.subTest(text=text):
                self.assertEqual(self.check(text), "clear")

    def test_negative_answer_beats_phrase(self):
        # "vat applicable" / "vat is applicable" would otherwise match as elected
        for text in ["VAT applicable: No", "VAT is applicable? No",
                     "Is VAT applicable? No", "Price £250,000. VAT applicable: no."]:
            with self.subTest(text=text):
                self.assertEqual(self.check(text), "clear")

    def test_unclear_values_are_unknown(self):
        for text in ["VAT: TBC", "VAT\nPlease contact the agent", "VAT\nLegal Costs"]:
            with self.subTest(text=text):
                self.assertEqual(self.check(text), "unknown")

    def test_vat_on_fees_and_rent_is_ignored(self):
        for text in ["Buyer's premium of £1,500 plus VAT payable on exchange.",
                     "Buyer's Premium: £1,500 + VAT",
                     "Administration fee: £1,200 + VAT",
                     "Each party to bear their own legal costs plus VAT.",
                     "Service charge £2,000 plus VAT per annum.",
                     "Let at £12,000 per annum plus VAT.",
                     "Rent: £20,000 pax plus VAT",
                     "VAT: Payable on the buyer's premium"]:
            with self.subTest(text=text):
                self.assertEqual(self.check(text), "unknown")

    def test_vat_on_price_still_counts_next_to_fees(self):
        for text in ["Guide price £300,000 plus VAT. Buyer's premium £1,500 plus VAT.",
                     "Let at £20,000 pa and offered at £300,000 plus VAT",
                     "Guide Price: £300,000 + VAT"]:
            with self.subTest(text=text):
                self.assertEqual(self.check(text), "elected")

    def test_togc_sentence(self):
        self.assertEqual(
            togc_sentence(VAT_LINES),
            "however, it is envisaged the transaction will be dealt with as a TOGC.")
        self.assertIsNotNone(togc_sentence("To be sold as a transfer of a going concern."))
        self.assertIsNone(togc_sentence("VAT: Applicable"))


class Tier2FeeWordingTests(unittest.TestCase):
    """The old T2 scan rejected auctions on fee wording like this."""

    def setUp(self):
        patch_lookups(self)

    def run_t2(self, description, rule="reject"):
        listing = {"listing_id": "t2", "title": "Lot 5, 12 High Street, Newark, NG24 1AA",
                   "description": description, "postcode": "NG241AA", "address": "",
                   "is_auction": 1}
        return enrich_listing(listing, criteria(vat_elected_auction=rule))

    def test_buyers_premium_plus_vat_does_not_reject(self):
        status, data = self.run_t2("Guide £150,000. Buyer's premium of £1,500 plus VAT.")
        self.assertEqual(status, "pass")
        self.assertNotEqual(data["vat_keyword_flag"], "elected")

    def test_heading_layout_on_card_rejects_auction(self):
        status, data = self.run_t2("Freehold shop.\nVAT\nApplicable")
        self.assertEqual(status, "fail")
        self.assertEqual(data["vat_keyword_flag"], "elected")

    def test_vat_applicable_no_does_not_reject(self):
        status, _ = self.run_t2("Freehold shop. VAT applicable: No")
        self.assertEqual(status, "pass")


class Tier3VatTextTests(unittest.TestCase):

    def setUp(self):
        block_network(self)
        self.page = fixture_text(FIXTURE)

    def run_t3(self, page, response=MODEL_RESPONSE, **rules):
        listing = dict(LISTING, listing_id="t3", brochure_url=None, is_auction=0)
        llm = FakeLLM(response)
        status, data = extract_listing(
            listing, llm, "fake-model", "unused", "test-agent", request_delay=0,
            listing_page_fetcher=lambda url: page, criteria=criteria(**rules))
        return status, data, llm

    def test_page_text_reaches_model(self):
        _, _, llm = self.run_t3(self.page)
        self.assertIn(VAT_LINES, llm.prompts[0])

    def test_model_null_overridden_from_page_text(self):
        status, data, _ = self.run_t3(self.page)
        self.assertTrue(data["vat_elected"])
        self.assertEqual(status, "pass")   # private default: manual_check
        self.assertIn("VAT elected from listing text", data["t3_notes"])
        self.assertIn("Private treaty property VAT elected — manual check", data["t3_notes"])
        # Heading kept, TOGC kept, model's partial text not duplicated
        self.assertIn("VAT Applicable.", data["vat_raw_text"])
        self.assertIn("TOGC", data["vat_raw_text"])
        self.assertEqual(data["vat_raw_text"].count("Applicable."), 1)

    def test_model_false_also_overridden(self):
        _, data, _ = self.run_t3(self.page, llm_response(vat_elected=False))
        self.assertTrue(data["vat_elected"])

    def test_private_reject_fails_at_t3(self):
        status, _, _ = self.run_t3(self.page, vat_elected_private="reject")
        self.assertEqual(status, "fail")

    def test_not_applicable_page_is_not_overridden(self):
        page = self.page.replace(VAT_LINES, "VAT: Not applicable")
        self.assertNotEqual(page, self.page)
        _, data, _ = self.run_t3(page, llm_response(vat_elected=None))
        self.assertIsNone(data["vat_elected"])
        self.assertNotIn("VAT elected", data.get("t3_notes") or "")

    def test_clear_text_never_overrides_model_true(self):
        page = self.page.replace(VAT_LINES, "VAT: Not applicable")
        _, data, _ = self.run_t3(page, llm_response(vat_elected=True))
        self.assertTrue(data["vat_elected"])

    def test_fee_vat_on_page_is_not_overridden(self):
        page = self.page.replace(VAT_LINES, "Buyer's premium of £1,500 plus VAT.")
        _, data, _ = self.run_t3(page, llm_response(vat_elected=None))
        self.assertIsNone(data["vat_elected"])

    def test_prompt_wording(self):
        prompt = EXTRACTION_PROMPT.lower()
        for phrase in ["applicable", "togc", "buyer's premiums", "not applicable"]:
            self.assertIn(phrase, prompt)


class TrentBridgeQuaysDbTests(DbFlowCase):
    """Run 2cc49db1's miss, end to end: T3 → DB → T4 → shortlist → report."""

    def setUp(self):
        super().setUp()
        block_network(self)
        self.lid = self.add_listing(LISTING, {"vat_keyword_flag": "unknown"})

    def run_flow(self, page, response=MODEL_RESPONSE, **rules):
        listing = dict(LISTING, listing_id=self.lid, brochure_url=None, is_auction=0)
        status, data = extract_listing(
            listing, FakeLLM(response), "fake-model", "unused", "test-agent",
            request_delay=0, listing_page_fetcher=lambda url: page,
            criteria=criteria(**rules))
        record_t3_result(self.db, self.run_id, listing, status, data)
        return self.score_and_report(rules)

    def test_ends_manual_check_with_togc_in_report(self):
        shortlist, report = self.run_flow(fixture_text(FIXTURE))
        prop = shortlist[0]
        self.assertEqual(prop["recommendation"], "manual_check")   # was pursue
        self.assertIn("VAT elected (private treaty)", prop["headline"])
        self.assertIsNone(self.stored_vat_pass(self.lid))
        self.assertIn("| VAT | Elected ⚠️ (TOGC expected) |", report)
        self.assertIn("VAT elected — TOGC expected.", report)
        self.assertIn("dealt with as a TOGC.", report)

    def test_not_applicable_scores_normally(self):
        page = fixture_text(FIXTURE).replace(VAT_LINES, "VAT: Not applicable")
        response = dict(MODEL_RESPONSE, vat_elected=None, vat_ambiguous=False,
                        vat_raw_text="Not applicable")
        shortlist, report = self.run_flow(page, response)
        self.assertEqual(shortlist[0]["recommendation"], "pursue")
        self.assertNotIn("TOGC", report)


class AmbiguousVatTests(DbFlowCase):
    """vat_ambiguous with vat_elected null → manual_check on any sale type."""

    RAW = {
        "external_id": "777", "url": "https://www.rightmove.co.uk/properties/777",
        "title": "12 Market Place, Newark, NG24 1DU",
        "description": "Freehold shop let to a national tenant.",
        "price_pence": 30000000, "price_text": "Guide £300,000", "postcode": "NG241DU",
    }
    RAW_VAT = "VAT may be applicable, please refer to the legal pack."

    def run_flow(self, is_auction, ambiguous, rent=40000):
        lid = self.add_listing(dict(self.RAW, is_auction=is_auction))
        record_t3_result(self.db, self.run_id, dict(self.RAW, listing_id=lid,
                                                    is_auction=is_auction), "pass", {
            "passing_rent_pa": rent, "tenant_name": "Boots UK Ltd",
            "location_type": "market_town", "vat_elected": None,
            "vat_ambiguous": ambiguous, "vat_raw_text": self.RAW_VAT,
        })
        return lid, self.score_and_report({})

    def test_ambiguous_private_and_auction_go_to_manual_check(self):
        for is_auction in (False, True):
            with self.subTest(is_auction=is_auction):
                self.setUp()
                lid, (shortlist, report) = self.run_flow(is_auction, True)
                prop = shortlist[0]
                self.assertEqual(prop["recommendation"], "manual_check")
                self.assertIn(f"VAT position unclear: '{self.RAW_VAT}'", prop["headline"])
                self.assertIsNone(self.stored_vat_pass(lid))
                self.assertIn("VAT position unclear", report)

    def test_not_ambiguous_scores_pursue(self):
        _, (shortlist, _) = self.run_flow(False, False)
        self.assertEqual(shortlist[0]["recommendation"], "pursue")

    def test_ambiguous_does_not_rescue_low_score(self):
        record = dict(self.RAW, is_auction=0, latitude=52.98, passing_rent_pa=5000,
                      location_type="market_town", vat_elected=None,
                      vat_ambiguous=1, vat_raw_text=self.RAW_VAT,
                      residential_value_psf=None)
        record["wault_years"] = 0.5     # flag penalty
        record["is_listed"] = 1         # flag penalty
        scores = calculate_scores(record, criteria())
        self.assertEqual(scores["recommendation"], "pass")
        self.assertTrue(any("VAT position unclear" in r for r in scores["manual_check_reasons"]))

    def test_ambiguous_ignored_when_vat_known(self):
        record = dict(self.RAW, is_auction=0, latitude=52.98, passing_rent_pa=40000,
                      location_type="market_town", vat_elected=0, vat_ambiguous=1)
        scores = calculate_scores(record, criteria())
        self.assertEqual(scores["recommendation"], "pursue")


class ReportVatStrTogcTests(unittest.TestCase):

    def test_togc_shown_only_when_mentioned(self):
        self.assertEqual(_vat_str({"vat_elected": 1, "vat_raw_text": VAT_LINES}),
                         "Elected ⚠️ (TOGC expected)")
        self.assertEqual(_vat_str({"vat_elected": 1, "vat_raw_text": "VAT: Applicable"}),
                         "Elected ⚠️")


if __name__ == "__main__":
    unittest.main()
