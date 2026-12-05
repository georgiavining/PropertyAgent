"""
Configurable VAT rules (vat_elected_auction / vat_elected_private) across
Tier 2 (keyword scan), Tier 3 (extraction), Tier 4 (scoring) and the report.
No network, no Anthropic API: lookups are patched and the LLM is a fake.
"""

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from pipeline.enrich import enrich_listing
from pipeline.extract import extract_listing
from pipeline.report import write_report, _vat_str
from pipeline.score import calculate_scores
from pipeline.tiers import manual_check_headline, record_t3_result
from utils.config import criteria_dict, load_config
from utils.db import (
    create_run, get_shortlist, get_t3_passes, init_schema, insert_enriched,
    insert_raw_listing, insert_score, upsert_sources,
)
from utils.vat import (
    as_tristate, validate_vat_rules, vat_action, vat_keyword_scan,
)
from tests.helpers import (
    FakeLLM, block_network, fixture_text, listing_from_card, llm_response,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CRITERIA = {
    "min_yield_on_purchase": 0.09, "wault_flag_years": 2.0,
    "max_latitude": 53.23, "min_residential_value_psf": 280,
    "vat_elected_auction": "reject", "vat_elected_private": "manual_check",
}


def criteria(**rules):
    return dict(DEFAULT_CRITERIA, **rules)


# ── Config ────────────────────────────────────────────────────────────────────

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

    def test_defaults_when_missing(self):
        self.raw["search_criteria"].pop("vat_elected_auction", None)
        self.raw["search_criteria"].pop("vat_elected_private", None)
        sc = self.load().search_criteria
        self.assertEqual(sc.vat_elected_auction, "reject")
        self.assertEqual(sc.vat_elected_private, "manual_check")

    def test_values_read(self):
        self.raw["search_criteria"]["vat_elected_auction"] = "allow"
        self.raw["search_criteria"]["vat_elected_private"] = "reject"
        sc = self.load().search_criteria
        self.assertEqual((sc.vat_elected_auction, sc.vat_elected_private), ("allow", "reject"))

    def test_invalid_value_rejected_on_load(self):
        self.raw["search_criteria"]["vat_elected_private"] = "manual"
        with self.assertRaises(ValueError) as cm:
            self.load()
        self.assertIn("vat_elected_private", str(cm.exception))
        self.assertIn("'manual'", str(cm.exception))

    def test_criteria_dict_carries_rules(self):
        self.raw["search_criteria"]["vat_elected_auction"] = "manual_check"
        d = criteria_dict(self.load().search_criteria)
        self.assertEqual(d["vat_elected_auction"], "manual_check")
        self.assertEqual(d["vat_elected_private"], "manual_check")

    def test_validate_plain_dict(self):
        validate_vat_rules({"vat_elected_auction": "allow"})
        validate_vat_rules({})
        with self.assertRaises(ValueError):
            validate_vat_rules({"vat_elected_auction": "Reject"})


# ── Rule lookup ───────────────────────────────────────────────────────────────

class VatActionTests(unittest.TestCase):

    def test_every_combination(self):
        for auction_rule in ("reject", "manual_check", "allow"):
            for private_rule in ("reject", "manual_check", "allow"):
                c = criteria(vat_elected_auction=auction_rule, vat_elected_private=private_rule)
                for is_auction, expected in ((True, auction_rule), (False, private_rule)):
                    for elected in (True, 1):
                        with self.subTest(c=c, is_auction=is_auction, elected=elected):
                            self.assertEqual(vat_action(c, is_auction, elected), expected)
                    for elected in (False, 0, None):
                        with self.subTest(c=c, is_auction=is_auction, elected=elected):
                            self.assertIsNone(vat_action(c, is_auction, elected))

    def test_defaults_when_keys_missing(self):
        self.assertEqual(vat_action({}, True, True), "reject")
        self.assertEqual(vat_action({}, False, True), "manual_check")
        self.assertEqual(vat_action(None, False, 1), "manual_check")

    def test_as_tristate(self):
        self.assertEqual([as_tristate(v) for v in (1, 0, None, True, False)],
                         [True, False, None, True, False])


# ── Tier 2 keyword scan ───────────────────────────────────────────────────────

class KeywordScanTests(unittest.TestCase):

    def test_negated_phrases_are_not_elected(self):
        # Before the fix both matched the elected keyword inside them.
        self.assertEqual(vat_keyword_scan("not subject to vat"), ("clear", "not subject to vat"))
        self.assertEqual(vat_keyword_scan("no option to tax"), ("clear", "no option to tax"))
        self.assertEqual(vat_keyword_scan("the property is not opted to tax")[0], "unknown")

    def test_elected_phrases_still_match(self):
        for text, kw in [("price plus vat", "plus vat"),
                         ("the property is subject to vat", "subject to vat"),
                         ("seller has opted to tax", "opted to tax")]:
            with self.subTest(text=text):
                self.assertEqual(vat_keyword_scan(text), ("elected", kw))

    def test_negated_and_elected_together_is_elected(self):
        text = "rent not subject to vat. price plus vat"
        self.assertEqual(vat_keyword_scan(text), ("elected", "plus vat"))


LOOKUPS = {
    "pipeline.enrich._lookup_postcode":
        {"latitude": 52.95, "longitude": -1.15, "region": "East Midlands", "rural_urban": None},
    "pipeline.enrich._check_listed_building": {"is_listed": False},
    "pipeline.enrich._get_epc_data": {},
    "pipeline.enrich._get_residential_value": {"residential_value_psf": None},
}


def patch_lookups(test_case):
    for target, value in LOOKUPS.items():
        p = mock.patch(target, return_value=value)
        p.start()
        test_case.addCleanup(p.stop)
    p = mock.patch("pipeline.enrich.requests.get",
                   side_effect=AssertionError("network call in test"))
    p.start()
    test_case.addCleanup(p.stop)


class Tier2Tests(unittest.TestCase):

    def setUp(self):
        patch_lookups(self)

    def listing(self, description, is_auction=1):
        return {"listing_id": "t2", "title": "Unit 1, High Street, Newark, NG24 1AA",
                "description": description, "postcode": "NG241AA", "address": "",
                "is_auction": is_auction}

    def test_auction_keyword_reject(self):
        status, data = enrich_listing(self.listing("Guide £250,000 plus VAT"),
                                      criteria(vat_elected_auction="reject"))
        self.assertEqual(status, "fail")
        self.assertIn("'plus vat'", data["t2_notes"])

    def test_auction_keyword_manual_check_passes_with_note(self):
        status, data = enrich_listing(self.listing("Guide £250,000 plus VAT"),
                                      criteria(vat_elected_auction="manual_check"))
        self.assertEqual(status, "pass")
        self.assertEqual(data["vat_keyword_flag"], "elected")
        self.assertIn("VAT election keyword 'plus vat'", data["t2_notes"])

    def test_negated_keyword_does_not_reject_auction(self):
        status, data = enrich_listing(self.listing("The sale is not subject to VAT."),
                                      criteria(vat_elected_auction="reject"))
        self.assertEqual(status, "pass")
        self.assertEqual(data["vat_keyword_flag"], "clear")

    def test_private_keyword_ignored_at_t2(self):
        status, _ = enrich_listing(self.listing("plus VAT", is_auction=0),
                                   criteria(vat_elected_private="reject"))
        self.assertEqual(status, "pass")


# ── Tier 3 ────────────────────────────────────────────────────────────────────

ELDON_URL = "https://www.rightmove.co.uk/properties/94990938"
ELDON_TITLE = "Eldon Chambers, 2-3 Wheeler Gate, Nottingham, NG1 2NS"


class Tier3Tests(unittest.TestCase):

    def setUp(self):
        block_network(self)

    def run_t3(self, is_auction, rules, page=None):
        listing = listing_from_card(fixture_text("eldon_chambers_card.txt"),
                                    ELDON_URL, ELDON_TITLE, is_auction=is_auction)
        llm = FakeLLM(llm_response(vat_elected=True))
        fetcher = (lambda url: page) if page else None
        return extract_listing(listing, llm, "fake-model", "unused", "test-agent",
                               request_delay=0, listing_page_fetcher=fetcher,
                               criteria=criteria(**rules))

    def test_outcomes_for_each_setting(self):
        for is_auction, key in ((1, "vat_elected_auction"), (0, "vat_elected_private")):
            for rule, expected in (("reject", "fail"), ("manual_check", "pass"), ("allow", "pass")):
                with self.subTest(is_auction=is_auction, rule=rule):
                    status, data = self.run_t3(is_auction, {key: rule})
                    self.assertEqual(status, expected)
                    notes = data.get("t3_notes") or ""
                    if rule == "manual_check":
                        self.assertIn("VAT elected — manual check", notes)
                    if rule == "allow":
                        self.assertNotIn("VAT elected", notes)

    def test_default_criteria_when_none_passed(self):
        listing = listing_from_card(fixture_text("eldon_chambers_card.txt"),
                                    ELDON_URL, ELDON_TITLE, is_auction=0)
        status, _ = extract_listing(listing, FakeLLM(llm_response(vat_elected=True)),
                                    "fake-model", "unused", "test-agent", request_delay=0)
        self.assertEqual(status, "pass")   # private default is manual_check


# ── Temp-database flow: T2/T3 records → T4 → shortlist → report ──────────────

class DbFlowCase(unittest.TestCase):

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.db = str(self.tmpdir / "test.db")
        init_schema(self.db)
        upsert_sources(self.db, [{"id": "rightmove_commercial", "name": "Rightmove Commercial"}])
        self.run_id = create_run(self.db)

    def add_listing(self, raw, enriched=None):
        lid = insert_raw_listing(self.db, self.run_id, dict({
            "source_id": "rightmove_commercial", "is_auction": False,
        }, **raw))
        self.assertIsNotNone(lid)
        insert_enriched(self.db, self.run_id, lid, dict({
            "latitude": 52.98, "longitude": -1.19, "t2_status": "pass",
        }, **(enriched or {})))
        return lid

    def score_and_report(self, rules):
        """T4 and report exactly as run.py does, reading back from the DB."""
        c = criteria(**rules)
        for record in get_t3_passes(self.db, self.run_id):
            scores = calculate_scores(record, c)
            if scores["recommendation"] == "manual_check":
                scores["headline"] = manual_check_headline(scores)
            insert_score(self.db, self.run_id, record["listing_id"], scores)
        shortlist = get_shortlist(self.db, self.run_id)
        path = write_report(shortlist, self.run_id, {}, str(self.tmpdir / "reports"))
        return shortlist, path.read_text(encoding="utf-8")

    def stored_vat_pass(self, lid):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute("SELECT vat_pass FROM scores WHERE listing_id = ?",
                                (lid,)).fetchone()[0]
        finally:
            conn.close()


class PrivateTreatyVatDbTests(DbFlowCase):
    """Listing 89793087: private treaty, model says VAT elected."""

    RAW = {
        "external_id": "89793087",
        "url": "https://www.rightmove.co.uk/properties/89793087",
        "title": "Unit 2 Commodore Court, Nuthall Road, Nottingham, Nottinghamshire, NG8 5DQ",
        "description": "Prominent, modern roadside retail unit extending to 3,015 sq. ft.",
        "price_pence": 35000000, "price_text": "Guide Price £350,000",
        "postcode": "NG85DQ",
    }
    EXTRACTED = {
        "passing_rent_pa": None, "tenure_type": "long_leasehold",
        "location_type": "suburban_parade", "vat_elected": True,
        "vat_raw_text": "We are advised that VAT is payable.", "t3_status": "pass",
    }

    def setUp(self):
        super().setUp()
        self.lid = self.add_listing(self.RAW)
        record_t3_result(self.db, self.run_id, dict(self.RAW, listing_id=self.lid, is_auction=0),
                         "pass", dict(self.EXTRACTED))

    def test_vat_elected_read_back_as_integer(self):
        # The original bug: DB gives 1, not True.
        record = get_t3_passes(self.db, self.run_id)[0]
        self.assertEqual(record["vat_elected"], 1)
        self.assertIsNot(record["vat_elected"], True)

    def test_manual_check_not_hard_fail(self):
        shortlist, report = self.score_and_report({})
        self.assertEqual(len(shortlist), 1)
        prop = shortlist[0]
        self.assertEqual(prop["recommendation"], "manual_check")
        self.assertIn("VAT elected (private treaty)", prop["headline"])
        self.assertIsNone(self.stored_vat_pass(self.lid))   # NULL, not 0
        self.assertIn("VAT elected** — confirm VAT treatment", report)
        self.assertIn("| VAT | Elected ⚠️ |", report)
        self.assertNotIn("VAT status unconfirmed", report)

    def test_private_reject_hard_fails(self):
        shortlist, _ = self.score_and_report({"vat_elected_private": "reject"})
        self.assertEqual(shortlist, [])
        self.assertEqual(self.stored_vat_pass(self.lid), 0)

    def test_private_allow_stores_vat_pass_true(self):
        self.score_and_report({"vat_elected_private": "allow"})
        self.assertEqual(self.stored_vat_pass(self.lid), 1)


class AuctionKeywordDbTests(DbFlowCase):
    """
    Point 2: auction with a T2 VAT keyword under manual_check, where the model
    then says VAT is not elected / unknown. Otherwise it would score 'pursue'.
    """

    RAW = {
        "external_id": "555", "url": "https://www.rightmove.co.uk/properties/555",
        "title": "12 Market Place, Newark, NG24 1DU",
        "description": "Freehold shop let to a national tenant. Guide £300,000 plus VAT.",
        "price_pence": 30000000, "price_text": "Guide £300,000",
        "postcode": "NG241DU", "is_auction": True,
    }

    def setUp(self):
        super().setUp()
        patch_lookups(self)

    def run_flow(self, model_vat, rules):
        _, t2 = enrich_listing(dict(self.RAW, listing_id="x"), criteria(**rules))
        lid = self.add_listing(self.RAW, t2)
        record_t3_result(self.db, self.run_id, dict(self.RAW, listing_id=lid), "pass", {
            "passing_rent_pa": 40000, "tenant_name": "Boots UK Ltd",
            "location_type": "market_town", "vat_elected": model_vat,
        })
        return lid, self.score_and_report(rules)

    def test_would_otherwise_be_pursue(self):
        # Same listing without the keyword scores pursue: the check below matters.
        self.RAW = dict(self.RAW, description="Freehold shop let to a national tenant.")
        _, (shortlist, _) = self.run_flow(None, {"vat_elected_auction": "manual_check"})
        self.assertEqual(shortlist[0]["recommendation"], "pursue")

    def test_keyword_forces_manual_check_when_model_says_no_or_unknown(self):
        for model_vat in (False, None):
            with self.subTest(model_vat=model_vat):
                self.setUp()
                lid, (shortlist, report) = self.run_flow(
                    model_vat, {"vat_elected_auction": "manual_check"})
                prop = shortlist[0]
                self.assertEqual(prop["recommendation"], "manual_check")
                self.assertIn("VAT keyword 'plus vat' in auction listing text", prop["headline"])
                self.assertIsNone(self.stored_vat_pass(lid))
                self.assertIn("VAT election wording in listing text", report)

    def test_keyword_allow_scores_normally(self):
        _, (shortlist, report) = self.run_flow(None, {"vat_elected_auction": "allow"})
        self.assertEqual(shortlist[0]["recommendation"], "pursue")


class AuctionFromPageTextTests(DbFlowCase):
    """
    Point 4: the listing is only identified as an auction from its listing
    page text. T3 and T4 must apply the auction rule, not the private one.
    """

    def setUp(self):
        super().setUp()
        block_network(self)
        self.card = fixture_text("eldon_chambers_card.txt")
        self.page = fixture_text("eldon_chambers_listing_page.html")
        self.lid = self.add_listing({
            "external_id": "94990938", "url": ELDON_URL, "title": ELDON_TITLE,
            "description": self.card, "price_pence": 20000000,
            "price_text": "Guide price £200,000", "postcode": "NG12NS",
        })

    def run_t3(self, rules):
        listing = listing_from_card(self.card, ELDON_URL, ELDON_TITLE,
                                    listing_id=self.lid, is_auction=0)
        status, data = extract_listing(
            listing, FakeLLM(llm_response(vat_elected=True)), "fake-model", "unused",
            "test-agent", request_delay=0, listing_page_fetcher=lambda url: self.page,
            criteria=criteria(**rules))
        return listing, status, data

    def test_t3_applies_auction_rule(self):
        # Private rule would be manual_check (pass); auction rule rejects.
        _, status, data = self.run_t3({"vat_elected_auction": "reject",
                                       "vat_elected_private": "manual_check"})
        self.assertTrue(data["is_auction"])
        self.assertEqual(status, "fail")
        self.assertIn("Auction property confirmed VAT elected", data["t3_notes"])

    def test_t4_applies_auction_rule(self):
        # Private rule would be allow (vat_pass True, no VAT reason).
        rules = {"vat_elected_auction": "manual_check", "vat_elected_private": "allow"}
        listing, status, data = self.run_t3(rules)
        self.assertEqual(status, "pass")
        record_t3_result(self.db, self.run_id, listing, status, data)

        record = get_t3_passes(self.db, self.run_id)[0]
        self.assertEqual(record["is_auction"], 1)
        shortlist, report = self.score_and_report(rules)
        prop = shortlist[0]
        self.assertEqual(prop["recommendation"], "manual_check")
        self.assertIn("VAT elected (auction)", prop["headline"])
        self.assertIsNone(self.stored_vat_pass(self.lid))
        self.assertIn("rightmove_commercial (auction)", report)


# ── Report helpers ────────────────────────────────────────────────────────────

class ReportVatStrTests(unittest.TestCase):

    def test_database_values(self):
        self.assertEqual(_vat_str({"vat_elected": 1}), "Elected ⚠️")
        self.assertEqual(_vat_str({"vat_elected": 0}), "Not elected ✓")
        self.assertEqual(_vat_str({"vat_elected": None}), "Not confirmed")


if __name__ == "__main__":
    unittest.main()
