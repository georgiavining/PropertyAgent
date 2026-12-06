"""
Tier 3 when the extraction model call fails (API or auth error, refusal, or a
reply with nothing usable): the listing ends as model_failed, code checks and
reject rules still apply, Tier 4 can only send it to manual check (or reject
it), a run where every call fails is stopped, and --skip-seen retries it.

The model is a fake, the network is blocked, and every test uses a fresh
temporary database: nothing is fetched or sent to the API.
"""

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from pipeline.extract import MODEL_FAILED, extract_listing
from pipeline.ingest import ingest_listings
from pipeline.llm import LLMRefusalError, LLMTruncatedError
from pipeline.report import write_report
from pipeline.score import calculate_scores
from pipeline.tiers import T3ModelCalls, manual_check_headline, record_t3_result
from utils.db import (
    complete_run, create_run, fail_run, get_run, get_shortlist, get_t3_passes,
    init_schema, insert_enriched, insert_raw_listing, insert_score,
    needs_t3_retry, set_t1_status, upsert_sources,
)
from tests.helpers import FakeLLM, block_network, llm_response

SOURCE = "rightmove_commercial"
CRITERIA = {"vat_elected_auction": "reject", "vat_elected_private": "manual_check"}


class AuthenticationError(Exception):
    """Same name as the Anthropic SDK's error; raised by the fake model."""


class FakeModel:
    """A model that raises `error` or returns `reply` on every call."""

    def __init__(self, reply: str = "", error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.calls = 0

    def extract(self, prompt: str, model: str) -> str:
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def auth_error():
    return FakeModel(error=AuthenticationError("invalid x-api-key"))


SHOP_TEXT = ("Freehold retail unit in a busy suburban parade. Let to a local "
             "tenant. Guide price £350,000.")


def card(description=SHOP_TEXT, **extra) -> dict:
    listing = {
        "listing_id": "t3", "url": "https://example.invalid/t3",
        "title": "Unit 1, Main Road, Beeston", "description": description,
        "brochure_url": None, "is_auction": 0,
    }
    listing.update(extra)
    return listing


def extract(llm, listing=None):
    return extract_listing(
        listing or card(), llm, "claude-haiku-4-5-20251001", "unused-brochures-dir",
        "test-agent", 0, listing_page_fetcher=None, criteria=CRITERIA,
    )


# ── Tier 3: each kind of failure ends as model_failed ────────────────────────

class ModelFailureStatusTests(unittest.TestCase):

    def setUp(self):
        block_network(self)

    def assert_failed(self, llm, reason_part):
        with self.assertLogs("pipeline.extract", level="ERROR") as logs:
            status, data = extract(llm)
        self.assertEqual(status, MODEL_FAILED)
        self.assertIn(reason_part, data["extraction_error"])
        self.assertIn("LLM extraction failed", data["t3_notes"])
        self.assertIn("Extraction model FAILED", "\n".join(logs.output))
        return data

    def test_auth_error(self):
        data = self.assert_failed(auth_error(), "model call failed: AuthenticationError")
        self.assertIn("invalid x-api-key", data["extraction_error"])

    def test_api_error(self):
        self.assert_failed(FakeModel(error=ConnectionError("API unreachable")),
                           "ConnectionError: API unreachable")

    def test_refusal(self):
        self.assert_failed(FakeModel(error=LLMRefusalError("claude-haiku", "cyber")),
                           "model declined")

    def test_empty_reply(self):
        self.assert_failed(FakeModel(reply="   "), "empty reply")

    def test_prose_reply(self):
        self.assert_failed(FakeModel(reply="Sorry, I can't read this brochure."),
                           "not valid JSON")

    def test_json_list_reply(self):
        self.assert_failed(FakeModel(reply='["freehold"]'), "not an object")

    def test_empty_object_reply(self):
        self.assert_failed(FakeModel(reply="{}"), "empty JSON object")

    def test_truncated_reply_with_no_fields(self):
        error = LLMTruncatedError("claude-haiku", 8000, '{"rent_rev', 8000)
        with self.assertLogs("pipeline.extract", level="ERROR"):
            status, data = extract(FakeModel(error=error))
        self.assertEqual(status, MODEL_FAILED)
        self.assertIn("truncated", data["extraction_error"])

    def test_truncated_reply_with_fields_still_passes(self):
        error = LLMTruncatedError("claude-haiku", 8000, '{"passing_rent_pa": 30000, "ten', 8000)
        with self.assertLogs("pipeline.extract", level="ERROR"):
            status, data = extract(FakeModel(error=error))
        self.assertEqual(status, "pass")
        self.assertEqual(data["passing_rent_pa"], 30000)
        self.assertNotIn("extraction_error", data)

    def test_good_reply_passes(self):
        status, data = extract(FakeLLM(llm_response(passing_rent_pa=30000,
                                                    location_type="suburban_parade")))
        self.assertEqual(status, "pass")
        self.assertNotIn("extraction_error", data)

    def test_no_text_never_calls_model(self):
        llm = auth_error()
        status, data = extract(llm, card(description="", title=""))
        self.assertEqual(status, "fail")
        self.assertEqual(llm.calls, 0)


# ── Tier 3: code checks and reject rules still apply ─────────────────────────

class CodeChecksStillApplyTests(unittest.TestCase):

    def setUp(self):
        block_network(self)

    def test_auction_detected_without_model(self):
        listing = card(SHOP_TEXT + " For sale by public auction on 12 March.")
        with self.assertLogs("pipeline.extract", level="ERROR"):
            status, data = extract(auth_error(), listing)
        self.assertEqual(status, MODEL_FAILED)
        self.assertTrue(data["is_auction"])

    def test_auction_with_vat_elected_is_rejected(self):
        listing = card(SHOP_TEXT + " For sale by public auction.\n"
                       "VAT: The property has been opted to tax.")
        with self.assertLogs("pipeline.extract", level="ERROR"):
            status, data = extract(auth_error(), listing)
        self.assertEqual(status, "fail")
        self.assertTrue(data["vat_elected"])
        self.assertIn("confirmed VAT elected", data["t3_notes"])
        self.assertIn("LLM extraction failed", data["t3_notes"])

    def test_private_treaty_vat_elected_noted_and_still_model_failed(self):
        listing = card(SHOP_TEXT + "\nVAT: The property has been opted to tax.")
        with self.assertLogs("pipeline.extract", level="ERROR"):
            status, data = extract(auth_error(), listing)
        self.assertEqual(status, MODEL_FAILED)
        self.assertTrue(data["vat_elected"])
        self.assertIn("VAT elected — manual check", data["t3_notes"])

    def test_keyword_fields_kept(self):
        with self.assertLogs("pipeline.extract", level="ERROR"):
            _, data = extract(auth_error())
        self.assertEqual(data["tenure_type"], "freehold")
        self.assertEqual(data["location_type"], "suburban_parade")


# ── Database helpers shared by the Tier 4 / report / retry tests ─────────────

def raw(ext="94990938", **over) -> dict:
    base = {
        "source_id": SOURCE, "external_id": ext,
        "url": f"https://example.invalid/{ext}", "title": f"Unit {ext}, Main Road",
        "description": "Shop", "price_pence": 35_000_000, "price_text": "£350,000",
        "postcode": "NG92AA", "is_auction": False,
    }
    base.update(over)
    return base


class TempDbTestCase(unittest.TestCase):

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.db = str(self.tmpdir / "test.db")
        init_schema(self.db)
        upsert_sources(self.db, [{"id": SOURCE, "name": "Rightmove Commercial"}])

    def to_tier3(self, run_id, raw_listing, t3_status, extracted=None, enriched=None):
        """Store a listing that passed Tiers 1–2 and ended Tier 3 with t3_status."""
        lid = insert_raw_listing(self.db, run_id, raw_listing)
        set_t1_status(self.db, lid, "pass")
        insert_enriched(self.db, run_id, lid, dict(
            {"latitude": 52.93, "longitude": -1.21, "t2_status": "pass"}, **(enriched or {})))
        data = dict({"extraction_model": "claude-haiku-4-5-20251001",
                     "tenure_type": "freehold", "location_type": "suburban_parade"},
                    **(extracted or {}))
        if t3_status == MODEL_FAILED:
            data.setdefault("extraction_error", "model call failed: AuthenticationError: invalid x-api-key")
        record_t3_result(self.db, run_id, dict(raw_listing, listing_id=lid), t3_status, data)
        return lid

    def tier4(self, run_id):
        """Tier 4 as run.py does it, without narratives (manual check gets none)."""
        results = {}
        for record in get_t3_passes(self.db, run_id):
            scores = calculate_scores(record, CRITERIA)
            if scores["recommendation"] == "manual_check":
                scores["headline"] = manual_check_headline(scores)
            insert_score(self.db, run_id, record["listing_id"], scores)
            results[record["listing_id"]] = scores
        return results


# ── Tier 4: a failed listing is manual check or rejected, never shortlisted ──

class ScoringTests(TempDbTestCase):

    def setUp(self):
        super().setUp()
        self.run_id = create_run(self.db)

    def test_failed_listing_reaches_tier4(self):
        lid = self.to_tier3(self.run_id, raw(), MODEL_FAILED)
        records = get_t3_passes(self.db, self.run_id)
        self.assertEqual([r["listing_id"] for r in records], [lid])
        self.assertIn("AuthenticationError", records[0]["extraction_error"])

    def test_strong_figures_still_manual_check(self):
        # 15% yield on purchase would score pursue if extraction had worked
        lid = self.to_tier3(self.run_id, raw(), MODEL_FAILED,
                            extracted={"passing_rent_pa": 40_000, "vat_elected": False},
                            enriched={"residential_value_psf": 400})
        scores = self.tier4(self.run_id)[lid]
        self.assertEqual(scores["recommendation"], "manual_check")
        self.assertEqual(scores["manual_check_reasons"][0],
                         "Tier 3 extraction failed (model call failed: "
                         "AuthenticationError: invalid x-api-key)")
        self.assertIn("Tier 3 extraction failed", scores["headline"])
        self.assertNotIn("narrative", scores)

    def test_weak_figures_still_manual_check(self):
        lid = self.to_tier3(self.run_id, raw(), MODEL_FAILED,
                            enriched={"is_listed": True, "listed_grade": "II"},
                            extracted={"holding_over": True})
        self.assertEqual(self.tier4(self.run_id)[lid]["recommendation"], "manual_check")

    def test_never_pursue_or_monitor(self):
        for i, rent in enumerate([None, 5_000, 25_000, 40_000, 90_000]):
            self.to_tier3(self.run_id, raw(f"E{i}"), MODEL_FAILED,
                          extracted={"passing_rent_pa": rent})
        recs = {s["recommendation"] for s in self.tier4(self.run_id).values()}
        self.assertEqual(recs, {"manual_check"})

    def test_geography_hard_fail_rejects(self):
        lid = self.to_tier3(self.run_id, raw(), MODEL_FAILED, enriched={"latitude": 54.0})
        scores = self.tier4(self.run_id)[lid]
        self.assertEqual(scores["recommendation"], "pass")
        self.assertEqual(scores["t4_status"], "failed_hard_check")

    def test_residential_value_hard_fail_rejects(self):
        lid = self.to_tier3(self.run_id, raw(), MODEL_FAILED,
                            enriched={"residential_value_psf": 150})
        self.assertEqual(self.tier4(self.run_id)[lid]["recommendation"], "pass")

    def test_auction_vat_keyword_from_tier2_rejects(self):
        # Tier 4 rescans the listing text for election wording
        lid = self.to_tier3(self.run_id, raw(is_auction=True, description="Shop. Opted to tax."),
                            MODEL_FAILED, enriched={"vat_keyword_flag": "elected"})
        scores = self.tier4(self.run_id)[lid]
        self.assertEqual(scores["recommendation"], "pass")
        self.assertIs(scores["vat_pass"], False)

    def test_not_counted_as_tier3_pass_or_shortlisted(self):
        self.to_tier3(self.run_id, raw(), MODEL_FAILED, extracted={"passing_rent_pa": 40_000})
        self.tier4(self.run_id)
        complete_run(self.db, self.run_id, listings_new=1)
        run = get_run(self.db, self.run_id)
        self.assertEqual(run["listings_t3_pass"], 0)
        self.assertEqual(run["listings_shortlisted"], 0)


# ── Report ────────────────────────────────────────────────────────────────────

class ReportTests(TempDbTestCase):

    def setUp(self):
        super().setUp()
        self.run_id = create_run(self.db)

    def report(self, stats):
        self.tier4(self.run_id)
        shortlist = get_shortlist(self.db, self.run_id)
        path = write_report(shortlist, self.run_id, stats, str(self.tmpdir / "reports"))
        return shortlist, path.read_text(encoding="utf-8")

    def test_failure_reason_and_summary_shown(self):
        self.to_tier3(self.run_id, raw(), MODEL_FAILED, extracted={"passing_rent_pa": 40_000})
        shortlist, text = self.report({"extractions_failed": 1})
        self.assertEqual(shortlist[0]["recommendation"], "manual_check")
        self.assertIn("MANUAL_CHECK (unassessed)", text)
        self.assertIn("Extraction model call failed** (model call failed: "
                      "AuthenticationError: invalid x-api-key)", text)
        self.assertIn("Tier 3 model call failed (sent to manual check) | 1 |", text)
        self.assertIn("Extraction model call failed for 1 property", text)

    def test_report_only_counts_from_shortlist(self):
        self.to_tier3(self.run_id, raw(), MODEL_FAILED)
        _, text = self.report({})   # --report-only: stats from the runs table
        self.assertIn("Tier 3 model call failed (sent to manual check) | 1 |", text)

    def test_successful_extraction_not_flagged(self):
        self.to_tier3(self.run_id, raw(), "pass", extracted={"passing_rent_pa": 40_000})
        _, text = self.report({"extractions_failed": 0})
        self.assertNotIn("Extraction model call failed", text)
        self.assertNotIn("Tier 3 model call failed", text)


# ── A run where every model call fails ───────────────────────────────────────

class AllCallsFailedTests(unittest.TestCase):

    def test_all_failed_raises_with_first_error(self):
        calls = T3ModelCalls()
        calls.add({"extraction_model": "m", "extraction_error": "model call failed: AuthenticationError: bad key"})
        calls.add({"extraction_model": "m", "extraction_error": "model call failed: other"})
        with self.assertRaises(RuntimeError) as ctx:
            calls.raise_if_all_failed()
        message = str(ctx.exception)
        self.assertIn("all 2 extraction model call(s) failed", message)
        self.assertIn("AuthenticationError: bad key", message)
        self.assertIn("ANTHROPIC_API_KEY", message)

    def test_one_success_does_not_raise(self):
        calls = T3ModelCalls()
        calls.add({"extraction_model": "m", "extraction_error": "model call failed: x"})
        calls.add({"extraction_model": "m"})
        calls.raise_if_all_failed()
        self.assertEqual((calls.calls, calls.failures), (2, 1))

    def test_no_calls_does_not_raise(self):
        calls = T3ModelCalls()
        calls.add({"t3_notes": "No text available for extraction"})   # never reached the model
        calls.raise_if_all_failed()
        self.assertEqual(calls.calls, 0)


# ── --skip-seen retries listings whose latest extraction model call failed ───

class RetryTests(TempDbTestCase):

    def ingest(self, run_id, listings, skip_seen=True):
        return ingest_listings(self.db, run_id, SOURCE, listings, skip_seen)

    def queued_ids(self, run_id):
        conn = sqlite3.connect(self.db)
        try:
            return sorted(r[0] for r in conn.execute(
                "SELECT external_id FROM raw_listings WHERE run_id = ?", (run_id,)))
        finally:
            conn.close()

    def test_model_failed_listing_is_retried(self):
        run1 = create_run(self.db)
        self.to_tier3(run1, raw("A"), MODEL_FAILED)
        complete_run(self.db, run1)

        run2 = create_run(self.db)
        result = self.ingest(run2, [raw("A")])
        self.assertEqual((result.queued, result.retried, result.new, result.skipped_seen),
                         (1, 1, 0, 0))
        self.assertEqual(self.queued_ids(run2), ["A"])

    def test_other_seen_listings_still_skipped(self):
        run1 = create_run(self.db)
        self.to_tier3(run1, raw("PASS"), "pass")
        self.to_tier3(run1, raw("FAIL"), "fail")          # e.g. auction VAT rejected
        insert_raw_listing(self.db, run1, raw("T1"))        # never reached Tier 3
        complete_run(self.db, run1)

        run2 = create_run(self.db)
        result = self.ingest(run2, [raw("PASS"), raw("FAIL"), raw("T1"), raw("NEW")])
        self.assertEqual(self.queued_ids(run2), ["NEW"])
        self.assertEqual((result.skipped_seen, result.retried, result.new), (3, 0, 1))

    def test_skipped_again_once_extraction_succeeds(self):
        run1 = create_run(self.db)
        self.to_tier3(run1, raw("A"), MODEL_FAILED)
        run2 = create_run(self.db)
        self.ingest(run2, [raw("A")])
        self.to_tier3_existing(run2, "A", "pass")

        run3 = create_run(self.db)
        result = self.ingest(run3, [raw("A")])
        self.assertEqual((result.queued, result.skipped_seen), (0, 1))

    def test_still_retried_after_dry_run(self):
        # A dry run stops before Tier 3: the latest Tier 3 result is still the failure
        run1 = create_run(self.db)
        self.to_tier3(run1, raw("A"), MODEL_FAILED)
        dry = create_run(self.db)
        self.ingest(dry, [raw("A")])
        complete_run(self.db, dry, notes="dry-run")

        self.assertTrue(needs_t3_retry(self.db, SOURCE, "A"))
        run3 = create_run(self.db)
        self.assertEqual(self.ingest(run3, [raw("A")]).retried, 1)

    def test_retried_after_run_where_every_call_failed(self):
        # Run 1 as run.py does it: every Tier 3 call fails, so the run is failed
        block_network(self)
        run1 = create_run(self.db)
        llm = auth_error()
        calls = T3ModelCalls()
        for ext in ("A", "B"):
            listing = raw(ext, description=SHOP_TEXT)
            lid = insert_raw_listing(self.db, run1, listing)
            set_t1_status(self.db, lid, "pass")
            insert_enriched(self.db, run1, lid, {"latitude": 52.93, "t2_status": "pass"})
            with self.assertLogs("pipeline.extract", level="ERROR"):
                status, data = extract(llm, dict(listing, listing_id=lid, brochure_url=None))
            record_t3_result(self.db, run1, dict(listing, listing_id=lid), status, data)
            calls.add(data)
        with self.assertRaises(RuntimeError) as ctx:
            calls.raise_if_all_failed()
        fail_run(self.db, run1, str(ctx.exception))
        run = get_run(self.db, run1)
        self.assertEqual(run["status"], "failed")
        self.assertIn("all 2 extraction model call(s) failed", run["notes"])

        # Run 2 with default --skip-seen: both are processed again, C is skipped
        run_c = create_run(self.db)
        self.to_tier3(run_c, raw("C"), "pass")
        run2 = create_run(self.db)
        result = self.ingest(run2, [raw("A"), raw("B"), raw("C")])
        self.assertEqual(self.queued_ids(run2), ["A", "B"])
        self.assertEqual((result.retried, result.skipped_seen), (2, 1))

    def to_tier3_existing(self, run_id, ext, t3_status):
        """Record a Tier 3 result for a listing already ingested into run_id."""
        conn = sqlite3.connect(self.db)
        try:
            lid = conn.execute("SELECT listing_id FROM raw_listings WHERE run_id = ? "
                               "AND external_id = ?", (run_id, ext)).fetchone()[0]
        finally:
            conn.close()
        insert_enriched(self.db, run_id, lid, {"latitude": 52.93, "t2_status": "pass"})
        record_t3_result(self.db, run_id, raw(ext, listing_id=lid), t3_status,
                         {"extraction_model": "m"})


if __name__ == "__main__":
    unittest.main()
