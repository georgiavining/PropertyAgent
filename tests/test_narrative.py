"""
Truncated and failed model replies: the LLM client's stop_reason checks,
Tier 4 narrative failures, results-page and brochure extraction, and what the
report shows when a narrative fails.
No network, no Anthropic API: the Anthropic client is replaced by a fake that
returns canned responses.
"""

import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from connectors.extractor import SharedLLMExtractor
from pipeline.extract import _llm_extract
from pipeline.llm import LLMClient, LLMRefusalError, LLMTruncatedError
from pipeline.report import write_report
from pipeline.score import NARRATIVE_FAILED, calculate_scores, generate_narrative
from pipeline.tiers import apply_narrative, record_t3_result
from utils.db import (
    create_run, get_shortlist, get_t3_passes, init_schema, insert_enriched,
    insert_raw_listing, insert_score, upsert_sources,
)

CRITERIA = {
    "min_yield_on_purchase": 0.09, "wault_flag_years": 2.0,
    "max_latitude": 53.23, "min_residential_value_psf": 280,
    "vat_elected_auction": "reject", "vat_elected_private": "manual_check",
}

NARRATIVE = {
    "recommendation": "monitor",
    "headline": "Well-let parade shop at a strong yield.",
    "opportunity_summary": "Freehold shop let to a regional retailer.",
    "key_risks": ["Short unexpired term"],
    "uplift_angles": ["Re-gear the lease"],
    "dd_flags": ["Check the service charge"],
    "narrative": "A secondary parade investment. " * 120,   # long final field
}


def cut_off_narrative() -> str:
    """A narrative reply cut off inside the "narrative" string, ~3,700 chars,
    as in run 2cc49db1."""
    full = json.dumps(NARRATIVE, indent=2)
    text = full[:3700]
    assert text.rstrip().endswith('"') is False   # really cut mid-string
    return text


# ── Fake Anthropic client ─────────────────────────────────────────────────────

def text_block(text):
    return SimpleNamespace(type="text", text=text)


def fake_message(text, stop_reason="end_turn", output_tokens=100, blocks=None,
                 stop_details=None):
    return SimpleNamespace(
        content=blocks if blocks is not None else [text_block(text)],
        stop_reason=stop_reason,
        stop_details=stop_details,
        usage=SimpleNamespace(input_tokens=900, output_tokens=output_tokens),
    )


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def llm_client_returning(response) -> tuple[LLMClient, FakeMessages]:
    """A real LLMClient whose Anthropic client is a fake: no network."""
    config = SimpleNamespace(llm=SimpleNamespace(classification_endpoint="http://localhost:1/v1"))
    client = LLMClient(config)
    messages = FakeMessages(response)
    client._anthropic = SimpleNamespace(messages=messages)
    client._local = None   # any local call would fail loudly
    return client, messages


class FakeLocal:
    """Ollama's OpenAI-compatible client, returning one canned completion."""

    def __init__(self, text, finish_reason):
        choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish_reason)
        response = SimpleNamespace(choices=[choice], usage=SimpleNamespace(completion_tokens=200))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response))


# ── LLM client ────────────────────────────────────────────────────────────────

class StopReasonTests(unittest.TestCase):

    def test_max_tokens_raises_truncated(self):
        partial = cut_off_narrative()
        client, _ = llm_client_returning(fake_message(partial, "max_tokens", output_tokens=1200))
        with self.assertRaises(LLMTruncatedError) as cm:
            client.reason("prompt", model="claude-sonnet-4-6", max_tokens=1200)
        err = cm.exception
        self.assertEqual((err.model, err.max_tokens, err.output_tokens),
                         ("claude-sonnet-4-6", 1200, 1200))
        self.assertEqual(err.partial_text, partial)
        self.assertIn("max_tokens=1200", str(err))

    def test_end_turn_returns_text(self):
        client, _ = llm_client_returning(fake_message('{"a": 1}'))
        self.assertEqual(client.reason("p", model="claude-sonnet-4-6"), '{"a": 1}')

    def test_refusal_raises(self):
        client, _ = llm_client_returning(fake_message(
            "", "refusal", stop_details=SimpleNamespace(category="cyber")))
        with self.assertRaises(LLMRefusalError) as cm:
            client.reason("p", model="claude-sonnet-4-6")
        self.assertEqual(cm.exception.category, "cyber")

    def test_text_joined_from_text_blocks_only(self):
        blocks = [SimpleNamespace(type="thinking", thinking="..."),
                  text_block('{"a": '), text_block("1}")]
        client, _ = llm_client_returning(fake_message(None, blocks=blocks))
        self.assertEqual(client.reason("p", model="claude-sonnet-4-6"), '{"a": 1}')

    def test_extract_truncation_raises_too(self):
        client, _ = llm_client_returning(fake_message("[{", "max_tokens"))
        with self.assertRaises(LLMTruncatedError):
            client.extract("p", model="claude-haiku-4-5-20251001")

    def test_local_length_raises_truncated(self):
        client, _ = llm_client_returning(None)
        client._local = FakeLocal('{"a": "b', "length")
        with self.assertRaises(LLMTruncatedError) as cm:
            client.reason("p", model="local:qwen2.5:7b", max_tokens=200)
        self.assertEqual(cm.exception.model, "local:qwen2.5:7b")

    def test_local_stop_returns_text(self):
        client, _ = llm_client_returning(None)
        client._local = FakeLocal('{"a": 1}', "stop")
        self.assertEqual(client.reason("p", model="local:qwen2.5:7b"), '{"a": 1}')


# ── Tier 4 narrative ──────────────────────────────────────────────────────────

RECORD = {
    "listing_id": "5ce0fd25-5f7", "address": "Derby Road, Nottingham",
    "price_pence": 39000000, "passing_rent_pa": 37420,
    "location_type": "suburban_parade", "latitude": 52.95, "is_auction": 0,
}


def narrate(response, record=RECORD, max_tokens=4000, escalate_on=()):
    client, messages = llm_client_returning(response)
    scores = calculate_scores(record, CRITERIA)
    result = generate_narrative(record, scores, client, "claude-sonnet-4-6",
                                "claude-opus-4-6", list(escalate_on), max_tokens=max_tokens)
    return scores, result, messages


class NarrativeTests(unittest.TestCase):

    def test_truncated_reply_logged_and_marked_failed(self):
        with self.assertLogs("pipeline.score", level="ERROR") as logs:
            scores, result, _ = narrate(fake_message(cut_off_narrative(), "max_tokens", 4000))
        log = "\n".join(logs.output)
        self.assertIn("[5ce0fd25-5f7] Narrative TRUNCATED", log)
        self.assertIn("max_tokens=4000", log)
        self.assertIn("narrative_max_tokens", log)
        self.assertEqual(result["t4_status"], NARRATIVE_FAILED)
        self.assertIn("truncated at token limit", result["headline"])
        self.assertEqual(result["recommendation"], scores["recommendation"])
        self.assertEqual(result["dd_flags"], [])

    def test_invalid_json_on_complete_reply_logged_separately(self):
        with self.assertLogs("pipeline.score", level="ERROR") as logs:
            _, result, _ = narrate(fake_message(cut_off_narrative(), "end_turn"))
        log = "\n".join(logs.output)
        self.assertIn("Narrative INVALID JSON", log)
        self.assertNotIn("TRUNCATED", log)
        self.assertEqual(result["t4_status"], NARRATIVE_FAILED)
        self.assertIn("invalid JSON", result["headline"])

    def test_api_error_marked_failed(self):
        class Boom:
            def reason(self, *a, **kw):
                raise ConnectionError("network down")
        scores = calculate_scores(RECORD, CRITERIA)
        with self.assertLogs("pipeline.score", level="ERROR") as logs:
            result = generate_narrative(RECORD, scores, Boom(), "claude-sonnet-4-6",
                                        "claude-opus-4-6", [])
        self.assertIn("API call FAILED", "\n".join(logs.output))
        self.assertEqual(result["t4_status"], NARRATIVE_FAILED)

    def test_valid_reply_parsed(self):
        _, result, messages = narrate(fake_message(json.dumps(NARRATIVE)))
        self.assertNotIn("t4_status", result)
        self.assertEqual(result["headline"], NARRATIVE["headline"])
        self.assertEqual(result["narrative_model"], "claude-sonnet-4-6")
        self.assertEqual(messages.calls[0]["max_tokens"], 4000)

    def test_configured_max_tokens_reaches_escalation_model(self):
        record = dict(RECORD, listed_grade="II*")
        _, result, messages = narrate(fake_message(json.dumps(NARRATIVE)), record=record,
                                      max_tokens=3500, escalate_on=["listed_grade_II_star"])
        self.assertEqual(messages.calls[0]["model"], "claude-opus-4-6")
        self.assertEqual(messages.calls[0]["max_tokens"], 3500)
        self.assertEqual(result["narrative_model"], "claude-opus-4-6")

    def test_apply_narrative_keeps_score_recommendation(self):
        scores = {"recommendation": "pursue", "t4_status": "scored"}
        apply_narrative(scores, {"recommendation": "pass", "t4_status": NARRATIVE_FAILED,
                                 "headline": "x"})
        self.assertEqual(scores["recommendation"], "pursue")
        self.assertEqual(scores["t4_status"], NARRATIVE_FAILED)
        # A failed narrative's recommendation is the score's own: not stored
        self.assertIsNone(scores["narrative_recommendation"])

    def test_apply_narrative_stores_model_view(self):
        scores = {"recommendation": "pursue", "t4_status": "scored"}
        with self.assertLogs("pipeline.tiers", level="WARNING"):
            apply_narrative(scores, dict(NARRATIVE, recommendation="pass"))
        self.assertEqual(scores["recommendation"], "pursue")
        self.assertEqual(scores["narrative_recommendation"], "pass")

    def test_narrative_recommendation_saved(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        db = str(tmp / "test.db")
        init_schema(db)
        upsert_sources(db, [{"id": "rightmove_commercial", "name": "Rightmove Commercial"}])
        run_id = create_run(db)
        lid = insert_raw_listing(db, run_id, {"source_id": "rightmove_commercial",
                                              "external_id": "N1", "url": "https://example.invalid/N1"})
        insert_enriched(db, run_id, lid, {"t2_status": "pass"})
        record_t3_result(db, run_id, {"listing_id": lid}, "pass", {})
        scores = {"recommendation": "monitor", "t4_status": "scored", "total_score": 50.0}
        apply_narrative(scores, dict(NARRATIVE, recommendation="monitor"))
        insert_score(db, run_id, lid, scores)
        self.assertEqual(get_shortlist(db, run_id)[0]["recommendation"], "monitor")
        conn = sqlite3.connect(db)
        self.addCleanup(conn.close)
        stored = conn.execute("SELECT narrative_recommendation FROM scores").fetchone()[0]
        self.assertEqual(stored, "monitor")


# ── Results-page extraction ───────────────────────────────────────────────────

def page_item(n):
    return {"title": f"Unit {n}", "address": f"{n} High Street, Ilkeston",
            "postcode": "DE7 5AA", "price_pence": 30000000, "price_text": "£300,000",
            "description": "Shop", "property_type_raw": "Retail", "is_auction": False,
            "brochure_url": None, "external_id": str(1000 + n),
            "url": f"https://example.invalid/properties/{1000 + n}"}


class ResultsPageTruncationTests(unittest.TestCase):

    URL = "https://example.invalid/search?page=2"

    def extractor(self, response):
        client, _ = llm_client_returning(response)
        return SharedLLMExtractor(client, "claude-haiku-4-5-20251001", "test_portal")

    def test_truncated_page_keeps_complete_listings_and_logs_error(self):
        full = json.dumps([page_item(n) for n in range(1, 4)], indent=2)
        cut = full[: full.index('"Unit 3"') + 4]   # cut inside the third listing
        ex = self.extractor(fake_message(cut, "max_tokens", 8000))
        with self.assertLogs("connectors.extractor", level="ERROR") as logs:
            listings = ex.extract_listings("page text", self.URL)
        self.assertEqual([l.external_id for l in listings], ["1001", "1002"])
        log = "\n".join(logs.output)
        self.assertIn("Results page TRUNCATED", log)
        self.assertIn("max_tokens=8000", log)
        self.assertIn("Kept 2 complete listing(s)", log)
        self.assertIn("MISSING", log)
        self.assertIn(self.URL, log)
        self.assertEqual(ex.truncated_pages, [self.URL])

    def test_truncated_page_with_no_complete_listing_is_not_silent(self):
        ex = self.extractor(fake_message('[\n  {"title": "Unit 1", "addr', "max_tokens", 8000))
        with self.assertLogs("connectors.extractor", level="ERROR") as logs:
            listings = ex.extract_listings("page text", self.URL)
        self.assertEqual(listings, [])
        self.assertIn("Kept 0 complete listing(s)", "\n".join(logs.output))
        self.assertEqual(ex.truncated_pages, [self.URL])

    def test_complete_page_not_flagged(self):
        ex = self.extractor(fake_message(json.dumps([page_item(1)])))
        listings = ex.extract_listings("page text", self.URL)
        self.assertEqual(len(listings), 1)
        self.assertEqual(ex.truncated_pages, [])

    def test_report_lists_truncated_pages(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = write_report([], "run1", {"truncated_pages": [("test_portal", self.URL)]}, str(tmp))
        text = path.read_text(encoding="utf-8")
        self.assertIn("1 results page(s) were cut off during extraction", text)
        self.assertIn(f"test_portal: {self.URL}", text)


# ── Brochure extraction (Tier 3) ──────────────────────────────────────────────

class BrochureTruncationTests(unittest.TestCase):

    def test_truncated_extraction_logged_and_partial_fields_kept(self):
        cut = '{\n  "passing_rent_pa": 37420,\n  "vat_elected": false,\n  "tenant_name": "Sho'
        client, _ = llm_client_returning(fake_message(cut, "max_tokens", 8000))
        with self.assertLogs("pipeline.extract", level="ERROR") as logs:
            data = _llm_extract("brochure text", client, "claude-haiku-4-5-20251001", "lid-1")
        self.assertIn("[lid-1] Extraction TRUNCATED", "\n".join(logs.output))
        self.assertEqual(data["passing_rent_pa"], 37420)
        self.assertIs(data["vat_elected"], False)
        self.assertEqual(data["confidence"], "low")
        self.assertTrue(data["extraction_truncated"])


# ── Report: a failed narrative keeps every structured warning ─────────────────

class FailedNarrativeReportTests(unittest.TestCase):

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.db = str(self.tmpdir / "test.db")
        init_schema(self.db)
        upsert_sources(self.db, [{"id": "rightmove_commercial", "name": "Rightmove Commercial"}])
        self.run_id = create_run(self.db)

    def add(self, external_id, raw, enriched, extracted):
        raw = dict({"source_id": "rightmove_commercial", "external_id": external_id,
                    "url": f"https://example.invalid/{external_id}", "title": f"Lot {external_id}",
                    "description": "Shop", "price_pence": 35000000, "price_text": "£350,000",
                    "postcode": "NG52AA", "is_auction": False}, **raw)
        lid = insert_raw_listing(self.db, self.run_id, raw)
        insert_enriched(self.db, self.run_id, lid, dict(
            {"latitude": 52.98, "longitude": -1.19, "t2_status": "pass"}, **enriched))
        record_t3_result(self.db, self.run_id, dict(raw, listing_id=lid), "pass", dict(
            {"passing_rent_pa": 40000, "tenure_type": "freehold",
             "location_type": "suburban_parade"}, **extracted))
        return lid

    def run_tier4_and_report(self, response):
        """Tier 4 and report as run.py does, with a fake model reply."""
        client, _ = llm_client_returning(response)
        for record in get_t3_passes(self.db, self.run_id):
            scores = calculate_scores(record, CRITERIA)
            self.assertIn(scores["recommendation"], ("pursue", "monitor"))
            narrative = generate_narrative(record, scores, client, "claude-sonnet-4-6",
                                           "claude-opus-4-6", [], max_tokens=4000)
            apply_narrative(scores, narrative, record["listing_id"])
            insert_score(self.db, self.run_id, record["listing_id"], scores)
        shortlist = get_shortlist(self.db, self.run_id)
        path = write_report(shortlist, self.run_id, {}, str(self.tmpdir / "reports"))
        return shortlist, path.read_text(encoding="utf-8")

    def test_truncated_narrative_keeps_auction_listed_and_lease_warnings(self):
        self.add("A1", {"is_auction": True},
                 {"is_listed": True, "listed_grade": "II"},
                 {"wault_years": 1.0, "vat_elected": None})
        with self.assertLogs("pipeline.score", level="ERROR"):
            shortlist, report = self.run_tier4_and_report(
                fake_message(cut_off_narrative(), "max_tokens", 4000))

        self.assertEqual(shortlist[0]["t4_status"], NARRATIVE_FAILED)
        self.assertIn("**Recommendation: 🟡 MONITOR (unassessed)**", report)
        self.assertIn("Automated assessment unavailable** (response truncated at token limit)",
                      report)
        self.assertIn("Automated assessment unavailable for 1 shortlisted property", report)
        # Warnings built from structured data, not from the model
        self.assertIn("Source | rightmove_commercial (auction)", report)
        self.assertIn("**VAT status unconfirmed** — confirm before bidding at auction", report)
        self.assertIn("**Listed building** (Grade II)", report)
        self.assertIn("Listed | Yes — Grade II", report)
        self.assertIn("**Short lease / holding over**", report)
        # The failure is not dressed up as a due-diligence flag
        self.assertNotIn("Due diligence flags", report)
        self.assertNotIn("LLM narrative failed", report)

    def test_truncated_narrative_private_treaty_pursue(self):
        self.add("P1", {"price_pence": 39000000},
                 {}, {"passing_rent_pa": 37420, "vat_elected": False})
        with self.assertLogs("pipeline.score", level="ERROR"):
            shortlist, report = self.run_tier4_and_report(
                fake_message(cut_off_narrative(), "max_tokens", 4000))
        self.assertEqual(len(shortlist), 1)
        self.assertIn("**Recommendation: 🟢 PURSUE (unassessed)**", report)
        self.assertIn("VAT | Not elected ✓", report)

    def test_successful_narrative_not_marked_unassessed(self):
        self.add("P2", {}, {}, {})
        shortlist, report = self.run_tier4_and_report(fake_message(json.dumps(NARRATIVE)))
        self.assertEqual(shortlist[0]["t4_status"], "scored")
        self.assertNotIn("unassessed", report)
        self.assertIn(NARRATIVE["headline"], report)
        self.assertIn("Check the service charge", report)


class FailedNarrativeReportDirectTests(unittest.TestCase):
    """Report sections built straight from shortlist rows."""

    BASE = {"title": "Lot", "recommendation": "pursue", "total_score": 80,
            "price_pence": 35000000, "t4_status": NARRATIVE_FAILED,
            "headline": "Automated assessment unavailable: model returned invalid JSON"}

    def report(self, *rows):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return write_report([dict(self.BASE, **r) for r in rows], "run1", {},
                            str(tmp)).read_text(encoding="utf-8")

    def test_vat_elected_togc_warning_kept(self):
        text = self.report({"vat_elected": 1,
                            "vat_raw_text": "VAT is payable. The sale will be treated as a TOGC."})
        self.assertIn("🟢 PURSUE (unassessed)", text)
        self.assertIn("**VAT elected — TOGC expected.**", text)

    def test_vat_ambiguous_warning_kept(self):
        text = self.report({"vat_elected": None, "vat_ambiguous": 1,
                            "vat_raw_text": "VAT may be applicable."})
        self.assertIn("**VAT position unclear**", text)
        self.assertIn("VAT | Ambiguous — check legal pack", text)

    def test_auction_vat_keyword_warning_kept(self):
        text = self.report({"is_auction": 1, "vat_elected": None,
                            "vat_keyword_flag": "elected"})
        self.assertIn("**VAT election wording in listing text**", text)

    def test_rows_from_before_t4_status_still_shown_unassessed(self):
        text = self.report({"t4_status": "scored",
                            "headline": "Narrative generation failed — manual review required"})
        self.assertIn("🟢 PURSUE (unassessed)", text)


if __name__ == "__main__":
    unittest.main()
