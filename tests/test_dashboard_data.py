"""
Dashboard data layer (dashboard/data.py) against made-up listings in a
temporary database. No Streamlit, no network, no model calls.
"""

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from dashboard import data
from utils.config import load_config
from utils.db import (
    create_run, init_schema, insert_enriched, insert_extracted,
    insert_raw_listing, insert_score, set_t1_status, upsert_sources,
)

ROOT = Path(__file__).parent.parent

GOOD_NARRATIVE = {
    "headline": "Parade shop let to a regional chain.",
    "opportunity_summary": "Freehold shop with a tenant in place.",
    "key_risks": ["Tenant could leave at the break"],
    "uplift_angles": ["Re-gear the lease"],
    "dd_flags": ["Check the service charge"],
    "narrative": "A made-up parade shop used only for tests.",
    "narrative_model": "test-model",
}


def make_db(tmpdir: Path) -> str:
    db = str(tmpdir / "test.db")
    init_schema(db)
    upsert_sources(db, [{"id": "test_portal", "name": "Test Portal"}])
    return db


def make_run(db: str, started_at: str, dry_run: bool = False) -> str:
    """A run with a fixed start time (create_run uses the clock)."""
    run_id = create_run(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE runs SET started_at = ?, status = 'complete', notes = ? "
                     "WHERE run_id = ?", (started_at, "dry-run" if dry_run else None, run_id))
    return run_id


def add_listing(db, run_id, name, raw=None, enriched=(), extracted=(), score=(),
                t1=("pass", None)) -> str:
    """
    A made-up listing taken as far as the stages given: enriched, extracted
    or score None stops it before that stage.
    """
    listing = dict({
        "source_id": "test_portal", "external_id": name,
        "url": f"https://example.invalid/{name}", "title": f"Made-up {name}",
        "description": "Shop", "price_pence": 35000000, "price_text": "£350,000",
        "postcode": "NG5 2AA", "address": f"1 {name} Parade, Nottingham",
        "property_type_raw": "Retail", "is_auction": False,
    }, **(raw or {}))
    lid = insert_raw_listing(db, run_id, listing)
    set_t1_status(db, lid, *t1)
    if t1[0] != "pass" or enriched is None:
        return lid
    enriched = dict({"latitude": 52.98, "longitude": -1.19, "t2_status": "pass"}, **dict(enriched))
    insert_enriched(db, run_id, lid, enriched)
    if extracted is None or enriched["t2_status"] != "pass":
        return lid
    insert_extracted(db, run_id, lid, dict(
        {"t3_status": "pass", "tenure_type": "freehold"}, **dict(extracted)))
    if score is not None:
        insert_score(db, run_id, lid, dict(score))
    return lid


class DashboardDataTests(unittest.TestCase):

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.db = make_db(self.tmpdir)
        self.run_id = make_run(self.db, "2026-12-01T09:00:00")
        self.ids = {}

        # Scored and confirmed: narrative agrees
        self.add("pursue_ok", score=dict(GOOD_NARRATIVE, total_score=80.0, recommendation="pursue",
                                         narrative_recommendation="pursue", t4_status="scored",
                                         yield_on_guide=0.1, yield_on_purchase=0.133, yield_pass=True))
        # Narrative failed
        self.add("monitor_failed", score={
            "total_score": 55.0, "recommendation": "monitor", "t4_status": "narrative_failed",
            "headline": "Automated assessment unavailable: model call failed"})
        # Narrative contradicts the rating
        self.add("pursue_contradicted", score=dict(
            GOOD_NARRATIVE, total_score=70.0, recommendation="pursue",
            narrative_recommendation="pass", t4_status="scored"))
        # Row from before the narrative's own rating was stored
        self.add("pursue_old_row", score=dict(
            GOOD_NARRATIVE, total_score=66.0, recommendation="pursue", t4_status="scored"))
        # Extraction model failed: manual check
        self.add("manual_failed_extraction",
                 extracted={"t3_status": "model_failed", "extraction_error": "authentication failed"},
                 score={"total_score": 50.0, "recommendation": "manual_check", "t4_status": "scored",
                        "headline": "Needs manual check: Tier 3 extraction failed "
                                    "(authentication failed); no passing rent"})
        # Rejected at scoring: VAT hard check
        self.add("rejected_scoring", score={"total_score": 0.0, "recommendation": "pass",
                                            "t4_status": "failed_hard_check",
                                            "geography_pass": True, "vat_pass": False,
                                            "residential_value_pass": True,
                                            "headline": "Does not meet criteria"})
        # Rejected at Tier 1, with its stored reason
        self.add("rejected_t1", t1=("fail", "Price £600,000 above max £480,000"))
        # Passed Tier 2 in a dry run: never extracted or scored
        self.add("dry_run", extracted=None)
        # Untrusted listing data
        self.add("hostile", raw={"url": "javascript:alert(1)",
                                 "description": "<script>alert(1)</script> **bold** [x](http://e.invalid)",
                                 "brochure_url": "file:///C:/secret.pdf"},
                 score=dict(GOOD_NARRATIVE, total_score=60.0, recommendation="monitor",
                            narrative_recommendation="monitor", t4_status="scored"))

        self.conn = data.connect_readonly(self.db)
        self.addCleanup(self.conn.close)
        self.records = data.run_records(self.conn, self.run_id)

    def add(self, name, **kwargs):
        self.ids[name] = add_listing(self.db, self.run_id, name, **kwargs)
        return self.ids[name]

    def record(self, name):
        return next(r for r in self.records if r["listing_id"] == self.ids[name])

    def detail(self, name):
        return data.listing_detail(self.conn, self.ids[name])

    # ── Ratings and filtering ────────────────────────────────────────────────

    def test_counts_cover_every_rating(self):
        self.assertEqual(data.rating_counts(self.records), {
            "pursue": 3, "monitor": 2, "manual_check": 1, "not_assessed": 1, "rejected": 2})

    def test_rejected_hidden_unless_selected(self):
        shown = data.filter_records(self.records, data.DEFAULT_RATINGS)
        self.assertEqual(len(shown), 7)
        self.assertNotIn(data.REJECTED, {data.rating(r) for r in shown})
        with_rejected = data.filter_records(self.records, data.DEFAULT_RATINGS + [data.REJECTED])
        self.assertEqual(len(with_rejected), 9)
        only_rejected = data.filter_records(self.records, [data.REJECTED])
        self.assertEqual({r["listing_id"] for r in only_rejected},
                         {self.ids["rejected_scoring"], self.ids["rejected_t1"]})

    def test_confirmed_only_when_narrative_agrees(self):
        self.assertTrue(data.is_confirmed(self.record("pursue_ok")))
        self.assertEqual(data.rating_label(self.record("pursue_ok")), "Pursue")
        for name in ("monitor_failed", "pursue_contradicted", "pursue_old_row",
                     "manual_failed_extraction", "rejected_scoring", "dry_run"):
            self.assertFalse(data.is_confirmed(self.record(name)), name)

    def test_failed_narrative_never_shown_as_confirmed(self):
        rec = self.record("monitor_failed")
        self.assertEqual(data.rating_label(rec),
                         "Monitor — not confirmed (automated assessment failed)")
        self.assertIn("Automated assessment unavailable", data.warnings(rec))
        detail = self.detail("monitor_failed")
        self.assertFalse(detail["confirmed"])
        self.assertTrue(detail["narrative"]["status"].startswith(
            "Automated assessment failed (model call failed)"))
        self.assertIsNone(detail["narrative"]["headline"])

    def test_contradicting_narrative_flagged(self):
        rec = self.record("pursue_contradicted")
        self.assertEqual(data.rating_label(rec), "Pursue — not confirmed (narrative says Pass)")
        self.assertIn("Narrative says Pass, score says Pursue", data.warnings(rec))
        self.assertIn("Narrative says Pass, score says Pursue", data.checks_needed(rec))

    def test_old_row_without_narrative_rating_not_confirmed(self):
        rec = self.record("pursue_old_row")
        self.assertEqual(data.rating_label(rec),
                         "Pursue — not confirmed (narrative's own rating not recorded)")
        self.assertIn("Narrative rating not recorded", data.warnings(rec))
        self.assertTrue(any("not recorded" in c for c in data.checks_needed(rec)))

    # ── Rejection reasons ────────────────────────────────────────────────────

    def test_rejection_reason_shown(self):
        details = dict(self.detail("rejected_t1")["score_details"])
        self.assertEqual(details["Rejected at"], "Tier 1 (listing filter)")
        self.assertEqual(details["Rejection reason"], "Price £600,000 above max £480,000")
        details = dict(self.detail("rejected_scoring")["score_details"])
        self.assertEqual(details["Rejected at"], "Scoring")
        self.assertEqual(details["Rejection reason"],
                         "Failed a hard check: VAT elected, rejected by the VAT rule")

    def test_rejection_reason_other_stages(self):
        t2 = self.add("rejected_t2", enriched={"t2_status": "fail",
                                               "t2_notes": "Latitude 54.1 is north of the cut"})
        t3 = self.add("rejected_t3", extracted={"t3_status": "fail",
                                                "t3_notes": "No text available for extraction"})
        low = self.add("low_score", score={"total_score": 30.0, "recommendation": "pass",
                                           "t4_status": "scored", "headline": "Does not meet criteria"})
        old = self.add("old_override", score={"total_score": 50.0, "recommendation": "pass",
                                              "t4_status": "scored",
                                              "headline": "Out-of-town unit outside the mandate."})
        expected = {
            t2: ("Tier 2 (enrichment checks)", "Latitude 54.1 is north of the cut"),
            t3: ("Tier 3 (brochure extraction)", "No text available for extraction"),
            low: ("Scoring", "Score too low (30.0/100)"),
            old: ("Scoring", "Out-of-town unit outside the mandate."),
        }
        for lid, (stage, reason) in expected.items():
            details = dict(data.listing_detail(self.conn, lid)["score_details"])
            self.assertEqual((details["Rejected at"], details["Rejection reason"]), (stage, reason))
        self.assertIsNone(data.rejection_reason(self.record("pursue_ok")))

    # ── Warnings and checks ──────────────────────────────────────────────────

    def test_manual_check_reasons_listed_as_checks(self):
        rec = self.record("manual_failed_extraction")
        self.assertEqual(data.checks_needed(rec),
                         ["Tier 3 extraction failed (authentication failed)", "no passing rent"])
        self.assertEqual(data.warnings(rec), data.checks_needed(rec))
        self.assertIn("Check the service charge", data.checks_needed(self.record("pursue_ok")))

    def test_warnings_match_checks(self):
        """The table's warnings name the same checks as the investigation page."""
        for rec in self.records:
            found, checks = data.warnings(rec), data.checks_needed(rec)
            self.assertEqual(found is None, checks is None)
            if found is None:
                continue
            flags = len(json.loads(rec["dd_flags"] or "[]"))
            own = [w for w in found if not re.fullmatch(r"\+\d+ narrative checks?", w)]
            self.assertEqual(len(own), len(checks) - flags, rec["external_id"])
            if flags:
                self.assertEqual(found[-1], f"+{flags} narrative check" + ("s" if flags > 1 else ""))
        self.assertEqual(data.warnings(self.record("pursue_ok")), ["+1 narrative check"])

    def test_extraction_failure_not_listed_twice(self):
        lid = self.add("monitor_bad_extraction",
                       extracted={"t3_status": "model_failed", "extraction_error": "timeout"},
                       score=dict(GOOD_NARRATIVE, total_score=60.0, recommendation="monitor",
                                  narrative_recommendation="monitor", t4_status="scored"))
        checks = data.listing_detail(self.conn, lid)["checks"]
        self.assertEqual(sum("timeout" in c for c in checks), 1)

    def test_unscored_listing_has_unknown_warnings(self):
        rows = {r["listing_id"]: r for r in data.table_rows(self.records)}
        self.assertEqual(rows[self.ids["dry_run"]]["Warnings"], "Unknown (not scored)")
        self.assertEqual(rows[self.ids["dry_run"]]["Rating"], "Not assessed")
        self.assertIsNone(self.detail("rejected_t1")["checks"])

    # ── Unknown values ───────────────────────────────────────────────────────

    def test_unknown_never_blank_or_no(self):
        for row in data.table_rows(self.records):
            self.assertEqual(list(row)[1:], data.TABLE_COLUMNS)
            for column in data.TABLE_COLUMNS:
                self.assertIsInstance(row[column], str)
                self.assertTrue(row[column].strip(), (column, row))
                self.assertNotEqual(row[column], "No", column)
        for name in self.ids:
            detail = self.detail(name)
            for label, value in detail["facts"]:
                self.assertNotEqual(value, data.UNKNOWN, (name, label))
            for label, value in detail["facts"] + detail["score_details"] + detail["read"]:
                self.assertIsInstance(value, str, (name, label))
                self.assertTrue(value.strip(), (name, label))
                self.assertNotEqual(value, "No", (name, label))
                self.assertFalse(value.startswith("No "), (name, label))
            for value in (detail["address"], detail["rating"], detail["score"],
                          detail["last_processed"]):
                self.assertTrue(value.strip(), name)

    def test_key_facts_split_known_and_unknown(self):
        detail = self.detail("pursue_old_row")
        known = dict(detail["facts"])
        self.assertEqual(known["Tenure"], "Freehold")
        self.assertEqual(known["Guide price"], "£350,000")
        # Columns that store 0 for unknown are listed as unknown, never "No"
        for label in ("Listed building", "Holding over", "Auction", "Size", "Tenant", "VAT"):
            self.assertIn(label, detail["unknown_facts"])
            self.assertNotIn(label, known)
        labels = [label for label, _ in data._facts(self.record("pursue_old_row"))]
        self.assertEqual(sorted(labels), sorted(list(known) + detail["unknown_facts"]))

    def test_score_details_with_zero_for_unknown(self):
        details = dict(self.detail("pursue_old_row")["score_details"])
        self.assertEqual(details["Yield target"], "Unknown")       # no yield: stored 0
        self.assertEqual(details["Listed building flag"], "Unknown")
        self.assertEqual(details["Short lease flag"], "Unknown")   # no WAULT
        self.assertEqual(details["Residential value check"], "Unknown")
        self.assertEqual(details["Points breakdown"], "Unknown (not stored by the pipeline)")
        self.assertEqual(dict(self.detail("pursue_ok")["score_details"])["Yield target"], "Passed")

    def test_address_and_rating_not_repeated(self):
        detail = self.detail("pursue_ok")
        labels = [label for label, _ in detail["facts"] + detail["score_details"] + detail["read"]]
        for label in ("Address", "Rating", "Score"):
            self.assertNotIn(label, labels)
        self.assertEqual(detail["address"], "1 pursue_ok Parade, Nottingham, NG5 2AA")
        self.assertEqual(detail["score"], "80.0 / 100")

    def test_unknown_location_type_is_not_a_pass(self):
        lid = self.add("loc_unknown", extracted={"location_type": "unknown"},
                       score={"total_score": 50.0, "recommendation": "monitor", "location_pass": True})
        detail = data.listing_detail(self.conn, lid)
        self.assertEqual(dict(detail["score_details"])["Location type check"], "Unknown")
        self.assertIn("Location type", detail["unknown_facts"])

    def test_table_values(self):
        rows = {r["listing_id"]: r for r in data.table_rows(self.records)}
        row = rows[self.ids["pursue_ok"]]
        self.assertEqual(row["Address"], "1 pursue_ok Parade, Nottingham, NG5 2AA")
        self.assertEqual(row["Price"], "£350,000")
        self.assertEqual(row["New"], "New")
        self.assertNotIn("Size", row)
        self.assertEqual(rows[self.ids["dry_run"]]["Score"], "Unknown")

    # ── Sorting ──────────────────────────────────────────────────────────────

    def test_sort_puts_unknown_last_both_ways(self):
        for descending in (True, False):
            ordered = data.sort_records(self.records, "Score", descending)
            scores = [r["total_score"] for r in ordered]
            known = [s for s in scores if s is not None]
            self.assertEqual(scores[:len(known)], sorted(known, reverse=descending))
            self.assertTrue(all(s is None for s in scores[len(known):]))
        self.assertEqual(data.sort_records(self.records, "Score")[0]["listing_id"],
                         self.ids["pursue_ok"])

    # ── Untrusted text and links ─────────────────────────────────────────────

    def test_only_http_links(self):
        for url in ["https://example.invalid/a", "http://example.invalid", "HTTPS://EXAMPLE.INVALID/x"]:
            self.assertEqual(data.safe_url(url), url)
        for url in ["javascript:alert(1)", "JaVaScRiPt:alert(1)", "data:text/html,<b>x</b>",
                    "file:///C:/secret.pdf", "//example.invalid", "http://", "https:///path",
                    "https://exa mple.invalid", "https://example.invalid/\nx", "", None, 42,
                    "ftp://example.invalid", "/relative/path"]:
            self.assertIsNone(data.safe_url(url), url)

    def test_hostile_listing(self):
        detail = self.detail("hostile")
        self.assertIsNone(detail["source_url"])
        self.assertIsNone(detail["brochure_url"])
        self.assertEqual(detail["listing_text"],
                         "<script>alert(1)</script> **bold** [x](http://e.invalid)")
        self.assertEqual(self.detail("pursue_ok")["source_url"], "https://example.invalid/pursue_ok")

    def test_app_never_renders_markdown_or_html(self):
        source = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        code = re.sub(r'"""(?:.|\n)*?"""', "", source)   # ignore docstrings
        for forbidden in ("st.markdown", "st.write", "st.html", "unsafe_allow_html",
                          "components.html", "LinkColumn", "st.page_link"):
            self.assertNotIn(forbidden, code)
        # Headings that render markdown take only fixed text or the config heading
        for call in re.findall(r"st\.(?:title|header|subheader)\(([^)]*)\)", code):
            self.assertTrue(call.startswith('"') or call == "heading", call)

    # ── Read-only and old schemas ────────────────────────────────────────────

    def test_connection_is_read_only(self):
        before = hashlib.sha256(Path(self.db).read_bytes()).hexdigest()
        with self.assertRaises(sqlite3.OperationalError):
            self.conn.execute("INSERT INTO runs (run_id, started_at) VALUES ('x', 'y')")
        with self.assertRaises(sqlite3.OperationalError):
            self.conn.execute("PRAGMA query_only = OFF")
            self.conn.execute("DELETE FROM runs")
        for name in self.ids:
            self.detail(name)
        data.latest_records(self.conn)
        data.list_runs(self.conn)
        self.assertEqual(hashlib.sha256(Path(self.db).read_bytes()).hexdigest(), before)

    def test_missing_database_not_created(self):
        missing = self.tmpdir / "missing.db"
        with self.assertRaises(FileNotFoundError):
            data.connect_readonly(missing)
        self.assertFalse(missing.exists())

    def test_old_schema_loads_with_unknowns(self):
        old = self.tmpdir / "old.db"
        with closing(sqlite3.connect(self.db)) as src, closing(sqlite3.connect(old)) as dst:
            src.backup(dst)   # includes writes still in the WAL file
        with closing(sqlite3.connect(old)) as conn, conn:
            for table, column in [("extracted_data", "extraction_error"),
                                  ("extracted_data", "location_override"),
                                  ("scores", "narrative_recommendation"),
                                  ("runs", "listings_new")]:
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        with self.subTest("columns missing"):
            conn = data.connect_readonly(old)
            self.addCleanup(conn.close)
            records = data.latest_records(conn)
            self.assertEqual(len(records), 9)
            ok = next(r for r in records if r["listing_id"] == self.ids["pursue_ok"])
            self.assertIsNone(ok["narrative_recommendation"])
            self.assertFalse(data.is_confirmed(ok))
            self.assertEqual(len(data.list_runs(conn)), 1)
        with self.subTest("scores table missing"):
            with closing(sqlite3.connect(old)) as raw_conn, raw_conn:
                raw_conn.execute("DROP TABLE scores")
            conn2 = data.connect_readonly(old)
            self.addCleanup(conn2.close)
            rows = data.table_rows(data.latest_records(conn2))
            self.assertEqual(len(rows), 9)
            self.assertTrue(all(r["Score"] == "Unknown" for r in rows))


class LatestPerPropertyTests(unittest.TestCase):
    """The latest result for each property across runs, and the New marker."""

    MONITOR = dict(GOOD_NARRATIVE, total_score=55.0, recommendation="monitor",
                   narrative_recommendation="monitor", t4_status="scored")

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.db = make_db(self.tmpdir)
        self.ids = {}

        run1 = make_run(self.db, "2026-12-01T09:00:00")
        self.add(run1, "A", "A1", score=self.MONITOR)
        self.add(run1, "B", "B1", score=dict(self.MONITOR, recommendation="pursue",
                                            narrative_recommendation="pursue", total_score=70.0))
        self.add(run1, "C", "C1", t1=("fail", "Excluded property type keyword: 'industrial'"))

        # A newer dry run sees A again (and E for the first time) but scores nothing
        dry = make_run(self.db, "2026-12-02T09:00:00", dry_run=True)
        self.add(dry, "A", "A_dry", extracted=None)
        self.add(dry, "E", "E_dry", extracted=None)

        # A full run reprocesses B and finds D
        self.run3 = make_run(self.db, "2026-12-03T09:00:00")
        self.add(self.run3, "B", "B3", score={"total_score": 50.0, "recommendation": "manual_check",
                                              "t4_status": "scored",
                                              "headline": "Needs manual check: no passing rent"})
        self.add(self.run3, "D", "D3", score=self.MONITOR)

    def add(self, run_id, external_id, key, **kwargs):
        self.ids[key] = add_listing(self.db, run_id, external_id, **kwargs)

    def latest(self):
        conn = data.connect_readonly(self.db)
        self.addCleanup(conn.close)
        return conn, {r["external_id"]: r for r in data.latest_records(conn)}

    def test_one_row_per_property_latest_wins(self):
        _, latest = self.latest()
        self.assertEqual(sorted(latest), ["A", "B", "C", "D", "E"])
        self.assertEqual(latest["B"]["listing_id"], self.ids["B3"])
        self.assertEqual(data.rating(latest["B"]), data.MANUAL_CHECK)
        self.assertEqual(latest["B"]["runs_seen"], 2)
        self.assertEqual(latest["C"]["listing_id"], self.ids["C1"])

    def test_newer_dry_run_does_not_replace_scored_result(self):
        _, latest = self.latest()
        self.assertEqual(latest["A"]["listing_id"], self.ids["A1"])
        self.assertEqual(data.rating(latest["A"]), data.MONITOR)
        self.assertEqual(latest["A"]["runs_seen"], 2)
        # A property only a dry run has seen still appears
        self.assertEqual(latest["E"]["listing_id"], self.ids["E_dry"])
        self.assertEqual(data.rating(latest["E"]), data.NOT_ASSESSED)

    def test_new_marker(self):
        conn, latest = self.latest()
        self.assertEqual(data.latest_run(conn)["run_id"], self.run3)
        self.assertEqual({k for k, r in latest.items() if r["is_new"]}, {"D"})
        rows = {r["listing_id"]: r["New"] for r in data.table_rows(latest.values())}
        self.assertEqual(rows[self.ids["D3"]], "New")
        self.assertEqual(rows[self.ids["B3"]], "Seen")   # seen in run 1
        self.assertEqual(rows[self.ids["E_dry"]], "Seen")  # first seen in the dry run

    def test_new_marker_after_run_with_nothing_new(self):
        run4 = make_run(self.db, "2026-12-04T09:00:00")
        add_listing(self.db, run4, "B", score=self.MONITOR)
        conn, latest = self.latest()
        self.assertEqual(data.latest_run(conn)["run_id"], run4)
        self.assertFalse(any(r["is_new"] for r in latest.values()))
        self.assertEqual(latest["B"]["runs_seen"], 3)

    def test_empty_run_is_not_the_latest_run(self):
        make_run(self.db, "2026-12-05T09:00:00")   # fetched nothing
        conn, latest = self.latest()
        self.assertEqual(data.latest_run(conn)["run_id"], self.run3)
        self.assertTrue(latest["D"]["is_new"])

    def test_last_processed_on_investigation_page(self):
        conn, _ = self.latest()
        with closing(sqlite3.connect(self.db)) as raw:
            fetched = raw.execute("SELECT fetched_at FROM raw_listings WHERE listing_id = ?",
                                  (self.ids["A1"],)).fetchone()[0]
        detail = data.listing_detail(conn, self.ids["A1"])
        self.assertEqual(detail["last_processed"], fetched.replace("T", " ")[:16] + " UTC")
        self.assertEqual(detail["runs_seen"], "seen in 2 runs")

    def test_run_picker_still_shows_one_run(self):
        conn, _ = self.latest()
        records = data.run_records(conn, self.run3)
        self.assertEqual(sorted(r["external_id"] for r in records), ["B", "D"])


class PageHeadingTests(unittest.TestCase):

    def test_heading(self):
        for client, title in [(None, None), ("", ""), ("  ", "  ")]:
            self.assertEqual(data.page_heading(client, title), "Property dashboard")
        self.assertEqual(data.page_heading(None, "Shortlist"), "Shortlist")
        self.assertEqual(data.page_heading("Acme Ltd", None), "Property dashboard · Acme Ltd")
        self.assertEqual(data.page_heading("Acme Ltd", "Shortlist"), "Shortlist · Acme Ltd")

    def test_empty_config_values(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        source = (ROOT / "config.yaml").read_text(encoding="utf-8")
        for block in ["dashboard:\n  client_name:\n  title:\n",
                      "dashboard:\n  client_name: ''\n  title: '   '\n", ""]:
            text = re.sub(r"dashboard:\n(  .*\n)*", block, source)
            path = tmp / "config.yaml"
            path.write_text(text, encoding="utf-8")
            config = load_config(str(path))
            self.assertIsNone(config.dashboard.client_name)
            self.assertIsNone(config.dashboard.title)
            heading = data.page_heading(config.dashboard.client_name, config.dashboard.title)
            self.assertEqual(heading, "Property dashboard")
            self.assertNotIn("Unknown", heading)


if __name__ == "__main__":
    unittest.main()
