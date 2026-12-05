"""
Re-running over listings already in the database (--no-skip-seen), the
raw_listings migration, and run counts. Every test uses a fresh temporary
database: nothing in data/ is opened, and nothing is fetched or sent to the API.
"""

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from pipeline.ingest import derive_external_id, ingest_listings
from pipeline.report import write_report
from pipeline.tiers import record_t3_result
from utils.db import (
    complete_run, create_run, get_run, get_shortlist, get_t1_passes,
    get_t3_passes, init_schema, insert_enriched, insert_raw_listing,
    insert_score, is_seen_before, set_t1_status, upsert_sources,
)

SOURCE = "rightmove_commercial"


def listing(ext="94990938", **over):
    base = {
        "source_id": SOURCE, "external_id": ext,
        "url": f"https://www.rightmove.co.uk/properties/{ext}",
        "title": f"Unit {ext}, High Street, Nottingham",
        "price_pence": 45_000_000, "price_text": "£450,000",
        "postcode": "NG12NS", "is_auction": False,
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

    def rows(self, sql, params=()):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def ingest(self, run_id, listings, skip_seen=False):
        return ingest_listings(self.db, run_id, SOURCE, listings, skip_seen)


class InsertRawListingTests(TempDbTestCase):

    def test_duplicate_in_same_run_returns_none(self):
        run_id = create_run(self.db)
        self.assertIsNotNone(insert_raw_listing(self.db, run_id, listing()))
        self.assertIsNone(insert_raw_listing(self.db, run_id, listing()))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM raw_listings")[0][0], 1)

    def test_same_listing_in_two_runs_gets_two_rows(self):
        run1, run2 = create_run(self.db), create_run(self.db)
        lid1 = insert_raw_listing(self.db, run1, listing())
        lid2 = insert_raw_listing(self.db, run2, listing())
        self.assertIsNotNone(lid2)
        self.assertNotEqual(lid1, lid2)
        self.assertEqual(
            self.rows("SELECT listing_id, run_id FROM raw_listings ORDER BY run_id = ?", (run2,)),
            [(lid1, run1), (lid2, run2)])

    def test_unknown_source_is_an_error_not_a_duplicate(self):
        run_id = create_run(self.db)
        with self.assertRaises(sqlite3.IntegrityError):
            insert_raw_listing(self.db, run_id, listing(source_id="no_such_source"))

    def test_is_seen_before_spans_runs_and_can_exclude_current(self):
        run1, run2 = create_run(self.db), create_run(self.db)
        self.assertFalse(is_seen_before(self.db, SOURCE, "94990938"))
        insert_raw_listing(self.db, run1, listing())
        self.assertTrue(is_seen_before(self.db, SOURCE, "94990938"))
        self.assertTrue(is_seen_before(self.db, SOURCE, "94990938", exclude_run_id=run2))
        self.assertFalse(is_seen_before(self.db, SOURCE, "94990938", exclude_run_id=run1))


class IngestTests(TempDbTestCase):

    def test_no_skip_seen_queues_every_fetched_listing(self):
        # The 9950d311 case: 26 fetched, 25 of them already in the database.
        run1 = create_run(self.db)
        self.ingest(run1, [listing(str(i)) for i in range(25)])

        run2 = create_run(self.db)
        result = self.ingest(run2, [listing(str(i)) for i in range(26)])

        self.assertEqual((result.fetched, result.queued, result.new), (26, 26, 1))
        pending = self.rows(
            "SELECT COUNT(*) FROM raw_listings WHERE run_id = ? AND t1_status = 'pending'",
            (run2,))[0][0]
        self.assertEqual(pending, 26)

    def test_skip_seen_drops_earlier_listings(self):
        run1 = create_run(self.db)
        self.ingest(run1, [listing(str(i)) for i in range(25)])
        run2 = create_run(self.db)
        result = self.ingest(run2, [listing(str(i)) for i in range(26)], skip_seen=True)
        self.assertEqual((result.queued, result.new, result.skipped_seen), (1, 1, 25))

    def test_duplicate_in_one_fetch_is_skipped_and_logged(self):
        run_id = create_run(self.db)
        with self.assertLogs("pipeline.ingest", "WARNING") as logs:
            result = self.ingest(run_id, [listing("1"), listing("2"), listing("1")])
        self.assertEqual((result.queued, result.new, result.duplicates), (2, 2, 1))
        self.assertTrue(any("duplicate" in m and "'1'" in m for m in logs.output))

    def test_duplicate_in_one_fetch_logged_with_skip_seen_too(self):
        # Seen-in-this-run must not be mistaken for seen-in-an-earlier-run.
        run_id = create_run(self.db)
        with self.assertLogs("pipeline.ingest", "WARNING"):
            result = self.ingest(run_id, [listing("1"), listing("1")], skip_seen=True)
        self.assertEqual((result.duplicates, result.skipped_seen), (1, 0))


class MissingExternalIdTests(TempDbTestCase):

    def test_two_listings_without_ids_are_both_kept_and_warned(self):
        run_id = create_run(self.db)
        a = listing("", url="https://example.com/a", title="Shop A")
        b = listing("", url="https://example.com/b", title="Shop B")
        with self.assertLogs("pipeline.ingest", "WARNING") as logs:
            result = self.ingest(run_id, [a, b])
        self.assertEqual((result.queued, result.derived_ids), (2, 2))
        self.assertEqual(sum("no external ID" in m for m in logs.output), 2)
        self.assertEqual(
            sorted(r[0] for r in self.rows("SELECT external_id FROM raw_listings")),
            ["https://example.com/a", "https://example.com/b"])

    def test_no_id_and_no_url_falls_back_to_title_and_price_hash(self):
        run_id = create_run(self.db)
        a = listing(None, url="", title="Shop A")
        b = listing(None, url="", title="Shop B")
        with self.assertLogs("pipeline.ingest", "WARNING"):
            result = self.ingest(run_id, [a, b])
        self.assertEqual(result.queued, 2)
        ids = [r[0] for r in self.rows("SELECT external_id FROM raw_listings")]
        self.assertTrue(all(i.startswith("hash:") for i in ids))
        self.assertEqual(len(set(ids)), 2)

    def test_identical_listings_without_ids_are_both_kept(self):
        run_id = create_run(self.db)
        same = listing("", url="", title="Shop")
        with self.assertLogs("pipeline.ingest", "WARNING"):
            result = self.ingest(run_id, [same, dict(same), dict(same)])
        self.assertEqual((result.queued, result.duplicates), (3, 0))

    def test_shared_url_without_ids_keeps_both(self):
        run_id = create_run(self.db)
        a = listing("", url="https://example.com/results", title="Shop A")
        b = listing("", url="https://example.com/results", title="Shop B")
        with self.assertLogs("pipeline.ingest", "WARNING"):
            result = self.ingest(run_id, [a, b])
        self.assertEqual(result.queued, 2)

    def test_derived_id_is_stable_across_runs(self):
        a = listing("", url="", title="Shop A")
        self.assertEqual(derive_external_id(a, set()), derive_external_id(dict(a), set()))
        run1 = create_run(self.db)
        with self.assertLogs("pipeline.ingest", "WARNING"):
            self.ingest(run1, [a])
        run2 = create_run(self.db)
        with self.assertLogs("pipeline.ingest", "WARNING"):
            result = self.ingest(run2, [dict(a)])
        self.assertEqual((result.queued, result.new), (1, 0))


class EarlierResultsKeptTests(TempDbTestCase):

    def process(self, run_id, rent):
        """Take run_id's listings through Tiers 1-4 with canned data."""
        for row in self.rows("SELECT listing_id FROM raw_listings WHERE run_id = ?", (run_id,)):
            set_t1_status(self.db, row[0], "pass")
        for rec in get_t1_passes(self.db, run_id):
            lid = rec["listing_id"]
            insert_enriched(self.db, run_id, lid, {"region": "East Midlands", "t2_status": "pass"})
            record_t3_result(self.db, run_id, dict(rec, listing_id=lid), "pass",
                             {"passing_rent_pa": rent, "tenure_type": "freehold"})
        for rec in get_t3_passes(self.db, run_id):
            insert_score(self.db, run_id, rec["listing_id"], {
                "recommendation": "pursue", "total_score": 7.5,
                "headline": f"Rent {rent}"})
        complete_run(self.db, run_id, listings_new=0)

    def test_reprocessing_leaves_earlier_run_unchanged(self):
        run1 = create_run(self.db)
        self.ingest(run1, [listing()])
        self.process(run1, rent=30_000)
        before = get_shortlist(self.db, run1)

        run2 = create_run(self.db)
        self.ingest(run2, [listing()])
        self.process(run2, rent=32_000)

        self.assertEqual(get_shortlist(self.db, run1), before)
        self.assertEqual(before[0]["passing_rent_pa"], 30_000)
        after = get_shortlist(self.db, run2)
        self.assertEqual(len(after), 1)
        self.assertEqual(after[0]["passing_rent_pa"], 32_000)
        self.assertNotEqual(after[0]["listing_id"], before[0]["listing_id"])


OLD_SCHEMA = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, completed_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    listings_found INTEGER DEFAULT 0, listings_t1_pass INTEGER DEFAULT 0,
    listings_t2_pass INTEGER DEFAULT 0, listings_t3_pass INTEGER DEFAULT 0,
    listings_shortlisted INTEGER DEFAULT 0, notes TEXT);
CREATE TABLE sources (
    source_id TEXT PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1, last_success_at TEXT,
    last_error TEXT, last_error_at TEXT);
CREATE TABLE raw_listings (
    listing_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    external_id TEXT, url TEXT NOT NULL, title TEXT, description TEXT,
    price_pence INTEGER, price_text TEXT, postcode TEXT, address TEXT,
    property_type_raw TEXT, is_auction INTEGER NOT NULL DEFAULT 0,
    brochure_url TEXT, fetched_at TEXT NOT NULL,
    t1_status TEXT NOT NULL DEFAULT 'pending', t1_fail_reason TEXT,
    UNIQUE(source_id, external_id));
CREATE TABLE enriched_listings (
    listing_id TEXT PRIMARY KEY REFERENCES raw_listings(listing_id),
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    latitude REAL, longitude REAL, region TEXT, rural_urban_code TEXT,
    residential_value_psf REAL, residential_sample_size INTEGER,
    floor_area_sqm REAL, epc_rating TEXT, is_listed INTEGER,
    listed_grade TEXT, listed_entry_ref TEXT, vat_keyword_flag TEXT,
    t2_status TEXT NOT NULL DEFAULT 'pending', t2_notes TEXT);
CREATE INDEX idx_raw_run ON raw_listings(run_id);
CREATE INDEX idx_raw_source ON raw_listings(source_id);

INSERT INTO runs (run_id, started_at, completed_at, status, listings_found)
    VALUES ('oldrun01', '2026-11-01T09:00:00', '2026-11-01T09:30:00', 'complete', 2);
INSERT INTO sources (source_id, name, type) VALUES ('rightmove_commercial', 'Rightmove', 'x');
INSERT INTO raw_listings (listing_id, run_id, source_id, external_id, url, title,
                          fetched_at, t1_status)
    VALUES ('lid000000001', 'oldrun01', 'rightmove_commercial', '111',
            'https://example.com/111', 'Old A', '2026-11-01T09:00:00', 'pass'),
           ('lid000000002', 'oldrun01', 'rightmove_commercial', '222',
            'https://example.com/222', 'Old B', '2026-11-01T09:00:00', 'fail');
INSERT INTO enriched_listings (listing_id, run_id, region, t2_status)
    VALUES ('lid000000001', 'oldrun01', 'East Midlands', 'pass');
"""


class MigrationTests(unittest.TestCase):
    """Builds an old-schema database in a temp folder; never touches data/."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.db = str(self.tmpdir / "old.db")
        conn = sqlite3.connect(self.db)
        conn.executescript(OLD_SCHEMA)
        conn.close()

    def rows(self, sql, params=()):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def unique_constraints(self):
        conn = sqlite3.connect(self.db)
        try:
            out = []
            for idx in conn.execute("PRAGMA index_list(raw_listings)"):
                if idx[2] and idx[3] == "u":
                    out.append([c[2] for c in conn.execute(f"PRAGMA index_info('{idx[1]}')")])
            return out
        finally:
            conn.close()

    def test_migration_keeps_rows_and_links(self):
        before = self.rows("SELECT * FROM raw_listings ORDER BY listing_id")
        init_schema(self.db)

        self.assertEqual(self.rows("SELECT * FROM raw_listings ORDER BY listing_id"), before)
        self.assertEqual(self.unique_constraints(), [["run_id", "source_id", "external_id"]])
        self.assertEqual(
            self.rows("SELECT r.title, e.region FROM raw_listings r "
                      "JOIN enriched_listings e USING (listing_id)"),
            [("Old A", "East Midlands")])
        self.assertEqual(self.rows("PRAGMA foreign_key_check"), [])
        indexes = {r[1] for r in self.rows("PRAGMA index_list(raw_listings)")}
        self.assertTrue({"idx_raw_run", "idx_raw_source", "idx_raw_source_ext"} <= indexes)
        self.assertIsNone(get_run(self.db, "oldrun01")["listings_new"])

    def test_migrated_db_accepts_old_listing_in_new_run(self):
        init_schema(self.db)
        run_id = create_run(self.db)
        result = ingest_listings(self.db, run_id, SOURCE, [listing("111")], skip_seen=False)
        self.assertEqual((result.queued, result.new), (1, 0))
        self.assertEqual(len(get_t1_passes(self.db, "oldrun01")), 1)

    def test_second_init_changes_nothing(self):
        init_schema(self.db)
        schema = self.rows("SELECT sql FROM sqlite_master ORDER BY name")
        data = self.rows("SELECT * FROM raw_listings ORDER BY listing_id")
        init_schema(self.db)
        self.assertEqual(self.rows("SELECT sql FROM sqlite_master ORDER BY name"), schema)
        self.assertEqual(self.rows("SELECT * FROM raw_listings ORDER BY listing_id"), data)


class ReportOnlyTests(TempDbTestCase):
    """--report-only builds its stats from get_run, as _regenerate_report does."""

    def report_header(self, run_id):
        path = write_report(get_shortlist(self.db, run_id), run_id,
                            get_run(self.db, run_id), str(self.tmpdir / "reports"))
        return path.read_text(encoding="utf-8").split("## ")[1]

    def test_old_run_report_has_no_new_count(self):
        old = sqlite3.connect(self.db)
        old.execute("INSERT INTO runs (run_id, started_at, status, listings_found) "
                    "VALUES ('oldrun01', '2026-11-01', 'complete', 3)")
        old.commit()
        old.close()

        header = self.report_header("oldrun01")
        self.assertIn("| Listings found | 3 |", header)
        self.assertNotIn("New", header)

    def test_old_run_from_migrated_db_reports_without_new_count(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.db = str(tmp / "old.db")
        conn = sqlite3.connect(self.db)
        conn.executescript(OLD_SCHEMA)
        conn.close()
        init_schema(self.db)
        header = self.report_header("oldrun01")
        self.assertIn("| Listings found | 2 |", header)
        self.assertNotIn("New", header)

    def test_new_run_report_shows_new_count(self):
        run1 = create_run(self.db)
        self.ingest(run1, [listing(str(i)) for i in range(25)])
        complete_run(self.db, run1, listings_new=25)
        run2 = create_run(self.db)
        result = self.ingest(run2, [listing(str(i)) for i in range(26)])
        complete_run(self.db, run2, listings_new=result.new)

        header = self.report_header(run2)
        self.assertIn("| Listings found | 26 |", header)
        self.assertIn("| — New (not seen in earlier runs) | 1 |", header)


if __name__ == "__main__":
    unittest.main()
