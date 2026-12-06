"""
SQLite database layer.
All schema creation and read/write helpers live here.
The pipeline stages never write SQL directly — they call these functions.
"""

import sqlite3
import json
import uuid
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
from typing import Optional


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row   # rows behave like dicts
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def transaction(db_path: str):
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema(db_path: str) -> None:
    """Create all tables if they don't exist. Safe to call on every startup."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with transaction(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id          TEXT PRIMARY KEY,
            started_at      TEXT NOT NULL,
            completed_at    TEXT,
            status          TEXT NOT NULL DEFAULT 'running',
            listings_found  INTEGER DEFAULT 0,
            listings_t1_pass INTEGER DEFAULT 0,
            listings_t2_pass INTEGER DEFAULT 0,
            listings_t3_pass INTEGER DEFAULT 0,
            listings_shortlisted INTEGER DEFAULT 0,
            listings_new    INTEGER,   -- NULL for runs made before this was recorded
            notes           TEXT
        );

        CREATE TABLE IF NOT EXISTS sources (
            source_id       TEXT PRIMARY KEY,
            name            TEXT NOT NULL,
            type            TEXT NOT NULL,
            enabled         INTEGER NOT NULL DEFAULT 1,
            last_success_at TEXT,
            last_error      TEXT,
            last_error_at   TEXT
        );

        """ + _RAW_LISTINGS_DDL.format(table="raw_listings") + """

        CREATE TABLE IF NOT EXISTS enriched_listings (
            listing_id      TEXT PRIMARY KEY REFERENCES raw_listings(listing_id),
            run_id          TEXT NOT NULL REFERENCES runs(run_id),
            latitude        REAL,
            longitude       REAL,
            region          TEXT,
            rural_urban_code TEXT,
            residential_value_psf REAL,
            residential_sample_size INTEGER,
            floor_area_sqm  REAL,
            epc_rating      TEXT,
            is_listed       INTEGER,
            listed_grade    TEXT,
            listed_entry_ref TEXT,
            vat_keyword_flag TEXT,
            t2_status       TEXT NOT NULL DEFAULT 'pending',
            t2_notes        TEXT
        );

        CREATE TABLE IF NOT EXISTS extracted_data (
            listing_id      TEXT PRIMARY KEY REFERENCES enriched_listings(listing_id),
            run_id          TEXT NOT NULL REFERENCES runs(run_id),
            passing_rent_pa INTEGER,
            rent_review_basis TEXT,
            rent_review_next TEXT,
            break_clause_date TEXT,
            lease_start     TEXT,
            lease_expiry    TEXT,
            lease_term_years REAL,
            holding_over    INTEGER,
            wault_years     REAL,
            tenant_name     TEXT,
            tenant_covenant TEXT,
            tenure_type     TEXT,
            location_type   TEXT,
            location_description TEXT,
            vat_elected     INTEGER,
            vat_raw_text    TEXT,
            vat_ambiguous   INTEGER DEFAULT 0,
            brochure_path   TEXT,
            extraction_model TEXT,
            extraction_confidence TEXT,
            t3_status       TEXT NOT NULL DEFAULT 'pending',
            t3_notes        TEXT,
            extraction_error TEXT,
            location_override TEXT   -- why a code check changed the model's location_type
        );

        CREATE TABLE IF NOT EXISTS scores (
            listing_id      TEXT PRIMARY KEY REFERENCES extracted_data(listing_id),
            run_id          TEXT NOT NULL REFERENCES runs(run_id),
            yield_on_guide  REAL,
            yield_on_purchase REAL,
            yield_pass      INTEGER,
            yield_gap       REAL,
            geography_pass  INTEGER,
            vat_pass        INTEGER,
            wault_flag      INTEGER,
            listed_flag     INTEGER,
            location_pass   INTEGER,
            residential_value_pass INTEGER,
            total_score     REAL,
            recommendation  TEXT,
            headline        TEXT,
            opportunity_summary TEXT,
            key_risks       TEXT,    -- JSON array
            uplift_angles   TEXT,    -- JSON array
            dd_flags        TEXT,    -- JSON array
            narrative       TEXT,
            narrative_model TEXT,
            narrative_recommendation TEXT,   -- the model's own view; NULL if failed or not recorded
            t4_status       TEXT NOT NULL DEFAULT 'pending',
            review_status   TEXT DEFAULT 'new',
            reviewed_at     TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_scores_rec ON scores(recommendation);
        """)
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(runs)")}
        if "listings_new" not in columns:
            conn.execute("ALTER TABLE runs ADD COLUMN listings_new INTEGER")
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(extracted_data)")}
        if "extraction_error" not in columns:
            conn.execute("ALTER TABLE extracted_data ADD COLUMN extraction_error TEXT")
        if "location_override" not in columns:
            conn.execute("ALTER TABLE extracted_data ADD COLUMN location_override TEXT")
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(scores)")}
        if "narrative_recommendation" not in columns:
            conn.execute("ALTER TABLE scores ADD COLUMN narrative_recommendation TEXT")

    if _has_old_raw_listings_constraint(db_path):
        _migrate_raw_listings(db_path)

    with transaction(db_path) as conn:
        conn.executescript(_RAW_LISTINGS_INDEXES)


# One row per listing per run: a listing fetched again in a later run gets a
# new row (and listing_id), so earlier runs' results are never overwritten.
_RAW_LISTINGS_DDL = """
        CREATE TABLE IF NOT EXISTS {table} (
            listing_id      TEXT PRIMARY KEY,
            run_id          TEXT NOT NULL REFERENCES runs(run_id),
            source_id       TEXT NOT NULL REFERENCES sources(source_id),
            external_id     TEXT,
            url             TEXT NOT NULL,
            title           TEXT,
            description     TEXT,
            price_pence     INTEGER,
            price_text      TEXT,
            postcode        TEXT,
            address         TEXT,
            property_type_raw TEXT,
            is_auction      INTEGER NOT NULL DEFAULT 0,
            brochure_url    TEXT,
            fetched_at      TEXT NOT NULL,
            t1_status       TEXT NOT NULL DEFAULT 'pending',
            t1_fail_reason  TEXT,
            UNIQUE(run_id, source_id, external_id)
        );
"""

_RAW_LISTINGS_INDEXES = """
        CREATE INDEX IF NOT EXISTS idx_raw_run ON raw_listings(run_id);
        CREATE INDEX IF NOT EXISTS idx_raw_source ON raw_listings(source_id);
        CREATE INDEX IF NOT EXISTS idx_raw_source_ext ON raw_listings(source_id, external_id);
"""


def _has_old_raw_listings_constraint(db_path: str) -> bool:
    """True if raw_listings still allows only one row per listing across all runs."""
    conn = get_connection(db_path)
    try:
        for idx in conn.execute("PRAGMA index_list(raw_listings)").fetchall():
            if not idx["unique"] or idx["origin"] != "u":
                continue
            cols = [c["name"] for c in conn.execute(f"PRAGMA index_info('{idx['name']}')")]
            if cols == ["source_id", "external_id"]:
                return True
        return False
    finally:
        conn.close()


def _migrate_raw_listings(db_path: str) -> None:
    """
    Rebuild raw_listings with UNIQUE(run_id, source_id, external_id).
    SQLite cannot drop a constraint in place, so this follows its documented
    table-rebuild procedure. Every row keeps its listing_id, so links from
    enriched_listings, extracted_data and scores are unchanged.
    """
    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys=OFF")   # cannot change inside a transaction
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DROP TABLE IF EXISTS raw_listings_new")
            conn.execute(_RAW_LISTINGS_DDL.format(table="raw_listings_new"))
            old_cols = [r[1] for r in conn.execute("PRAGMA table_info(raw_listings)")]
            new_cols = {r[1] for r in conn.execute("PRAGMA table_info(raw_listings_new)")}
            cols = ", ".join(c for c in old_cols if c in new_cols)
            conn.execute(f"INSERT INTO raw_listings_new ({cols}) SELECT {cols} FROM raw_listings")
            conn.execute("DROP TABLE raw_listings")
            conn.execute("ALTER TABLE raw_listings_new RENAME TO raw_listings")
            problems = [p for p in conn.execute("PRAGMA foreign_key_check").fetchall()
                        if "raw_listings" in (p[0], p[2])]
            if problems:
                raise sqlite3.IntegrityError(
                    f"raw_listings migration broke {len(problems)} foreign key(s): {problems[:5]}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


# ── Run helpers ──────────────────────────────────────────────────────────────

def create_run(db_path: str) -> str:
    run_id = str(uuid.uuid4())[:8]
    with transaction(db_path) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, started_at) VALUES (?, ?)",
            (run_id, datetime.utcnow().isoformat())
        )
    return run_id


def complete_run(db_path: str, run_id: str, notes: str = None,
                 listings_new: Optional[int] = None) -> None:
    """listings_new: listings not seen in any earlier run (left NULL if unknown)."""
    with transaction(db_path) as conn:
        conn.execute("""
            UPDATE runs SET
                completed_at = ?,
                status = 'complete',
                listings_found = (SELECT COUNT(*) FROM raw_listings WHERE run_id = ?),
                listings_t1_pass = (SELECT COUNT(*) FROM raw_listings WHERE run_id = ? AND t1_status = 'pass'),
                listings_t2_pass = (SELECT COUNT(*) FROM enriched_listings WHERE run_id = ? AND t2_status = 'pass'),
                listings_t3_pass = (SELECT COUNT(*) FROM extracted_data WHERE run_id = ? AND t3_status = 'pass'),
                listings_shortlisted = (SELECT COUNT(*) FROM scores WHERE run_id = ? AND recommendation IN ('pursue', 'monitor')),
                listings_new = ?,
                notes = ?
            WHERE run_id = ?
        """, (datetime.utcnow().isoformat(), run_id, run_id, run_id,
              run_id, run_id, listings_new, notes, run_id))


def get_run(db_path: str, run_id: str) -> Optional[dict]:
    conn = get_connection(db_path)
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def fail_run(db_path: str, run_id: str, error: str) -> None:
    with transaction(db_path) as conn:
        conn.execute(
            "UPDATE runs SET status = 'failed', completed_at = ?, notes = ? WHERE run_id = ?",
            (datetime.utcnow().isoformat(), error, run_id)
        )


# ── Source helpers ────────────────────────────────────────────────────────────

def upsert_sources(db_path: str, sources: list[dict]) -> None:
    with transaction(db_path) as conn:
        for s in sources:
            conn.execute("""
                INSERT INTO sources (source_id, name, type, enabled)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    name = excluded.name,
                    type = excluded.type,
                    enabled = excluded.enabled
            """, (s["id"], s["name"], s.get("type", "unknown"), 1 if s.get("enabled", True) else 0))


def mark_source_success(db_path: str, source_id: str) -> None:
    with transaction(db_path) as conn:
        conn.execute(
            "UPDATE sources SET last_success_at = ?, last_error = NULL WHERE source_id = ?",
            (datetime.utcnow().isoformat(), source_id)
        )


def mark_source_error(db_path: str, source_id: str, error: str) -> None:
    with transaction(db_path) as conn:
        conn.execute(
            "UPDATE sources SET last_error = ?, last_error_at = ? WHERE source_id = ?",
            (error, datetime.utcnow().isoformat(), source_id)
        )


# ── Raw listing helpers ───────────────────────────────────────────────────────

def insert_raw_listing(db_path: str, run_id: str, listing: dict) -> Optional[str]:
    """
    Insert a raw listing for this run. Returns listing_id if inserted, None if
    the run already has this (source_id, external_id). The same listing in an
    earlier run does not count: each run gets its own row.
    """
    listing_id = str(uuid.uuid4())[:12]
    try:
        with transaction(db_path) as conn:
            conn.execute("""
                INSERT INTO raw_listings (
                    listing_id, run_id, source_id, external_id, url,
                    title, description, price_pence, price_text,
                    postcode, address, property_type_raw,
                    is_auction, brochure_url, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                listing_id, run_id, listing["source_id"],
                listing.get("external_id"), listing["url"],
                listing.get("title"), listing.get("description"),
                listing.get("price_pence"), listing.get("price_text"),
                listing.get("postcode"), listing.get("address"),
                listing.get("property_type_raw"),
                1 if listing.get("is_auction") else 0,
                listing.get("brochure_url"),
                datetime.utcnow().isoformat()
            ))
        return listing_id
    except sqlite3.IntegrityError as e:
        if "UNIQUE" in str(e) and "raw_listings.run_id" in str(e):
            return None   # duplicate within this run
        raise             # e.g. unknown source_id: not a duplicate, don't hide it


def mark_listing_auction(db_path: str, listing_id: str) -> None:
    """Flag a listing as an auction once later stages find auction wording."""
    with transaction(db_path) as conn:
        conn.execute(
            "UPDATE raw_listings SET is_auction = 1 WHERE listing_id = ?",
            (listing_id,)
        )


def set_t1_status(db_path: str, listing_id: str, status: str, reason: str = None) -> None:
    with transaction(db_path) as conn:
        conn.execute(
            "UPDATE raw_listings SET t1_status = ?, t1_fail_reason = ? WHERE listing_id = ?",
            (status, reason, listing_id)
        )


def get_t1_passes(db_path: str, run_id: str) -> list[dict]:
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM raw_listings WHERE run_id = ? AND t1_status = 'pass'",
        (run_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Enriched listing helpers ─────────────────────────────────────────────────

def insert_enriched(db_path: str, run_id: str, listing_id: str, data: dict) -> None:
    with transaction(db_path) as conn:
        conn.execute("""
            INSERT OR REPLACE INTO enriched_listings (
                listing_id, run_id, latitude, longitude, region,
                rural_urban_code, residential_value_psf, residential_sample_size,
                floor_area_sqm, epc_rating, is_listed, listed_grade,
                listed_entry_ref, vat_keyword_flag, t2_status, t2_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            listing_id, run_id,
            data.get("latitude"), data.get("longitude"), data.get("region"),
            data.get("rural_urban_code"), data.get("residential_value_psf"),
            data.get("residential_sample_size"), data.get("floor_area_sqm"),
            data.get("epc_rating"), 1 if data.get("is_listed") else 0,
            data.get("listed_grade"), data.get("listed_entry_ref"),
            data.get("vat_keyword_flag"),
            data.get("t2_status", "pass"), data.get("t2_notes")
        ))


def get_t2_passes(db_path: str, run_id: str) -> list[dict]:
    conn = get_connection(db_path)
    rows = conn.execute("""
        SELECT r.*, e.*
        FROM raw_listings r
        JOIN enriched_listings e ON r.listing_id = e.listing_id
        WHERE r.run_id = ? AND e.t2_status = 'pass'
    """, (run_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Extracted data helpers ────────────────────────────────────────────────────

def insert_extracted(db_path: str, run_id: str, listing_id: str, data: dict) -> None:
    with transaction(db_path) as conn:
        conn.execute("""
            INSERT OR REPLACE INTO extracted_data (
                listing_id, run_id, passing_rent_pa, rent_review_basis,
                rent_review_next, break_clause_date, lease_start, lease_expiry,
                lease_term_years, holding_over, wault_years, tenant_name,
                tenant_covenant, tenure_type, location_type, location_description,
                vat_elected, vat_raw_text, vat_ambiguous, brochure_path,
                extraction_model, extraction_confidence, t3_status, t3_notes,
                extraction_error, location_override
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            listing_id, run_id,
            data.get("passing_rent_pa"), data.get("rent_review_basis"),
            data.get("rent_review_next"), data.get("break_clause_date"),
            data.get("lease_start"), data.get("lease_expiry"),
            data.get("lease_term_years"),
            1 if data.get("holding_over") else 0,
            data.get("wault_years"), data.get("tenant_name"),
            data.get("tenant_covenant"), data.get("tenure_type"),
            data.get("location_type"), data.get("location_description"),
            1 if data.get("vat_elected") else (None if data.get("vat_elected") is None else 0),
            data.get("vat_raw_text"),
            1 if data.get("vat_ambiguous") else 0,
            data.get("brochure_path"), data.get("extraction_model"),
            data.get("extraction_confidence"),
            data.get("t3_status", "pass"), data.get("t3_notes"),
            data.get("extraction_error"), data.get("location_override")
        ))


def get_t3_passes(db_path: str, run_id: str) -> list[dict]:
    """
    Listings for Tier 4: Tier 3 passes, and those whose extraction model
    failed (Tier 4 sends these to manual check unless a hard check rejects them).
    """
    conn = get_connection(db_path)
    rows = conn.execute("""
        SELECT r.*, e.*, ex.*
        FROM raw_listings r
        JOIN enriched_listings e ON r.listing_id = e.listing_id
        JOIN extracted_data ex ON r.listing_id = ex.listing_id
        WHERE r.run_id = ? AND ex.t3_status IN ('pass', 'model_failed')
    """, (run_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Score helpers ─────────────────────────────────────────────────────────────

def insert_score(db_path: str, run_id: str, listing_id: str, data: dict) -> None:
    with transaction(db_path) as conn:
        conn.execute("""
            INSERT OR REPLACE INTO scores (
                listing_id, run_id, yield_on_guide, yield_on_purchase,
                yield_pass, yield_gap, geography_pass, vat_pass,
                wault_flag, listed_flag, location_pass, residential_value_pass,
                total_score, recommendation, headline, opportunity_summary,
                key_risks, uplift_angles, dd_flags, narrative,
                narrative_model, narrative_recommendation, t4_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            listing_id, run_id,
            data.get("yield_on_guide"), data.get("yield_on_purchase"),
            1 if data.get("yield_pass") else 0,
            data.get("yield_gap"),
            1 if data.get("geography_pass") else 0,
            data.get("vat_pass"),   # can be None = unknown
            1 if data.get("wault_flag") else 0,
            1 if data.get("listed_flag") else 0,
            1 if data.get("location_pass") else 0,
            1 if data.get("residential_value_pass") else 0,
            data.get("total_score"),
            data.get("recommendation"),
            data.get("headline"),
            data.get("opportunity_summary"),
            json.dumps(data.get("key_risks", [])),
            json.dumps(data.get("uplift_angles", [])),
            json.dumps(data.get("dd_flags", [])),
            data.get("narrative"),
            data.get("narrative_model"),
            data.get("narrative_recommendation"),
            data.get("t4_status", "pass")
        ))


def get_shortlist(db_path: str, run_id: str) -> list[dict]:
    conn = get_connection(db_path)
    rows = conn.execute("""
        SELECT r.listing_id, r.title, r.address, r.postcode, r.price_pence,
               r.price_text, r.url, r.source_id, r.is_auction,
               e.latitude, e.longitude, e.listed_grade, e.residential_value_psf,
               e.epc_rating, ex.passing_rent_pa, ex.wault_years, ex.tenant_name,
               ex.vat_elected, ex.vat_raw_text, ex.vat_ambiguous,
               ex.tenure_type, ex.break_clause_date, ex.lease_expiry,
               ex.location_type, ex.brochure_path, ex.t3_status, ex.extraction_error,
               ex.location_override,
               s.yield_on_guide, s.yield_on_purchase, s.total_score,
               s.recommendation, s.headline, s.opportunity_summary,
               s.key_risks, s.uplift_angles, s.dd_flags, s.narrative,
               s.wault_flag, s.listed_flag,
               e.is_listed, e.vat_keyword_flag, s.vat_pass, s.t4_status
        FROM raw_listings r
        JOIN enriched_listings e ON r.listing_id = e.listing_id
        JOIN extracted_data ex ON r.listing_id = ex.listing_id
        JOIN scores s ON r.listing_id = s.listing_id
        WHERE r.run_id = ? AND s.recommendation IN ('pursue', 'monitor', 'manual_check')
        ORDER BY (s.recommendation = 'manual_check'), s.total_score DESC
    """, (run_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def is_seen_before(db_path: str, source_id: str, external_id: str,
                   exclude_run_id: str = None) -> bool:
    """Check if we've seen this listing in a run (other than exclude_run_id)."""
    conn = get_connection(db_path)
    row = conn.execute("""
        SELECT 1 FROM raw_listings
        WHERE source_id = ? AND external_id = ? AND run_id IS NOT ?
        LIMIT 1
    """, (source_id, external_id, exclude_run_id)).fetchone()
    conn.close()
    return row is not None


def needs_t3_retry(db_path: str, source_id: str, external_id: str,
                   exclude_run_id: str = None) -> bool:
    """
    True if this listing's latest Tier 3 result (in a run other than
    exclude_run_id) is model_failed: --skip-seen then processes it again.
    Runs where the listing never reached Tier 3 (e.g. dry runs) are ignored.
    """
    conn = get_connection(db_path)
    row = conn.execute("""
        SELECT ex.t3_status
        FROM raw_listings r
        JOIN extracted_data ex ON ex.listing_id = r.listing_id
        JOIN runs ru ON ru.run_id = r.run_id
        WHERE r.source_id = ? AND r.external_id = ? AND r.run_id IS NOT ?
        ORDER BY ru.started_at DESC, r.fetched_at DESC
        LIMIT 1
    """, (source_id, external_id, exclude_run_id)).fetchone()
    conn.close()
    return row is not None and row["t3_status"] == "model_failed"
