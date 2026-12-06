"""
Dashboard data: reads the pipeline's SQLite database read-only and turns its
rows into plain strings for display. No Streamlit here, so it can be tested
on its own.

Rules:
- Every value for display is a string; a missing one is UNKNOWN, never blank.
- Some columns store 0 for "unknown" (is_listed, holding_over, is_auction,
  yield_pass, listed_flag): a 0 there is shown as UNKNOWN, never "No".
- Pursue / monitor is "confirmed" only when the narrative succeeded and its
  own recommendation, as stored, matches the rating.
- Listing and model text is untrusted: callers show it as plain text and
  link only what safe_url() returns.
- The search criteria get no section of their own. Stored rejection reasons
  are shown as stored, and can quote a limit.

A property is a (source_id, external_id) pair. Runs skip listings seen in an
earlier run, so a property's latest row can come from an older run: its
"last processed" time says when.
"""

import sqlite3
from pathlib import Path
from urllib.parse import urlsplit

from utils import display
from utils.statuses import MODEL_FAILED
from utils.prices import format_price

UNKNOWN = "Unknown"
DEFAULT_HEADING = "Property dashboard"

# Rating keys, in display order
PURSUE, MONITOR, MANUAL_CHECK = "pursue", "monitor", "manual_check"
NOT_ASSESSED, REJECTED = "not_assessed", "rejected"
RATINGS = [PURSUE, MONITOR, MANUAL_CHECK, NOT_ASSESSED, REJECTED]
DEFAULT_RATINGS = [r for r in RATINGS if r != REJECTED]
RATING_LABELS = {
    PURSUE: "Pursue", MONITOR: "Monitor", MANUAL_CHECK: "Manual check",
    NOT_ASSESSED: "Not assessed", REJECTED: "Rejected",
    "pass": "Pass",   # a narrative's own recommendation
}

# Stage a listing was rejected at, and the column holding the stored reason
_REJECTED_AT = [
    ("t1_status", "Tier 1 (listing filter)", "t1_fail_reason"),
    ("t2_status", "Tier 2 (enrichment checks)", "t2_notes"),
    ("t3_status", "Tier 3 (brochure extraction)", "t3_notes"),
]
_NOT_MET = "Does not meet criteria"   # run.py's headline for every scoring rejection

TABLE_COLUMNS = ["New", "Score", "Rating", "Address", "Price", "Type", "Warnings"]
SORT_KEYS = ["Score", "Rating", "Price", "Address"]

# Columns read from each table. A column the database lacks (an older schema)
# is read as NULL, so it shows as UNKNOWN; the database is never migrated.
_COLUMNS = {
    ("raw_listings", "r"): [
        "listing_id", "run_id", "source_id", "external_id", "url", "title", "description",
        "price_pence", "price_text", "postcode", "address", "property_type_raw",
        "is_auction", "brochure_url", "fetched_at", "t1_status", "t1_fail_reason",
    ],
    ("runs", "ru"): ["started_at", "notes"],
    ("sources", "src"): ["name"],
    ("enriched_listings", "e"): [
        "latitude", "region", "residential_value_psf", "floor_area_sqm",
        "epc_rating", "is_listed", "listed_grade", "vat_keyword_flag", "t2_status", "t2_notes",
    ],
    ("extracted_data", "ex"): [
        "passing_rent_pa", "rent_review_basis", "break_clause_date", "lease_expiry",
        "holding_over", "wault_years", "tenant_name", "tenure_type", "location_type",
        "location_description", "vat_elected", "vat_raw_text", "vat_ambiguous",
        "brochure_path", "extraction_model", "extraction_confidence", "t3_status",
        "t3_notes", "extraction_error", "location_override",
    ],
    ("scores", "s"): [
        "yield_on_guide", "yield_on_purchase", "yield_pass", "geography_pass",
        "vat_pass", "wault_flag", "listed_flag", "location_pass",
        "residential_value_pass", "total_score", "recommendation", "headline",
        "opportunity_summary", "key_risks", "uplift_angles", "dd_flags", "narrative",
        "narrative_model", "narrative_recommendation", "t4_status",
    ],
}
_RENAMED = {
    ("sources", "name"): "source_name",
    ("runs", "started_at"): "run_started_at",
    ("runs", "notes"): "run_notes",
}
_JOINS = {
    "runs": "LEFT JOIN runs ru ON ru.run_id = r.run_id",
    "sources": "LEFT JOIN sources src ON src.source_id = r.source_id",
    "enriched_listings": "LEFT JOIN enriched_listings e ON e.listing_id = r.listing_id",
    "extracted_data": "LEFT JOIN extracted_data ex ON ex.listing_id = r.listing_id",
    "scores": "LEFT JOIN scores s ON s.listing_id = r.listing_id",
}


# ── Database access ──────────────────────────────────────────────────────────

def connect_readonly(db_path) -> sqlite3.Connection:
    """Open the database read-only. Raises FileNotFoundError if it is missing."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _table_columns(conn, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}


def _select(conn, where: str) -> str:
    fields, joins = [], []
    for (table, alias), wanted in _COLUMNS.items():
        present = _table_columns(conn, table)
        if table != "raw_listings" and present:
            joins.append(_JOINS[table])
        for col in wanted:
            name = _RENAMED.get((table, col), col)
            fields.append(f"{alias}.{col} AS {name}" if col in present else f"NULL AS {name}")
    return f"SELECT {', '.join(fields)} FROM raw_listings r {' '.join(joins)} WHERE {where}"


def _order(rec: dict) -> tuple:
    """Oldest first: run start, then fetch time (as utils.db.needs_t3_retry)."""
    return (rec.get("run_started_at") or "", rec.get("fetched_at") or "")


def _is_dry_run(rec: dict) -> bool:
    return rec.get("run_notes") == "dry-run"


def _property_key(rec: dict) -> tuple:
    return (rec.get("source_id"), rec.get("external_id"))


def format_time(value) -> str:
    """A stored ISO time (UTC) as 'YYYY-MM-DD HH:MM UTC', or UNKNOWN."""
    if not value:
        return UNKNOWN
    return str(value).replace("T", " ")[:16] + " UTC"


def list_runs(conn) -> list[dict]:
    """Runs, newest first, each with a label for the run picker."""
    if not _table_columns(conn, "runs"):
        return []
    rows = conn.execute("""
        SELECT run_id, started_at, status, notes,
               (SELECT COUNT(*) FROM raw_listings r WHERE r.run_id = runs.run_id) AS listings
        FROM runs ORDER BY started_at DESC
    """).fetchall()
    runs = []
    for row in rows:
        run = dict(row)
        status = run["status"] or UNKNOWN
        if run.get("notes") == "dry-run":
            status += ", dry run"
        run["label"] = (f"{format_time(run['started_at'])} — {run['run_id']} "
                        f"({status}, {run['listings']} listings)")
        runs.append(run)
    return runs


def latest_run(conn) -> dict | None:
    """The newest run that recorded any listings, or None."""
    return next((r for r in list_runs(conn) if r["listings"]), None)


def _all_records(conn) -> list[dict]:
    return [dict(r) for r in conn.execute(_select(conn, "1 = 1"))]


def _annotate(records: list[dict], every_row: list[dict], newest_run_id) -> list[dict]:
    """
    Add first_seen_run_id, is_new and runs_seen to records, from every row
    in the database. A dry run counts as seeing a property, as in
    utils.db.is_seen_before.
    """
    history = {}
    for row in sorted(every_row, key=_order):
        entry = history.setdefault(_property_key(row), {"first": row["run_id"], "runs": set()})
        entry["runs"].add(row["run_id"])
    for rec in records:
        entry = history.get(_property_key(rec), {"first": rec["run_id"], "runs": {rec["run_id"]}})
        rec["first_seen_run_id"] = entry["first"]
        rec["is_new"] = newest_run_id is not None and entry["first"] == newest_run_id
        rec["runs_seen"] = len(entry["runs"])
    return records


def latest_records(conn) -> list[dict]:
    """
    The latest row for each property across all runs. A dry run stops before
    extraction and scoring, so its row is used only for a property that no
    full run has processed.
    """
    every_row = _all_records(conn)
    latest = {}
    for row in sorted(every_row, key=_order):
        key = _property_key(row)
        current = latest.get(key)
        if current is None or _is_dry_run(current) or not _is_dry_run(row):
            latest[key] = row
    newest = latest_run(conn)
    return _annotate(list(latest.values()), every_row, newest and newest["run_id"])


def run_records(conn, run_id: str) -> list[dict]:
    """Every listing in one run, rejected ones included."""
    records = [dict(r) for r in conn.execute(_select(conn, "r.run_id = ?"), (run_id,))]
    newest = latest_run(conn)
    return _annotate(records, _all_records(conn), newest and newest["run_id"])


def get_record(conn, listing_id: str) -> dict | None:
    row = conn.execute(_select(conn, "r.listing_id = ?"), (listing_id,)).fetchone()
    if row is None:
        return None
    newest = latest_run(conn)
    return _annotate([dict(row)], _all_records(conn), newest and newest["run_id"])[0]


# ── Ratings ──────────────────────────────────────────────────────────────────

def rating(rec: dict) -> str:
    """The rating key: one of RATINGS."""
    value = rec.get("recommendation")
    if value in (PURSUE, MONITOR, MANUAL_CHECK):
        return value
    if value == "pass":
        return REJECTED
    if value is None and rejected_at(rec):
        return REJECTED
    return NOT_ASSESSED


def rejected_at(rec: dict) -> str | None:
    """The stage a listing was rejected at, or None if it was not rejected."""
    for column, stage, _ in _REJECTED_AT:
        if rec.get(column) == "fail":
            return stage
    if rec.get("recommendation") == "pass":
        return "Scoring"
    return None


def rejection_reason(rec: dict) -> str | None:
    """Why a rejected listing was rejected, from what is stored; None if not rejected."""
    for column, _, reason_column in _REJECTED_AT:
        if rec.get(column) == "fail":
            return text(rec.get(reason_column))
    if rec.get("recommendation") != "pass":
        return None
    if rec.get("t4_status") == "failed_hard_check":
        # These columns store 0 only for a real fail (unknown passes)
        failed = []
        if rec.get("geography_pass") == 0:
            failed.append("outside the target area")
        if rec.get("vat_pass") == 0:
            failed.append("VAT elected, rejected by the VAT rule")
        if rec.get("residential_value_pass") == 0:
            failed.append("residential values nearby below the minimum")
        if failed:
            return "Failed a hard check: " + "; ".join(failed)
    headline = (rec.get("headline") or "").strip()
    if headline == _NOT_MET and rec.get("total_score") is not None:
        return f"Score too low ({rec['total_score']:.1f}/100)"
    # Older rows: the narrative could overrule the score; its headline says why
    return text(headline)


def _label(value) -> str:
    if value is None:
        return UNKNOWN
    return RATING_LABELS.get(value, str(value))


def not_confirmed_reason(rec: dict) -> str | None:
    """
    For a pursue / monitor listing, why its rating is not confirmed, or None
    if it is. Other ratings are never confirmed, so they have no reason.
    """
    rec_value = rec.get("recommendation")
    if rec_value not in (PURSUE, MONITOR):
        return None
    if rec.get("t3_status") == MODEL_FAILED:
        return "extraction failed"
    if display.narrative_failed(rec):
        return "automated assessment failed"
    if not (rec.get("narrative") or "").strip():
        return "no narrative stored"
    view = rec.get("narrative_recommendation")
    if view is None:
        return "narrative's own rating not recorded"
    if view != rec_value:
        return f"narrative says {_label(view)}"
    return None


def is_confirmed(rec: dict) -> bool:
    return rec.get("recommendation") in (PURSUE, MONITOR) and not_confirmed_reason(rec) is None


def rating_label(rec: dict) -> str:
    key = rating(rec)
    label = RATING_LABELS[key]
    if key in (PURSUE, MONITOR) and not is_confirmed(rec):
        return f"{label} — not confirmed ({not_confirmed_reason(rec)})"
    return label


def rating_counts(records: list[dict]) -> dict[str, int]:
    """Listings per rating key, every key present, in RATINGS order."""
    counts = {key: 0 for key in RATINGS}
    for rec in records:
        counts[rating(rec)] += 1
    return counts


def filter_records(records: list[dict], ratings) -> list[dict]:
    wanted = set(ratings)
    return [r for r in records if rating(r) in wanted]


def sort_records(records: list[dict], key: str = "Score", descending: bool = True) -> list[dict]:
    """Sort by one of SORT_KEYS. Unknown values always go last."""
    def value(rec):
        if key == "Score":
            return rec.get("total_score")
        if key == "Price":
            return rec.get("price_pence")
        if key == "Rating":
            return RATINGS.index(rating(rec))
        if key == "Address":
            return (rec.get("address") or "").strip().lower() or None
        raise ValueError(f"Unknown sort key: {key}")

    known = [r for r in records if value(r) is not None]
    unknown = [r for r in records if value(r) is None]
    return sorted(known, key=value, reverse=descending) + unknown


# ── Formatting ───────────────────────────────────────────────────────────────

def page_heading(client_name, title) -> str:
    """The page heading from config: never UNKNOWN."""
    title = (title or "").strip() or DEFAULT_HEADING
    client = (client_name or "").strip()
    return f"{title} · {client}" if client else title


def text(value) -> str:
    """A stored value as display text: UNKNOWN if missing or blank."""
    if value is None:
        return UNKNOWN
    result = str(value).strip()
    return result or UNKNOWN


def _pct(value) -> str:
    return UNKNOWN if value is None else f"{value * 100:.1f}%"


def _price(pence) -> str:
    return UNKNOWN if pence is None else format_price(pence)


def _title_case(value) -> str:
    if not value or value == "unknown":
        return UNKNOWN
    return str(value).replace("_", " ").title()


def _address(rec: dict) -> str:
    address = (rec.get("address") or "").strip()
    postcode = (rec.get("postcode") or "").strip()
    if postcode and postcode.replace(" ", "").upper() not in address.replace(" ", "").upper():
        address = f"{address}, {postcode}" if address else postcode
    return address or UNKNOWN


def _score(rec: dict) -> str:
    score = rec.get("total_score")
    return UNKNOWN if score is None else f"{score:.1f}"


def _yes_or_unknown(value, yes: str = "Yes") -> str:
    """For columns that store 0 when the value was unknown."""
    return yes if value else UNKNOWN


def _location_known(rec: dict) -> bool:
    # Scoring passes any type but city_centre, "unknown" included
    return rec.get("location_type") not in (None, "", "unknown")


def _check(value, known: bool) -> str:
    """A pass / fail check result; UNKNOWN if its input was not known."""
    if value is None or not known:
        return UNKNOWN
    return "Passed" if value else "Failed"


def safe_url(url) -> str | None:
    """The URL if it is http(s) with a host and no spaces or control characters."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    return url


# ── Warnings and checks ──────────────────────────────────────────────────────

def _property_warning(kind: str, detail) -> tuple[str, str]:
    """(short, long) text for a utils.display warning."""
    if kind == display.SHORT_LEASE:
        return ("Short lease / holding over",
                "Short lease / holding over — uplift thesis required")
    if kind == display.LISTED:
        grade = detail or UNKNOWN
        return (f"Listed building (Grade {grade})",
                f"Listed building (Grade {grade}) — consent requirements apply")
    if kind == display.VAT_TOGC:
        return ("VAT elected — TOGC expected",
                f'VAT elected — TOGC expected. The listing says: "{detail}" '
                "Confirm the TOGC conditions with the legal pack")
    if kind == display.VAT_ELECTED:
        return ("VAT elected", "VAT elected — confirm VAT treatment")
    if kind == display.VAT_UNCLEAR:
        said = f' The listing says: "{detail}"' if detail else ""
        return ("VAT position unclear", f"VAT position unclear.{said} Check the legal pack")
    if kind == display.VAT_KEYWORD:
        return ("VAT election wording in listing",
                "VAT election wording in listing text — confirm before bidding at auction")
    if kind == display.VAT_UNCONFIRMED:
        return ("VAT status unconfirmed (auction)",
                "VAT status unconfirmed — confirm before bidding at auction")
    raise ValueError(f"Unknown warning kind: {kind}")


def _scored(rec: dict) -> bool:
    """True if Tier 4 scored the listing. The warning rules read extracted
    data, so a listing that never got that far has no warnings to give."""
    return rec.get("recommendation") is not None


def _check_items(rec: dict) -> list[tuple[str, str]]:
    """
    Every check except the narrative's own due-diligence flags, as
    (short, long) pairs: the table shows the short text, the investigation
    page the long one, so the two always list the same checks.
    """
    items = []
    headline = rec.get("headline") or ""
    prefix = "Needs manual check: "
    manual = []
    if rec.get("recommendation") == MANUAL_CHECK and headline.startswith(prefix):
        manual = [r.strip() for r in headline[len(prefix):].split(";") if r.strip()]
        items += [(reason, reason) for reason in manual]

    if (rec.get("t3_status") == MODEL_FAILED
            and not any(r.startswith("Tier 3 extraction failed") for r in manual)):
        items.append(("Extraction failed",
                      f"Extraction model call failed ({text(rec.get('extraction_error'))}) — "
                      "lease, rent and tenant figures were not extracted"))
    if display.narrative_failed(rec):
        items.append(("Automated assessment unavailable",
                      "Automated assessment unavailable — review the listing manually"))
    rec_value = rec.get("recommendation")
    view = rec.get("narrative_recommendation")
    if rec_value in (PURSUE, MONITOR) and not display.narrative_failed(rec):
        if view is None:
            items.append(("Narrative rating not recorded",
                          "The narrative's own rating was not recorded for this run — "
                          "read the narrative before relying on the rating"))
        elif view != rec_value:
            contradiction = f"Narrative says {_label(view)}, score says {_label(rec_value)}"
            items.append((contradiction, contradiction))
    if rec.get("location_override"):
        items.append(("Location type changed by a code check",
                      "Location type changed from city centre by a code check: "
                      + text(rec["location_override"])))
    items += [_property_warning(kind, detail) for kind, detail in display.property_warnings(rec)]
    return items


def _narrative_checks(rec: dict) -> list[str]:
    return [text(flag) for flag in display.parse_json_list(rec.get("dd_flags"))]


def warnings(rec: dict) -> list[str] | None:
    """Short warnings for the table; None if the listing was not scored."""
    if not _scored(rec):
        return None
    found = [short for short, _ in _check_items(rec)]
    flags = len(_narrative_checks(rec))
    if flags:
        found.append(f"+{flags} narrative check{'s' if flags != 1 else ''}")
    return found


def checks_needed(rec: dict) -> list[str] | None:
    """Checks still needed; None if the listing was not scored.
    An empty list does not mean none are needed."""
    if not _scored(rec):
        return None
    return [long for _, long in _check_items(rec)] + _narrative_checks(rec)


# ── Views ────────────────────────────────────────────────────────────────────

def _warnings_cell(found: list[str] | None) -> str:
    if found is None:
        return f"{UNKNOWN} (not scored)"
    return "; ".join(found) or "None recorded"


def table_rows(records: list[dict]) -> list[dict]:
    """One row per record: listing_id plus TABLE_COLUMNS, all strings."""
    return [{
        "listing_id": rec["listing_id"],
        "New":      "New" if rec.get("is_new") else "Seen",
        "Score":    _score(rec),
        "Rating":   rating_label(rec),
        "Address":  _address(rec),
        "Price":    _price(rec.get("price_pence")),
        "Type":     text(rec.get("property_type_raw")),
        "Warnings": _warnings_cell(warnings(rec)),
    } for rec in records]


def _facts(rec: dict) -> list[tuple[str, str]]:
    listed = UNKNOWN
    if rec.get("is_listed"):
        listed = f"Yes — Grade {text(rec.get('listed_grade'))}"
    wault = rec.get("wault_years")
    rent = rec.get("passing_rent_pa")
    psf = rec.get("residential_value_psf")
    sqm = rec.get("floor_area_sqm")
    return [
        ("Guide price", _price(rec.get("price_pence"))),
        ("Price as listed", text(rec.get("price_text"))),
        ("Property type", text(rec.get("property_type_raw"))),
        ("Size", UNKNOWN if sqm is None else f"{sqm:,.0f} sq m"),
        ("Auction", _yes_or_unknown(rec.get("is_auction"))),
        ("Tenure", _title_case(rec.get("tenure_type"))),
        ("Tenant", text(rec.get("tenant_name"))),
        ("Passing rent (pa)", UNKNOWN if rent is None else format_price(rent * 100)),
        ("Lease expiry", text(rec.get("lease_expiry"))),
        ("Break clause", text(rec.get("break_clause_date"))),
        ("Rent review basis", text(rec.get("rent_review_basis"))),
        ("WAULT", UNKNOWN if wault is None else f"{wault:.1f} years"),
        ("Holding over", _yes_or_unknown(rec.get("holding_over"))),
        ("EPC rating", text(rec.get("epc_rating"))),
        ("Listed building", listed),
        ("VAT", display.vat_str(rec, unknown=UNKNOWN)),
        ("Location type", _title_case(rec.get("location_type"))),
        ("Region", text(rec.get("region"))),
        ("Residential value nearby (£/sq ft)", UNKNOWN if psf is None else f"£{psf:,.0f}"),
        ("Source", text(rec.get("source_name") or rec.get("source_id"))),
    ]


def split_facts(facts: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[str]]:
    """(known facts, names of unknown ones)."""
    known = [(label, value) for label, value in facts if value != UNKNOWN]
    unknown = [label for label, value in facts if value == UNKNOWN]
    return known, unknown


def _score_details(rec: dict) -> list[tuple[str, str]]:
    details = []
    stage = rejected_at(rec)
    if stage:
        details += [("Rejected at", stage), ("Rejection reason", rejection_reason(rec))]
    if rec.get("recommendation") == MANUAL_CHECK:
        details.append(("Scoring note", text(rec.get("headline"))))
    if rec.get("recommendation") in (PURSUE, MONITOR):
        details.append(("Narrative's own rating", _label(rec.get("narrative_recommendation"))))
    yield_known = rec.get("yield_on_purchase") is not None
    wault_known = rec.get("wault_years") is not None
    if rec.get("wault_flag"):
        short_lease = "Flagged"
    elif rec.get("wault_flag") is not None and wault_known:
        short_lease = "Not flagged"
    else:
        short_lease = UNKNOWN
    details += [
        ("Points breakdown", f"{UNKNOWN} (not stored by the pipeline)"),
        ("Yield on guide price", _pct(rec.get("yield_on_guide"))),
        ("Yield on purchase (guide −25%)", _pct(rec.get("yield_on_purchase"))),
        ("Yield target", _check(rec.get("yield_pass"), yield_known)),
        ("Geography check", _check(rec.get("geography_pass"), rec.get("latitude") is not None)),
        ("VAT check", _check(rec.get("vat_pass"), True)),
        ("Location type check", _check(rec.get("location_pass"), _location_known(rec))),
        ("Residential value check", _check(rec.get("residential_value_pass"),
                                           rec.get("residential_value_psf") is not None)),
        ("Short lease flag", short_lease),
        ("Listed building flag", _yes_or_unknown(rec.get("listed_flag"), "Flagged")),
    ]
    return details


def _narrative(rec: dict) -> dict:
    rec_value = rec.get("recommendation")
    failed = display.narrative_failed(rec)
    headline = rec.get("headline") or ""
    if failed:
        prefix = "Automated assessment unavailable: "
        reason = headline[len(prefix):] if headline.startswith(prefix) else UNKNOWN
        status = f"Automated assessment failed ({reason}). Figures come from structured data only."
    elif rec_value not in (PURSUE, MONITOR):
        status = "No narrative: only pursue and monitor listings get one."
    elif (rec.get("narrative") or "").strip():
        status = None
    else:
        status = "No narrative stored."
    has_text = status is None
    return {
        "status": status,
        "headline": text(headline) if has_text else None,
        "summary": text(rec.get("opportunity_summary")) if has_text else None,
        "narrative": text(rec.get("narrative")) if has_text else None,
        "key_risks": [text(r) for r in display.parse_json_list(rec.get("key_risks"))],
        "uplift_angles": [text(u) for u in display.parse_json_list(rec.get("uplift_angles"))],
    }


def _what_was_read(rec: dict) -> list[tuple[str, str]]:
    return [
        ("Listing URL", text(rec.get("url"))),
        ("Brochure URL", text(rec.get("brochure_url"))),
        ("Brochure saved at", text(rec.get("brochure_path"))),
        ("Extraction model", text(rec.get("extraction_model"))),
        ("Extraction confidence", text(rec.get("extraction_confidence"))),
        ("VAT wording found", text(rec.get("vat_raw_text"))),
        ("Location wording found", text(rec.get("location_description"))),
        ("Narrative model", text(rec.get("narrative_model"))),
        ("Run", text(rec.get("run_id"))),
    ]


def listing_detail(conn, listing_id: str) -> dict | None:
    """Everything the investigation page shows, or None if no such listing."""
    rec = get_record(conn, listing_id)
    if rec is None:
        return None
    known, unknown = split_facts(_facts(rec))
    runs = rec["runs_seen"]
    return {
        "listing_id": rec["listing_id"],
        "address": _address(rec),
        "rating": rating_label(rec),
        "rating_key": rating(rec),
        "score": UNKNOWN if rec.get("total_score") is None else f"{rec['total_score']:.1f} / 100",
        "confirmed": is_confirmed(rec),
        "not_confirmed_reason": not_confirmed_reason(rec),
        "last_processed": format_time(rec.get("fetched_at")),
        "runs_seen": f"seen in {runs} run{'s' if runs != 1 else ''}",
        "source_url": safe_url(rec.get("url")),
        "checks": checks_needed(rec),
        "facts": known,
        "unknown_facts": unknown,
        "narrative": _narrative(rec),
        "score_details": _score_details(rec),
        "read": _what_was_read(rec),
        "listing_text": text(rec.get("description")),
        "brochure_url": safe_url(rec.get("brochure_url")),
    }
