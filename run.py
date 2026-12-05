#!/usr/bin/env python3
"""
Property search agent — main entry point.

Usage:
    python run.py                          # full run, all enabled sources
    python run.py --sources allsop sdl     # specific sources only
    python run.py --dry-run                # fetch + T1/T2 only, skip LLM
    python run.py --no-skip-seen           # reprocess listings already in the DB
    python run.py --report-only RUN_ID     # regenerate report for a past run
"""

import sys
import io

if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import logging
import argparse
from pathlib import Path

from dotenv import load_dotenv

from utils.config import load_config, criteria_dict
from utils.db import (
    init_schema, create_run, complete_run, fail_run,
    upsert_sources, mark_source_success, mark_source_error,
    set_t1_status,
    insert_enriched, get_t1_passes,
    get_t2_passes,
    insert_score, get_t3_passes,
    get_shortlist, get_run,
    get_connection
)
from pipeline.ingest import IngestResult, describe, ingest_listings
from connectors import build_registry, fetch_from_source
from connectors.base import SearchCriteria
from pipeline.filter import apply_t1_filters
from pipeline.enrich import enrich_listing
from pipeline.extract import MODEL_FAILED, extract_listing, ListingPageFetcher
from pipeline.tiers import (
    T3ModelCalls, apply_narrative, record_t3_result, manual_check_headline,
)
from pipeline.score import NARRATIVE_FAILED, calculate_scores, generate_narrative
from pipeline.report import write_report
from pipeline.llm import LLMClient

load_dotenv()

# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(verbose: bool = False):
    Path("data").mkdir(exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("data/agent.log", encoding="utf-8"),
        ]
    )
    # Quiet noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("pdfminer").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Commercial property search agent")
    p.add_argument("--sources", nargs="+", metavar="SOURCE_ID",
                   help="Only run these source IDs (default: all enabled)")
    p.add_argument("--dry-run", action="store_true",
                   help="Fetch and filter only — skip LLM calls and brochure downloads")
    p.add_argument("--skip-seen", action=argparse.BooleanOptionalAction, default=True,
                   help="Skip listings seen in earlier runs (default: True). "
                        "--no-skip-seen processes them again in this run; "
                        "earlier runs' results are kept")
    p.add_argument("--report-only", metavar="RUN_ID",
                   help="Regenerate the report for an existing run ID")
    p.add_argument("--config", default="config.yaml",
                   help="Path to config file (default: config.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    setup_logging(args.verbose)

    # Load config
    config = load_config(args.config)
    db = config.db_path

    # Ensure DB and directories exist
    init_schema(db)
    Path(config.brochures_dir).mkdir(parents=True, exist_ok=True)
    Path(config.reports_dir).mkdir(parents=True, exist_ok=True)

    # Sync sources to DB
    upsert_sources(db, config.sources)

    # Report-only mode
    if args.report_only:
        _regenerate_report(args.report_only, config)
        return

    # Start run
    run_id = create_run(db)
    logger.info(f"{'='*60}")
    logger.info(f"  Property agent run {run_id} starting")
    logger.info(f"  Dry run: {args.dry_run}")
    logger.info(f"{'='*60}")

    ingest = IngestResult()  # fetched / queued for this run / new across all sources
    truncated_pages = []  # (source_id, url) results pages whose extraction was cut off

    try:
        # Build connector registry and LLM client
        llm_client = LLMClient(config) if not args.dry_run else None
        registry = build_registry(
            llm_client=llm_client,
            config=config,
        )

        # Determine which sources to run
        enabled_sources = [
            s for s in config.sources
            if s.get("enabled", True) and (not args.sources or s["id"] in args.sources)
        ]
        logger.info(f"Running {len(enabled_sources)} source(s): "
                    f"{[s['id'] for s in enabled_sources]}")

        criteria = SearchCriteria(
            price_min_pence   = int(config.search_criteria.price_min * 100),
            price_max_pence   = int(config.search_criteria.price_max * 100),
            price_buffer_pct  = config.search_criteria.price_buffer_pct,
            postcode_prefixes = config.search_criteria.postcode_prefixes,
            property_types    = config.search_criteria.property_types,
            max_results       = config.max_results_per_source,
        )

        # ── FETCH ────────────────────────────────────────────────────────────
        logger.info("\n── Stage: Fetch ─────────────────────────────────────")
        for source in enabled_sources:
            sid = source["id"]
            logger.info(f"Fetching from {sid}...")

            listings = fetch_from_source(sid, criteria, registry)

            extractor = getattr(registry.get(sid), "extractor", None)
            for url in getattr(extractor, "truncated_pages", []):
                truncated_pages.append((sid, url))

            result = ingest_listings(db, run_id, sid, listings, args.skip_seen)
            ingest.add(result)

            if listings:
                mark_source_success(db, sid)
            else:
                mark_source_error(db, sid, "No listings returned")
                logger.warning(f"  {sid}: no listings returned")

            logger.info(f"  {sid}: {describe(result)}")

        if ingest.fetched == 0:
            raise RuntimeError("No listings fetched from any source - check logs")

        logger.info(f"Total: {describe(ingest)}")
        if truncated_pages:
            logger.error(f"{len(truncated_pages)} results page(s) were cut off at the "
                         f"token limit; listings on them may be missing:")
            for sid, url in truncated_pages:
                logger.error(f"  {sid}: {url}")

        # ── TIER 1 ───────────────────────────────────────────────────────────
        logger.info("\n── Stage: Tier 1 filter ─────────────────────────────")
        conn = get_connection(db)
        pending = conn.execute(
            "SELECT * FROM raw_listings WHERE run_id = ? AND t1_status = 'pending'",
            (run_id,)
        ).fetchall()
        conn.close()

        t1_pass = 0
        for row in pending:
            listing = dict(row)
            status, reason = apply_t1_filters(
                listing,
                {
                    "price_min":          config.search_criteria.price_min,
                    "price_max":          config.search_criteria.price_max,
                    "price_buffer_pct":   config.search_criteria.price_buffer_pct,
                    "postcode_prefixes":  config.search_criteria.postcode_prefixes,
                }
            )
            set_t1_status(db, listing["listing_id"], status, reason)
            if status == "pass":
                t1_pass += 1

        logger.info(f"Tier 1: {t1_pass}/{len(pending)} passed")

        # One criteria dict for Tiers 2–4; pipeline code reads rules only from it
        tier_criteria = criteria_dict(config.search_criteria)

        # ── TIER 2 ───────────────────────────────────────────────────────────
        logger.info("\n── Stage: Tier 2 enrichment ─────────────────────────")
        t1_passes = get_t1_passes(db, run_id)
        t2_pass = 0

        for listing in t1_passes:
            lid = listing["listing_id"]
            status, data = enrich_listing(listing, tier_criteria)
            data["t2_status"] = status
            insert_enriched(db, run_id, lid, data)
            if status == "pass":
                t2_pass += 1
            else:
                logger.debug(f"  T2 fail [{lid}]: {data.get('t2_notes')}")

        logger.info(f"Tier 2: {t2_pass}/{len(t1_passes)} passed")

        if args.dry_run:
            logger.info("\nDry run — stopping before Tier 3 (no LLM calls)")
            _print_summary(run_id, ingest, len(pending), t1_pass, t2_pass, 0, 0)
            complete_run(db, run_id, notes="dry-run", listings_new=ingest.new)
            return

        # ── TIER 3 ───────────────────────────────────────────────────────────
        logger.info("\n── Stage: Tier 3 extraction ─────────────────────────")
        t2_passes = get_t2_passes(db, run_id)
        t3_pass = 0
        model_calls = T3ModelCalls()
        page_loads = ListingPageFetcher(
            delay=config.request_delay_seconds,
            max_fetches=config.max_listing_page_fetches,
        )

        for listing in t2_passes:
            lid = listing["listing_id"]
            logger.info(f"  Extracting [{lid}]: {(listing.get('title') or '')[:60]}")

            connector = registry.get(listing.get("source_id"))
            navigator = getattr(connector, "navigator", None)
            page_fetcher = page_loads.for_source(navigator)

            status, data = extract_listing(
                listing,
                llm_client,
                config.llm.extraction_model,
                config.brochures_dir,
                config.user_agent,
                config.request_delay_seconds,
                listing_page_fetcher=page_fetcher,
                criteria=tier_criteria,
            )
            record_t3_result(db, run_id, listing, status, data)
            model_calls.add(data)
            if status == "pass":
                t3_pass += 1
            elif status == MODEL_FAILED:
                logger.info(f"    → T3 model failed, will need manual check: "
                            f"{data.get('extraction_error')}")
            else:
                logger.info(f"    → T3 fail: {data.get('t3_notes')}")

        logger.info(f"Tier 3: {t3_pass}/{len(t2_passes)} passed")
        if model_calls.failures:
            logger.error(f"Tier 3: extraction model failed for {model_calls.failures} of "
                         f"{model_calls.calls} listing(s) — sent to manual check, "
                         f"retried next run. First error: {model_calls.first_error}")
        model_calls.raise_if_all_failed()

        # ── TIER 4 ───────────────────────────────────────────────────────────
        logger.info("\n── Stage: Tier 4 scoring ────────────────────────────")
        t3_passes = get_t3_passes(db, run_id)
        shortlisted = 0
        narratives_failed = 0

        for listing in t3_passes:
            lid = listing["listing_id"]
            scores = calculate_scores(listing, tier_criteria)

            if scores["recommendation"] in ("pursue", "monitor"):
                logger.info(f"  Generating narrative [{lid}]: {(listing.get('title') or '')[:50]}")
                narrative = generate_narrative(
                    listing, scores, llm_client,
                    config.llm.narrative_model,
                    config.llm.narrative_escalation_model,
                    config.llm.escalate_on,
                    max_tokens=config.llm.narrative_max_tokens,
                )
                apply_narrative(scores, narrative, lid)
                if scores.get("t4_status") == NARRATIVE_FAILED:
                    narratives_failed += 1
                shortlisted += 1
            elif scores["recommendation"] == "manual_check":
                scores["headline"] = manual_check_headline(scores)
            else:
                scores["headline"] = "Does not meet criteria"

            insert_score(db, run_id, lid, scores)

        logger.info(f"Tier 4: {shortlisted} shortlisted from {len(t3_passes)}")
        if narratives_failed:
            logger.error(f"Tier 4: narrative failed for {narratives_failed} of "
                         f"{shortlisted} shortlisted listing(s) — see errors above")

        # ── REPORT ───────────────────────────────────────────────────────────
        logger.info("\n── Stage: Report ────────────────────────────────────")
        shortlist = get_shortlist(db, run_id)

        stats = {
            "listings_found":       ingest.queued,
            "listings_new":         ingest.new,
            "listings_t1_pass":     t1_pass,
            "listings_t2_pass":     t2_pass,
            "listings_t3_pass":     t3_pass,
            "listings_shortlisted": shortlisted,
            "narratives_failed":    narratives_failed,
            "extractions_failed":   model_calls.failures,
            "truncated_pages":      truncated_pages,
        }

        report_path = write_report(shortlist, run_id, stats, config.reports_dir)
        complete_run(db, run_id, listings_new=ingest.new)

        _print_summary(run_id, ingest, len(pending), t1_pass, t2_pass, t3_pass, shortlisted)
        logger.info(f"\n✓ Report: {report_path}\n")

    except KeyboardInterrupt:
        logger.warning("\nInterrupted by user")
        fail_run(db, run_id, "Interrupted")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Run failed: {e}")
        fail_run(db, run_id, str(e))
        sys.exit(1)


def _print_summary(run_id, ingest, pending, t1, t2, t3, shortlisted):
    logger.info(f"""
{'='*60}
  Run {run_id} complete
  {'─'*40}
  Fetched:      {ingest.fetched}
  Queued:       {ingest.queued} ({ingest.new} new)
  T1 filter:    {t1}/{pending} passed
  T2 enrich:    {t2}/{t1} passed
  T3 extract:   {t3}/{t2} passed
  Shortlisted:  {shortlisted}
{'='*60}""")


def _regenerate_report(run_id: str, config):
    """Regenerate the markdown report for an existing run."""
    db = config.db_path
    stats = get_run(db, run_id)   # listings_new is None for runs before it was recorded

    if not stats:
        print(f"Run {run_id} not found in database")
        sys.exit(1)

    shortlist = get_shortlist(db, run_id)
    report_path = write_report(shortlist, run_id, stats, config.reports_dir)
    print(f"Report regenerated: {report_path}")


if __name__ == "__main__":
    main()