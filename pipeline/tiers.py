"""
Small steps run.py performs between tiers, kept here so they can be tested
without importing run.py.
"""

import logging

from utils.db import insert_extracted, mark_listing_auction

logger = logging.getLogger(__name__)


def record_t3_result(db: str, run_id: str, listing: dict, status: str, data: dict) -> None:
    """
    Store a Tier 3 result. If extraction found the listing is an auction,
    flag it on the raw listing first, so Tier 4 applies the auction rules.
    """
    lid = listing["listing_id"]
    if data.get("is_auction") and not listing.get("is_auction"):
        mark_listing_auction(db, lid)
        logger.info("    → Marked as auction from listing text")
    data["t3_status"] = status
    insert_extracted(db, run_id, lid, data)


def manual_check_headline(scores: dict) -> str:
    reasons = scores.get("manual_check_reasons") or []
    return "Needs manual check: " + ("; ".join(reasons) if reasons else "see details")
