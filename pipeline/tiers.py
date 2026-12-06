"""
Small steps run.py performs between tiers, kept here so they can be tested
without importing run.py.
"""

import logging
from dataclasses import dataclass

from utils.statuses import NARRATIVE_FAILED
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


@dataclass
class T3ModelCalls:
    """Counts Tier 3 extraction model calls in a run, to catch a run where all fail."""
    calls: int = 0
    failures: int = 0
    first_error: str | None = None

    def add(self, data: dict) -> None:
        """Count one extract_listing result. Listings that never reached the model don't count."""
        if not data.get("extraction_model"):
            return
        self.calls += 1
        error = data.get("extraction_error")
        if error:
            self.failures += 1
            if self.first_error is None:
                self.first_error = error

    def raise_if_all_failed(self) -> None:
        """Raise RuntimeError if at least one call was made and every one failed."""
        if self.calls and self.failures == self.calls:
            raise RuntimeError(
                f"Tier 3: all {self.calls} extraction model call(s) failed. "
                f"First error: {self.first_error}. "
                f"Check ANTHROPIC_API_KEY and llm.extraction_model in config.yaml. "
                f"These listings will be retried on the next run."
            )


def manual_check_headline(scores: dict) -> str:
    reasons = scores.get("manual_check_reasons") or []
    return "Needs manual check: " + ("; ".join(reasons) if reasons else "see details")


def apply_narrative(scores: dict, narrative: dict, listing_id: str = "?") -> dict:
    """
    Merge a narrative into the scores. The score-based recommendation stands:
    the model's own view is logged when it differs and stored as
    narrative_recommendation, so a contradiction can be shown later.
    A failed narrative carries t4_status 'narrative_failed', which the report
    shows as unassessed; its recommendation is the score's own, copied by
    narrative_failed(), so nothing is stored for it.
    """
    narrative = dict(narrative)
    llm_view = narrative.pop("recommendation", None)
    failed = narrative.get("t4_status") == NARRATIVE_FAILED
    scores["narrative_recommendation"] = None if failed else llm_view
    if not failed and llm_view and llm_view != scores.get("recommendation"):
        logger.warning(f"  [{listing_id}] LLM suggests '{llm_view}', "
                       f"scoring says '{scores.get('recommendation')}'")
    scores.update(narrative)
    return scores
