"""
Ingest — stores fetched listings in raw_listings for this run.

Every fetched listing gets its own row in the run (unless skip_seen drops ones
seen in earlier runs), so each run processes everything it fetched without
touching earlier runs' rows. Counts distinguish what was queued for this run
from what is genuinely new.

skip_seen never drops a listing whose latest Tier 3 extraction model call
failed: it is queued again so the extraction is retried.
"""

import hashlib
import logging
from dataclasses import dataclass

from utils.db import insert_raw_listing, is_seen_before, needs_t3_retry

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    fetched: int = 0
    queued: int = 0          # rows inserted for this run
    new: int = 0             # queued and not seen in any earlier run
    skipped_seen: int = 0    # dropped because skip_seen was on
    retried: int = 0         # seen before, queued again: last extraction model call failed
    duplicates: int = 0      # same listing twice in this run's fetch
    derived_ids: int = 0     # listings with no external ID from the source

    def add(self, other: "IngestResult") -> None:
        for field in self.__dataclass_fields__:
            setattr(self, field, getattr(self, field) + getattr(other, field))


def _norm(value) -> str:
    return " ".join(str(value or "").split()).lower()


def derive_external_id(listing: dict, used: set) -> str:
    """
    An ID for a listing the source gave none for: its URL, or a hash of title
    and price if there is no URL. If that ID is already taken in this fetch by
    another ID-less listing, the hash (then a counter) is added, so two
    listings without IDs are both kept.
    """
    url = (listing.get("url") or "").strip()
    price = listing.get("price_pence")
    if price is None:
        price = _norm(listing.get("price_text"))
    digest = hashlib.sha1(
        f"{_norm(listing.get('title'))}|{price}".encode("utf-8")).hexdigest()[:16]
    hashed = f"hash:{digest}"

    candidates = [url, f"{url}#{hashed}"] if url else [hashed]
    for candidate in candidates:
        if candidate not in used:
            return candidate
    n = 2
    while f"{candidates[-1]}#{n}" in used:
        n += 1
    return f"{candidates[-1]}#{n}"


def ingest_listings(db: str, run_id: str, source_id: str, listings,
                    skip_seen: bool) -> IngestResult:
    """Insert one source's fetched listings into raw_listings for run_id."""
    result = IngestResult(fetched=len(listings))
    derived_used: set = set()

    for listing in listings:
        data = listing.to_dict() if hasattr(listing, "to_dict") else dict(listing)
        data["source_id"] = source_id
        label = (data.get("title") or data.get("url") or "untitled")[:60]

        external_id = str(data.get("external_id") or "").strip()
        if not external_id:
            external_id = derive_external_id(data, derived_used)
            derived_used.add(external_id)
            result.derived_ids += 1
            logger.warning(f"  {source_id}: listing has no external ID, "
                           f"using {external_id!r} ({label})")
        data["external_id"] = external_id

        seen = is_seen_before(db, source_id, external_id, exclude_run_id=run_id)
        retry = False
        if seen and skip_seen:
            retry = needs_t3_retry(db, source_id, external_id, exclude_run_id=run_id)
            if not retry:
                result.skipped_seen += 1
                continue

        if insert_raw_listing(db, run_id, data) is None:
            result.duplicates += 1
            logger.warning(f"  {source_id}: duplicate in this run skipped, "
                           f"external ID {external_id!r} ({label})")
            continue

        result.queued += 1
        if retry:
            result.retried += 1
            logger.info(f"  {source_id}: retrying {external_id!r}: last extraction "
                        f"model call failed ({label})")
        if not seen:
            result.new += 1

    return result


def describe(result: IngestResult) -> str:
    parts = [f"{result.fetched} fetched", f"{result.queued} queued",
             f"{result.new} new"]
    if result.queued != result.new:
        parts.append(f"{result.queued - result.new} seen before, reprocessed")
    if result.retried:
        parts.append(f"{result.retried} retried after a failed extraction")
    if result.skipped_seen:
        parts.append(f"{result.skipped_seen} seen before, skipped")
    if result.duplicates:
        parts.append(f"{result.duplicates} duplicate(s) skipped")
    if result.derived_ids:
        parts.append(f"{result.derived_ids} without source ID")
    return ", ".join(parts)
