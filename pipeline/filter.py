"""
Step 1 — Hard exclusion gates.
All checks are deterministic. No LLM, no external API calls.
"""

import re
import logging
from utils.postcode import postcode_prefix

logger = logging.getLogger(__name__)

INCLUDE_TYPE_KEYWORDS = [
    # Retail
    "retail", "shop", "shopping", "showroom", "supermarket",
    "a1 ", "a2 ", "a3 ", "e class", "use class e",
    
    # Mixed use
    "mixed use", "mixed-use",
    "ground floor retail", "ground floor commercial",
    "retail and residential", "commercial and residential",
    "flat above", "maisonette above", "apartment above",
    
    # Other commercial
    "office", "offices",
    "restaurant", "café", "cafe", "takeaway",
    "pub", "public house", "bar",
    "hotel", "guest house",
    "leisure",
    
    # Investment language (only meaningful with commercial context)
    "commercial investment",
    "freehold investment",
    "ground rent investment",
]

# Keywords that strongly suggest non-target types — these cause a hard fail
EXCLUDE_TYPE_KEYWORDS = [
    "industrial", "warehouse", "logistics",
    "car wash", "petrol station",
    "agricultural", "farmland", "paddock",
    "development site", "land only",
    "sold prior", "postponed", "withdrawn",
]

# Residential-only keywords — excluded unless commercial context present
RESIDENTIAL_KEYWORDS = [
    "house", "bungalow", "dwelling", "hmo",
    "apartment", "bedsit", "garage",
    "flat", "maisonette",
]

# Commercial context overrides residential keywords
COMMERCIAL_CONTEXT_KEYWORDS = [
    "retail", "shop", "commercial", "mixed use",
    "mixed-use", "ground floor", "investment",
    "tenanted", "freehold investment",
]


def apply_t1_filters(listing: dict, criteria: dict) -> tuple[str, str | None]:
    """
    Apply all Step 1 filters to a raw listing.

    Args:
        listing:  dict from raw_listings table
        criteria: search_criteria section from config

    Returns:
        (status, reason) where status is 'pass' or 'fail'
    """

    # 1 — Price check
    price_result = _check_price(listing, criteria)
    if price_result:
        return "fail", price_result

    # 2 — Property type keyword check
    type_result = _check_type(listing)
    if type_result:
        return "fail", type_result

    # 3 — Postcode prefix check (geography rough pass)
    geo_result = _check_postcode_prefix(listing, criteria)
    if geo_result:
        return "fail", geo_result

    return "pass", None


def _check_price(listing: dict, criteria: dict) -> str | None:
    price = listing.get("price_pence")

    if price is None:
        return None  # POA — keep for review

    buffer = criteria.get("price_buffer_pct", 5) / 100
    min_p = int(criteria["price_min"] * 100 * (1 - buffer))
    max_p = int(criteria["price_max"] * 100 * (1 + buffer))

    if price < min_p:
        return f"Price £{price//100:,} below minimum £{min_p//100:,}"
    if price > max_p:
        return f"Price £{price//100:,} above maximum £{max_p//100:,}"
    return None


def _check_type(listing: dict) -> str | None:
    combined = (
        (listing.get("title") or "") + " " +
        (listing.get("description") or "") + " " +
        (listing.get("property_type_raw") or "")
    ).lower()

    # Hard exclude — no exceptions
    for kw in EXCLUDE_TYPE_KEYWORDS:
        if kw in combined:
            return f"Excluded property type keyword: '{kw}'"

    # Residential keywords — excluded unless commercial context present
    has_commercial = any(kw in combined for kw in COMMERCIAL_CONTEXT_KEYWORDS)
    for kw in RESIDENTIAL_KEYWORDS:
        if kw in combined and not has_commercial:
            return f"Excluded property type keyword: '{kw}'"

    # Must match at least one target type keyword
    if not any(kw in combined for kw in INCLUDE_TYPE_KEYWORDS):
        return "No target property type keywords found"

    return None


def _check_postcode_prefix(listing: dict, criteria: dict) -> str | None:
    postcode = listing.get("postcode")
    if not postcode:
        return None  # No postcode — keep for Tier 2

    prefix = postcode_prefix(postcode)
    allowed = [p.upper() for p in criteria.get("postcode_prefixes", [])]

    if prefix and allowed and prefix not in allowed:
        return f"Postcode prefix '{prefix}' not in target area {allowed}"

    return None