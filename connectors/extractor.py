"""
Shared LLM extractor for all connectors.
Reads stripped HTML and returns a list of RawListing objects.
"""

import json
import logging
import re

from connectors.base import RawListing
from pipeline.llm import LLMTruncatedError

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """You are extracting property listings from a UK commercial property website.

Source: {source_id}
Page URL: {url}

Extract ALL distinct property listings from the text below.
For each listing return a JSON object with these fields:
- title: string — property name or address
- address: string — full address
- postcode: string — UK postcode if present, e.g. "NG1 1AA", null if not found
- price_pence: integer — guide/asking price in pence (e.g. £350,000 = 35000000), null if POA
- price_text: string — original price text as shown
- description: string — property description
- property_type_raw: string — property type as shown on the page
- is_auction: boolean — true if this is an auction listing
- brochure_url: string — URL to brochure PDF if present, null otherwise
- external_id: string — unique identifier for this listing (numeric ID from URL or page)
- url: string — full URL to the individual listing page

Rules:
- Return a JSON array of listing objects
- If no listings found return []
- Do not include any text, explanation or markdown before or after the JSON
- Extract ALL listings visible on the page, not just the first one
- For price_pence, convert £350,000 to 35000000 (multiply by 100)
- For postcode, extract from address if present
- For external_id, prefer numeric IDs from URLs over generated values

Page text:
{text}
"""


class SharedLLMExtractor:
    """
    Extracts RawListing objects from stripped HTML using an LLM.
    Used by all connectors — no portal-specific logic here.
    """

    def __init__(self, llm_client, model: str, source_id: str):
        self.llm = llm_client
        self.model = model
        self.source_id = source_id
        self.truncated_pages: list[str] = []   # URLs whose extraction was cut off

    def extract_listings(self, text: str, url: str) -> list[RawListing]:
        """
        Send stripped page text to LLM and return list of RawListing objects.
        """
        prompt = EXTRACTION_PROMPT.format(
            source_id=self.source_id,
            url=url,
            text=text[:30000],
        )

        try:
            response = self.llm.extract(prompt, model=self.model)
        except LLMTruncatedError as e:
            return self._truncated_page(e, url)
        except Exception as e:
            logger.error(f"[extractor] [{self.source_id}] Extraction call FAILED for {url}: "
                         f"{type(e).__name__}: {e}. No listings taken from this page.")
            return []

        try:
            logger.debug(f"[extractor] Raw response: {response[:500]}")
            response = re.sub(r"```json|```", "", response).strip()
            items = json.loads(response)

            if not isinstance(items, list):
                logger.warning(f"[extractor] Expected list, got {type(items)}")
                return []

            listings = []
            for item in items:
                listing = self._to_raw_listing(item)
                if listing:
                    listings.append(listing)

            logger.debug(f"[extractor] Extracted {len(listings)} listings from {url}")
            return listings

        except json.JSONDecodeError as e:
            logger.error(f"[extractor] [{self.source_id}] INVALID JSON for {url}: {e}. "
                         f"No listings taken from this page.")
            return []
        except Exception as e:
            logger.error(f"[extractor] [{self.source_id}] Error for {url}: {e}. "
                         f"No listings taken from this page.")
            return []

    def _truncated_page(self, err: LLMTruncatedError, url: str) -> list[RawListing]:
        """
        The reply hit max_tokens, so the JSON array is cut off. Keep the
        listings that came back complete, record the page, and log an error
        that says listings may be missing.
        """
        self.truncated_pages.append(url)
        text = re.sub(r"```json|```", "", err.partial_text).strip()
        items = _complete_array_items(text)
        listings = [l for l in (self._to_raw_listing(i) for i in items) if l]
        logger.error(
            f"[extractor] [{self.source_id}] Results page TRUNCATED: {err.model} hit "
            f"max_tokens={err.max_tokens} ({len(err.partial_text)} chars) for {url}. "
            f"Kept {len(listings)} complete listing(s); any further listings on this "
            f"page are MISSING from this run."
        )
        return listings

    def _to_raw_listing(self, item: dict) -> RawListing | None:
        """Convert LLM output dict to RawListing dataclass."""
        try:
            postcode = item.get("postcode")
            if postcode:
                postcode = postcode.upper().replace(" ", "")

            price_pence = item.get("price_pence")
            if price_pence is not None:
                price_pence = int(price_pence)

            return RawListing(
                source_id         = self.source_id,
                external_id       = str(item.get("external_id") or ""),
                url               = item.get("url") or "",
                title             = item.get("title") or "",
                description       = item.get("description") or "",
                price_pence       = price_pence,
                price_text        = item.get("price_text") or "",
                postcode          = postcode,
                address           = item.get("address") or "",
                property_type_raw = item.get("property_type_raw") or "",
                is_auction        = bool(item.get("is_auction", False)),
                brochure_url      = item.get("brochure_url"),
            )
        except Exception as e:
            logger.debug(f"[extractor] Failed to convert item: {e}")
            return None

def _complete_array_items(text: str) -> list[dict]:
    """The objects that are complete at the start of a cut-off JSON array."""
    decoder = json.JSONDecoder()
    start = text.find("[")
    if start < 0:
        return []
    items, pos = [], start + 1
    while True:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] == "]":
            return items
        try:
            item, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            return items   # the cut-off item
        if isinstance(item, dict):
            items.append(item)
