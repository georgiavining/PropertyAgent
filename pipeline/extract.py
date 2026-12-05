"""
Step 3 — Document extraction.
Downloads the brochure PDF and uses an LLM to extract structured financial
and legal data. This is the most expensive step — only runs on Tier 2 passes.
"""

import re
import json
import time
import logging
import requests
import pdfplumber
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

# Extraction prompt — returned as JSON
EXTRACTION_PROMPT = """You are extracting structured data from a UK commercial property sales brochure.

Extract the following fields and return them as a single valid JSON object.
If a field cannot be found, use null.
Do not include any text, explanation, or markdown before or after the JSON.

Fields to extract:
- passing_rent_pa: integer — annual passing rent in £ (e.g. 24000)
- rent_review_basis: string — e.g. "upward only open market", "RPI linked"
- rent_review_next: string — date or description e.g. "June 2026"
- break_clause_date: string — date tenant or landlord can break
- lease_start: string — lease commencement date
- lease_expiry: string — lease expiry date
- lease_term_years: float — total term in years
- holding_over: boolean — is tenant currently holding over?
- wault_years: float — weighted average unexpired lease term in years
- tenant_name: string — trading name of tenant(s)
- tenant_covenant: string — one of "national", "regional", "local", "unknown"
- tenure_type: string — one of "freehold", "leasehold", "long_leasehold"
- location_type: string — one of "market_town", "suburban_parade", "city_centre", "out_of_town", "village", "unknown"
- location_description: string — agent's own description of the location
- vat_elected: boolean or null — true if property is opted to tax, null if not mentioned
- vat_raw_text: string — exact sentence(s) mentioning VAT from the document
- vat_ambiguous: boolean — true if VAT status is mentioned but unclear
- confidence: string — one of "high", "medium", "low"

Brochure text:
{brochure_text}
"""

LOCATION_TYPE_KEYWORDS = {
    "city_centre": ["city centre", "city center", "town centre", "town center",
                    "prime retail", "high street"],
    "market_town": ["market town", "market place", "historic town"],
    "suburban_parade": ["parade", "local centre", "district centre",
                        "suburban", "neighbourhood"],
    "out_of_town": ["out of town", "retail park", "business park",
                    "edge of town", "out-of-town"],
    "village": ["village", "rural"],
}


# ── Main extraction function ──────────────────────────────────────────────────

def extract_listing(
    listing: dict,
    llm_client,
    extraction_model: str,
    brochures_dir: str,
    user_agent: str,
    request_delay: float = 1.5,
) -> tuple[str, dict]:
    """
    Download brochure and extract structured data.

    Returns:
        (status, extracted_data_dict)
    """
    data = {}

    # 1 — Get brochure URL (from listing page if not already known)
    brochure_url = listing.get("brochure_url")
    if not brochure_url:
        brochure_url = _find_brochure_url(
            listing["url"], user_agent, request_delay
        )

    if not brochure_url:
        # No brochure found — extract what we can from the listing description
        logger.info(f"[t3] No brochure for {listing['listing_id']} — using description only")
        text = (listing.get("description") or "") + "\n" + (listing.get("title") or "")
        data["brochure_path"] = None
    else:
        # 2 — Download the brochure
        local_path = _download_brochure(
            brochure_url, listing["listing_id"], brochures_dir, user_agent
        )
        data["brochure_path"] = str(local_path) if local_path else None

        # 3 — Extract text
        if local_path and local_path.exists():
            text = _extract_pdf_text(local_path)
        else:
            text = listing.get("description") or ""

    if not text.strip():
        return "fail", {"t3_notes": "No text available for extraction"}

    # 4 — Quick keyword checks before LLM call
    quick_data = _quick_keyword_extract(text, listing)
    data.update(quick_data)

    # 5 — LLM extraction
    try:
        extracted = _llm_extract(text, llm_client, extraction_model)
        data.update(extracted)
        data["extraction_model"] = extraction_model
        data["extraction_confidence"] = extracted.get("confidence", "low")
    except Exception as e:
        logger.warning(f"[t3] LLM extraction failed for {listing['listing_id']}: {e}")
        data["extraction_model"] = extraction_model
        data["extraction_confidence"] = "low"
        data["t3_notes"] = f"LLM extraction failed: {e}"

    # 6 — VAT hard check for auction properties
    if listing.get("is_auction") and data.get("vat_elected") is True:
        return "fail", {
            **data,
            "t3_notes": "Auction property confirmed VAT elected in brochure"
        }

    # 7 — Location type: flag for review rather than reject
    if data.get("location_type") == "city_centre":
        note = "CHECK LOCATION: classified as city_centre"
        data["t3_notes"] = f"{data['t3_notes']}; {note}" if data.get("t3_notes") else note
        logger.warning(f"[t3] {listing['listing_id']}: {note}")

    return "pass", data


# ── Brochure URL discovery ─────────────────────────────────────────────────────

def _find_brochure_url(listing_url: str, user_agent: str, delay: float) -> str | None:
    """Fetch the listing page and look for a PDF brochure link."""
    time.sleep(delay)
    try:
        resp = requests.get(
            listing_url,
            headers={"User-Agent": user_agent},
            timeout=10
        )
        if resp.status_code != 200:
            return None

        from bs4 import BeautifulSoup
        soup = BeautifulSoup(resp.text, "lxml")

        # Look for PDF links
        for a in soup.select("a[href]"):
            href = a.get("href", "")
            text = a.get_text(strip=True).lower()
            if href.endswith(".pdf") or "brochure" in text or "particulars" in text:
                if href.startswith("http"):
                    return href
                elif href.startswith("/"):
                    from urllib.parse import urlparse
                    parsed = urlparse(listing_url)
                    return f"{parsed.scheme}://{parsed.netloc}{href}"

        return None
    except Exception as e:
        logger.debug(f"[t3] Could not find brochure at {listing_url}: {e}")
        return None


# ── PDF download ──────────────────────────────────────────────────────────────

def _download_brochure(
    url: str,
    listing_id: str,
    brochures_dir: str,
    user_agent: str
) -> Path | None:
    """Download a brochure PDF and return the local path."""
    dir_path = Path(brochures_dir)
    dir_path.mkdir(parents=True, exist_ok=True)

    # Derive a clean filename
    filename_part = re.sub(r"[^a-zA-Z0-9]", "_", url.split("/")[-1].split("?")[0])[:50]
    local_path = dir_path / f"{listing_id}_{filename_part}.pdf"

    if local_path.exists():
        logger.debug(f"[t3] Brochure already downloaded: {local_path}")
        return local_path

    try:
        resp = requests.get(
            url,
            headers={"User-Agent": user_agent},
            timeout=30,
            stream=True
        )
        if resp.status_code != 200:
            logger.warning(f"[t3] Brochure download failed ({resp.status_code}): {url}")
            return None

        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info(f"[t3] Downloaded brochure: {local_path.name}")
        return local_path

    except Exception as e:
        logger.warning(f"[t3] Brochure download error: {e}")
        return None


# ── PDF text extraction ───────────────────────────────────────────────────────

RELEVANT_KEYWORDS = [
    "lease", "tenancy", "rent", "vat", "elected", "opted",
    "break", "wault", "expiry", "covenant", "freehold",
    "leasehold", "tenure", "holding over", "void",
]


def _extract_pdf_text(path: Path) -> str:
    """
    Extract text from PDF. Returns the most relevant pages
    to keep token count manageable.
    """
    try:
        with pdfplumber.open(path) as pdf:
            all_pages = []
            relevant_pages = []

            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                all_pages.append(text)
                if any(kw in text.lower() for kw in RELEVANT_KEYWORDS):
                    relevant_pages.append(text)

            # Always include first 2 pages (usually summary/key terms)
            combined = "\n\n---PAGE BREAK---\n\n".join(
                all_pages[:2] + relevant_pages
            )

            # Cap at ~12,000 chars to keep within token budget
            return combined[:12000]

    except Exception as e:
        logger.warning(f"[t3] PDF extraction failed for {path}: {e}")
        return ""


# ── Quick keyword extraction (no LLM) ────────────────────────────────────────

def _quick_keyword_extract(text: str, listing: dict) -> dict:
    """Extract obvious data points with regex before the LLM call."""
    text_lower = text.lower()
    data = {}

    # Holding over
    if re.search(r"holding over|holdover|holds? over", text_lower):
        data["holding_over"] = True

    # Freehold / leasehold tenure
    if re.search(r"\bfreehold\b", text_lower):
        data["tenure_type"] = "freehold"
    elif re.search(r"\blong leasehold\b", text_lower):
        data["tenure_type"] = "long_leasehold"
    elif re.search(r"\bleasehold\b", text_lower):
        data["tenure_type"] = "leasehold"

    # Location type from keywords
    for loc_type, keywords in LOCATION_TYPE_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            data["location_type"] = loc_type
            break

    return data


# ── LLM extraction ────────────────────────────────────────────────────────────

def _llm_extract(text: str, llm_client, model: str) -> dict:
    """Call the LLM and parse the JSON response."""
    prompt = EXTRACTION_PROMPT.format(brochure_text=text[:10000])
    logger.debug(f"[t3] Sending {len(prompt)} chars to LLM")

    response = llm_client.extract(prompt, model=model)
    logger.debug(f"[t3] LLM response ({len(response)} chars): {response}")

    # Strip markdown fences if present
    clean = re.sub(r"```(?:json)?", "", response).strip()

    try:
        return json.loads(clean)
    except json.JSONDecodeError as e:
        logger.warning(f"[t3] JSON parse failed: {e}\nResponse: {clean[:200]}")
        # Try to extract partial data
        return _partial_json_extract(clean)


def _partial_json_extract(text: str) -> dict:
    """Last-resort extraction of individual fields when JSON is malformed."""
    data = {"confidence": "low"}

    # Try to find rent
    m = re.search(r'"passing_rent_pa"\s*:\s*(\d+)', text)
    if m:
        data["passing_rent_pa"] = int(m.group(1))

    # Try to find VAT
    m = re.search(r'"vat_elected"\s*:\s*(true|false|null)', text)
    if m:
        val = m.group(1)
        data["vat_elected"] = True if val == "true" else (False if val == "false" else None)

    return data
