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
from typing import Callable

from pipeline.llm import LLMRefusalError, LLMTruncatedError
from utils.vat import as_tristate, togc_sentence, vat_action, vat_text_check

logger = logging.getLogger(__name__)

# t3_status for a listing whose model call failed or gave nothing usable.
# Code checks still ran; Tier 4 sends it to manual check (or rejects it).
MODEL_FAILED = "model_failed"


class ExtractionModelError(Exception):
    """The extraction model call failed, or its reply had nothing usable."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)

# Extraction prompt — returned as JSON
EXTRACTION_PROMPT = """You are extracting structured data from a UK commercial property sales brochure.

Extract the following fields and return them as a single valid JSON object.
If a field cannot be found, use null.
Do not include any text, explanation, or markdown before or after the JSON.

Fields to extract:
- passing_rent_pa: integer — annual rent in £ currently being paid by a tenant
  under an existing lease or tenancy (e.g. 24000). Use null if the property is
  vacant, unlet, or "to let", and never use an asking, quoting or "offered to
  let" rent, an ERV, or an estimated or reversionary rent as passing rent.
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
- vat_elected: boolean or null — whether VAT is charged on the property or its price.
  true if the property is opted to tax / elected for VAT, or the document says VAT
  is applicable, payable or chargeable on the property or price (e.g. a "VAT"
  heading followed by "Applicable"). This includes where the sale is expected to
  be treated as a TOGC (transfer of a going concern): that still means true.
  false only if it says VAT is not applicable, not payable, not elected / not
  opted, or the property is exempt. Ignore VAT on fees, buyer's premiums,
  service charges or rent. null if VAT on the property is not mentioned.
- vat_raw_text: string — exact text mentioning VAT on the property, including any
  heading and its value (e.g. "VAT: Applicable ...") and any TOGC wording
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
    listing_page_fetcher: Callable[[str], str | None] | None = None,
    criteria: dict | None = None,
) -> tuple[str, dict]:
    """
    Download brochure and extract structured data.

    listing_page_fetcher: optional callable (url -> html or None). When there
    is no brochure, the listing's detail page is fetched with it and its text
    is added to the extraction input.

    criteria: the run's criteria dict; its VAT rules decide what happens when
    VAT is elected (defaults in utils/vat.py if missing).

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
        page_text, page_reason = _fetch_listing_page_text(listing, listing_page_fetcher)
        if page_text:
            text = text + "\n" + page_text
            logger.info(f"[t3] {listing['listing_id']}: listing page: added {len(page_text)} chars")
        else:
            logger.info(f"[t3] {listing['listing_id']}: listing page: none added — {page_reason}")
            _add_note(data, f"listing page not used: {page_reason}")
        data["brochure_path"] = None
    else:
        logger.info(f"[t3] {listing['listing_id']}: listing page: none added — brochure found, page not fetched")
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

    # 5 — LLM extraction. If it fails, the code checks below still run, but
    # the listing can't pass Tier 3: it ends as model_failed.
    model_error = None
    data["extraction_model"] = extraction_model
    try:
        extracted = _llm_extract(text, llm_client, extraction_model, listing.get("listing_id"))
        truncated = extracted.pop("extraction_truncated", False)
        data.update(extracted)
        if truncated:
            _add_note(data, "LLM extraction truncated at token limit")
        data["extraction_confidence"] = extracted.get("confidence", "low")
    except ExtractionModelError as e:
        model_error = e.reason
    except Exception as e:   # anything unexpected in parsing counts as a failure too
        model_error = f"extraction error: {type(e).__name__}: {e}"
    if model_error:
        logger.error(f"[t3] [{listing['listing_id']}] Extraction model FAILED: {model_error}")
        data["extraction_confidence"] = "low"
        data["extraction_error"] = model_error
        _add_note(data, f"LLM extraction failed: {model_error}")

    # 5b — Passing rent must be rent paid under an existing lease
    _guard_passing_rent(data, text, listing.get("listing_id"))

    # 5c — Auction: keep the connector's flag, or detect sale-by-auction wording
    data["is_auction"] = bool(listing.get("is_auction")) or _is_auction_text(text)

    # 5d — VAT from the text itself, not relying on the model
    _vat_text_override(data, text, listing.get("listing_id"))

    # 6 — VAT elected: follow the configured rule for this sale type
    action = vat_action(criteria, data["is_auction"], data.get("vat_elected"))
    sale = "Auction" if data["is_auction"] else "Private treaty"
    if action == "reject":
        _add_note(data, f"{sale} property confirmed VAT elected in brochure")
        return "fail", data
    status = MODEL_FAILED if model_error else "pass"
    if action == "manual_check":
        _add_note(data, f"{sale} property VAT elected — manual check")

    # 7 — Location type: flag for review rather than reject
    if data.get("location_type") == "city_centre":
        note = "CHECK LOCATION: classified as city_centre"
        _add_note(data, note)
        logger.warning(f"[t3] {listing['listing_id']}: {note}")

    return status, data


# ── Listing page, auction and passing-rent checks ────────────────────────────

# Wording that says the property is being sold at auction. Each pattern needs
# words about the sale, so an agent name like "Auction Estates Ltd" doesn't match.
AUCTION_PATTERNS = [
    r"\bpublic auction\b",
    r"\bfor sale by (?:public |online )?auction\b",
    r"\bmethod of sale\s*:?\s*auction\b",
    r"\b(?:offered|sold|to be sold|to be offered)\s+(?:for sale\s+)?(?:at|by|via)\s+"
    r"(?:public |online )?auction\b",
    r"\bauction date\b",
    r"\blot (?:number|no\.?)\b",
]

# Wording that says the property is vacant or being offered to let
NOT_LET_PATTERN = r"\b(?:to let|vacant|unlet|asking rent|quoting rent)\b"


# Text that means we got a bot-check or error page instead of the listing
BLOCK_PAGE_MARKERS = [
    "access denied", "are you a robot", "verify you are human",
    "verify you are a human", "captcha", "unusual traffic",
    "pardon our interruption", "just a moment", "request blocked",
    "attention required", "403 forbidden", "404 not found",
    "page not found", "enable javascript and cookies",
]

# Headings that start sections not about this listing: other properties, or
# Rightmove's stations / agent / disclaimer block. Page text from the first of
# these onwards is dropped, so it can't reach the model or the auction check.
# A heading only counts as a line of its own (so a link such as "See similar
# properties" doesn't), and only after the listing's own description.
CUT_HEADINGS_EXACT = [
    "similar properties", "similar commercial properties", "other properties",
    "you may also like", "you might also like", "people also viewed",
    "nearby properties", "recently viewed", "nearest stations",
]
# These are followed by a name on the same line, e.g. "More properties from Bond Wolfe"
CUT_HEADINGS_PREFIX = [
    "more properties from", "more from this agent", "properties near",
]

# Card-description sentences shorter than this are too generic to locate
# the listing's own description on the page.
MIN_ANCHOR_CHARS = 30


# Page text shorter than this (after cutting other-property sections) is not
# real listing content: e.g. only the page title, or a page not yet rendered.
MIN_PAGE_TEXT_CHARS = 300


class ListingPageFetcher:
    """
    Rate-limits and caps listing-page loads for one run.
    Waits `delay` seconds before every load and allows at most
    `max_fetches` loads (failed ones count). Never raises.
    After each call, last_reason says why no page came back (None if one did).
    """

    def __init__(self, delay: float, max_fetches: int, sleep=time.sleep):
        self.delay = delay
        self.max_fetches = max_fetches
        self.sleep = sleep
        self.count = 0
        self.last_reason = None
        self._cap_logged = False

    def fetch(self, fetch_fn: Callable[[str], str | None], url: str,
              error_source=None) -> str | None:
        """Load one page. error_source may have a last_error saying why it returned None."""
        if self.count >= self.max_fetches:
            self.last_reason = f"per-run cap of {self.max_fetches} listing-page loads reached"
            if not self._cap_logged:
                logger.warning(
                    f"[t3] Listing-page cap reached ({self.max_fetches} per run) — "
                    "remaining listings use their card text only"
                )
                self._cap_logged = True
            return None
        self.count += 1
        self.sleep(self.delay)
        try:
            html = fetch_fn(url)
        except Exception as e:
            logger.warning(f"[t3] Listing page fetch failed for {url}: {e}")
            self.last_reason = f"load failed: {e}"
            return None
        if html:
            self.last_reason = None
        else:
            self.last_reason = getattr(error_source, "last_error", None) or "no page returned"
        return html

    def for_source(self, navigator):
        """A fetcher for extract_listing using navigator.fetch_listing_page, or None."""
        fetch_fn = getattr(navigator, "fetch_listing_page", None)
        if fetch_fn is None:
            return None
        return _SourcePageFetcher(self, fetch_fn, navigator)


class _SourcePageFetcher:
    """Callable url -> html or None, with last_reason from its ListingPageFetcher."""

    def __init__(self, owner: ListingPageFetcher, fetch_fn, navigator):
        self.owner = owner
        self.fetch_fn = fetch_fn
        self.navigator = navigator

    def __call__(self, url: str) -> str | None:
        return self.owner.fetch(self.fetch_fn, url, error_source=self.navigator)

    @property
    def last_reason(self):
        return self.owner.last_reason


def _add_note(data: dict, note: str) -> None:
    """Append to t3_notes rather than overwrite it."""
    data["t3_notes"] = f"{data['t3_notes']}; {note}" if data.get("t3_notes") else note


def _fetch_listing_page_text(
    listing: dict,
    fetcher: Callable[[str], str | None] | None,
) -> tuple[str, str | None]:
    """
    Fetch the listing's detail page and return (text, reason).
    text is "" when no usable page text was found, and reason then says why.
    """
    url = listing.get("url")
    if not url:
        return "", "listing has no URL"
    if not fetcher:
        return "", "no listing-page fetcher for this source"
    try:
        html = fetcher(url)
    except Exception as e:
        logger.warning(f"[t3] Listing page fetch failed for {url}: {e}")
        return "", f"load failed: {e}"
    if not html:
        return "", getattr(fetcher, "last_reason", None) or "no page returned"

    from connectors.navigator import strip_html
    full_text = strip_html(html)
    text, heading = _drop_other_properties(full_text, listing)
    problem = _listing_page_problem(text, listing)
    if problem:
        detail = f"stripped page {len(full_text)} chars"
        if heading:
            detail += f", cut at '{heading}' to {len(text)} chars"
        reason = f"{problem} ({detail})"
        logger.warning(f"[t3] {listing.get('listing_id')}: listing page not used: {reason}: {url}")
        return "", reason
    if heading:
        logger.info(
            f"[t3] {listing.get('listing_id')}: listing page cut at '{heading}' "
            f"({len(full_text)} -> {len(text)} chars)"
        )
    return text, None


def _drop_other_properties(text: str, listing: dict | None = None) -> tuple[str, str | None]:
    """
    Cut page text at the first section heading not about this listing;
    return (text, heading). Only headings on a line of their own count, and
    only after the start of the listing's own description when that can be
    found on the page.
    """
    start = _description_start(text, listing or {})
    offset = 0
    for line in text.split("\n"):
        if offset >= start and _is_cut_heading(line):
            heading = line.strip().rstrip(":").strip().lower()
            return text[:offset].rstrip(), heading
        offset += len(line) + 1
    return text, None


def _is_cut_heading(line: str) -> bool:
    norm = re.sub(r"\s+", " ", line).strip().rstrip(":").strip().lower()
    return norm in CUT_HEADINGS_EXACT or any(norm.startswith(h) for h in CUT_HEADINGS_PREFIX)


def _description_start(text: str, listing: dict) -> int:
    """
    Character offset in text where the listing's own description starts: the
    earliest place any card-description sentence appears (case and whitespace
    ignored). Sentences that are just the listing's title or address are
    skipped, as those also appear in the page title at the top.
    0 if none is found, so headings anywhere count.
    """
    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s or "").strip().rstrip(".…").strip().lower()

    names = [n for n in (norm(listing.get("title")), norm(listing.get("address"))) if n]

    norm_chars, index_map = [], []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if prev_space:
                continue
            norm_chars.append(" ")
            prev_space = True
        else:
            norm_chars.append(ch.lower())
            prev_space = False
        index_map.append(i)
    norm_text = "".join(norm_chars)

    positions = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n", listing.get("description") or ""):
        sentence = norm(sentence)
        if len(sentence) < MIN_ANCHOR_CHARS:
            continue
        if any(sentence in n or n in sentence for n in names):
            continue
        i = norm_text.find(sentence)
        if i >= 0:
            positions.append(index_map[i])
    return min(positions) if positions else 0


def _listing_page_problem(text: str, listing: dict) -> str | None:
    """Why the page text can't be trusted as this listing's page, or None."""
    if not text.strip():
        return "empty page text"
    text_lower = text.lower()
    if any(m in text_lower for m in BLOCK_PAGE_MARKERS):
        return "looks like a block or error page"
    if len(text.strip()) < MIN_PAGE_TEXT_CHARS:
        return f"only {len(text.strip())} chars of page text"

    # The page must name this listing: its postcode or the first part of its title
    postcode = re.sub(r"\s", "", listing.get("postcode") or "").upper()
    if postcode and postcode in re.sub(r"\s", "", text).upper():
        return None
    name = (listing.get("title") or "").split(",")[0].strip().lower()
    if len(name) >= 5 and name in text_lower:
        return None
    return "page doesn't mention this listing"


def _is_auction_text(text: str) -> bool:
    """True if the text says the property is being sold at auction."""
    text_lower = (text or "").lower()
    return any(re.search(p, text_lower) for p in AUCTION_PATTERNS)


def _vat_text_override(data: dict, text: str, listing_id: str | None = None) -> None:
    """
    Check the extraction text for VAT wording without the model. Elected
    wording sets vat_elected to True when the model said null or false (never
    the other way round). Matched VAT text and any TOGC sentence are added to
    vat_raw_text if the model left them out.
    """
    finding = vat_text_check(text)
    if finding.status == "elected" and as_tristate(data.get("vat_elected")) is not True:
        logger.info(
            f"[t3] {listing_id}: vat_elected set True from listing text "
            f"(model said {data.get('vat_elected')!r}): {finding.evidence!r}"
        )
        data["vat_elected"] = True
        _add_note(data, f"VAT elected from listing text: '{finding.evidence}'")

    raw = data.get("vat_raw_text") or ""
    for extra in (finding.evidence if finding.status == "elected" else None,
                  togc_sentence(text)):
        if not extra or _norm_ws(extra) in _norm_ws(raw):
            continue
        if raw and _norm_ws(raw) in _norm_ws(extra):
            raw = extra                      # model kept only part of it
        else:
            raw = f"{raw} | {extra}" if raw else extra
    data["vat_raw_text"] = raw or None


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _guard_passing_rent(data: dict, text: str, listing_id: str | None = None) -> None:
    """
    Drop passing_rent_pa when the text says the property is vacant or to let
    and no tenant was extracted: the figure is then an asking rent, not rent
    paid under an existing lease.
    """
    if data.get("passing_rent_pa") is None or data.get("tenant_name"):
        return
    if re.search(NOT_LET_PATTERN, (text or "").lower()):
        logger.info(
            f"[t3] {listing_id}: dropped passing_rent_pa {data['passing_rent_pa']} "
            "(no tenant, text says vacant/to let)"
        )
        data["passing_rent_pa"] = None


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

def _llm_extract(text: str, llm_client, model: str, listing_id: str | None = None) -> dict:
    """
    Call the LLM and parse the JSON response.
    Raises ExtractionModelError when the call fails or the reply has no
    usable field. A truncated reply that still yields fields is returned with
    extraction_truncated set.
    """
    prompt = EXTRACTION_PROMPT.format(brochure_text=text[:10000])
    logger.debug(f"[t3] Sending {len(prompt)} chars to LLM")

    try:
        response = llm_client.extract(prompt, model=model)
    except LLMTruncatedError as e:
        logger.error(
            f"[t3] [{listing_id}] Extraction TRUNCATED: {e.model} hit max_tokens="
            f"{e.max_tokens} ({len(e.partial_text)} chars). Using the fields that "
            f"came back complete only."
        )
        clean = re.sub(r"```(?:json)?", "", e.partial_text).strip()
        data = _partial_json_extract(clean)
        if not _has_fields(data):
            raise ExtractionModelError(
                "reply truncated at token limit with no usable fields") from e
        data["extraction_truncated"] = True
        return data
    except LLMRefusalError as e:
        raise ExtractionModelError(
            f"model declined the request (category={e.category})") from e
    except Exception as e:
        raise ExtractionModelError(f"model call failed: {type(e).__name__}: {e}") from e

    response = response or ""
    logger.debug(f"[t3] LLM response ({len(response)} chars): {response}")

    # Strip markdown fences if present
    clean = re.sub(r"```(?:json)?", "", response).strip()
    if not clean:
        raise ExtractionModelError("model returned an empty reply")

    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError as e:
        logger.warning(f"[t3] JSON parse failed: {e}\nResponse: {clean[:200]}")
        # Try to extract partial data
        data = _partial_json_extract(clean)
        if not _has_fields(data):
            raise ExtractionModelError(
                f"model reply is not valid JSON and has no usable fields "
                f"(starts {clean[:60]!r})")
        return data
    if not isinstance(parsed, dict):
        raise ExtractionModelError(
            f"model reply is JSON {type(parsed).__name__}, not an object")
    if not parsed:
        raise ExtractionModelError("model reply is an empty JSON object")
    return parsed


def _has_fields(data: dict) -> bool:
    """True if partial extraction recovered anything beyond its default confidence."""
    return any(k != "confidence" for k in data)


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
