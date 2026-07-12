"""
EIG Property Auctions connector.
eigpropertyauctions.co.uk aggregates auction listings from 600+ UK
auction houses into a single searchable static HTML catalogue.
No JavaScript rendering needed — plain requests works fine.
Covers Allsop, SDL, Acuitus, iamsold and hundreds of regional auctioneers.
"""

import re
import time
import logging
import requests
from bs4 import BeautifulSoup

from .base import BaseConnector, SearchCriteria, RawListing
from utils.prices import parse_price

logger = logging.getLogger(__name__)

BASE_URL = "https://www.eigpropertyauctions.co.uk"

# East Midlands counties — EIG uses county-level URLs
COUNTIES = [
    "nottinghamshire",
    "derbyshire",
    "leicestershire",
    "lincolnshire",
    "northamptonshire",
    "rutland",
]

# EIG property type filter values
# "All Commercial" covers retail, mixed use, ground rents etc.
COMMERCIAL_TYPE = "2"   # All Commercial in EIG's filter

# Results per page on EIG
RESULTS_PER_PAGE = 20


class EIGConnector(BaseConnector):
    source_id   = "eig"
    source_name = "EIG Property Auctions"

    def __init__(self, user_agent: str, delay: float = 1.5):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-GB,en;q=0.5",
        })
        self.delay = delay

    def fetch_listings(self, criteria: SearchCriteria) -> list[RawListing]:
        results = []
        seen_ids = set()

        for county in COUNTIES:
            if len(results) >= criteria.max_results:
                break
            try:
                batch = self._fetch_county(county, criteria)
                for listing in batch:
                    if listing.external_id not in seen_ids:
                        seen_ids.add(listing.external_id)
                        results.append(listing)
                logger.info(f"[eig] {county}: {len(batch)} listings")
            except Exception as e:
                logger.warning(f"[eig] Error fetching {county}: {e}")

        return results[:criteria.max_results]

    def _fetch_county(self, county: str, criteria: SearchCriteria) -> list[RawListing]:
        listings = []
        page = 1

        while True:
            time.sleep(self.delay)

            # EIG URL format with filters
            url = (
                f"{BASE_URL}/search/property/{county}"
                f"?proptype={COMMERCIAL_TYPE}"
                f"&minfp={criteria.price_min_with_buffer // 100}"
                f"&maxfp={criteria.price_max_with_buffer // 100}"
                f"&future=1"    # future auctions only
                f"&order=0"
                f"&page={page}"
            )

            try:
                resp = self.session.get(url, timeout=10)
                resp.raise_for_status()
            except requests.RequestException as e:
                logger.warning(f"[eig] Request failed for {county} page {page}: {e}")
                break

            soup = BeautifulSoup(resp.text, "lxml")

            # Find all property listing cards
            cards = soup.select("div.lot-item") or soup.select("div[class*='lot']")

            # Fallback: find by heading pattern (each lot has an h3 with location)
            if not cards:
                cards = self._find_cards_fallback(soup)

            if not cards:
                logger.debug(f"[eig] No cards on {county} page {page}")
                break

            for card in cards:
                listing = self._parse_card(card, county)
                if listing:
                    listings.append(listing)

            # Check total results to decide whether to paginate
            total_el = soup.select_one("h1") or soup.select_one("h2")
            if total_el:
                total_match = re.search(r"(\d+)\s+result", total_el.get_text())
                if total_match:
                    total = int(total_match.group(1))
                    if page * RESULTS_PER_PAGE >= min(total, criteria.max_results):
                        break

            # Check for next page link
            next_link = soup.select_one("a[rel='next']") or \
                        soup.select_one("a[aria-label='Next']") or \
                        soup.select_one(".pagination a:last-child")
            if not next_link:
                break

            page += 1
            if page > 10:   # safety cap
                break

        return listings

    def _find_cards_fallback(self, soup) -> list:
        """
        EIG's HTML structure: each lot is wrapped in a section or article
        containing an h3 with the location and an h4 with guide price.
        Find the common ancestor of these elements.
        """
        # Find all h3 elements that look like property locations
        # EIG format: "Nottingham, Nottinghamshire, NG7"
        location_headings = soup.find_all(
            "h3", string=re.compile(r"[A-Z]{1,2}\d")
        )

        if not location_headings:
            # Try finding by guide price pattern
            guide_headings = soup.find_all(
                "h4", string=re.compile(r"Guide Price")
            )
            location_headings = [h.parent for h in guide_headings if h.parent]

        cards = []
        for h in location_headings:
            # Walk up to find the card container
            container = h.parent
            for _ in range(3):
                if container and container.parent:
                    container = container.parent
                    # Stop when we have a container with meaningful size
                    if len(str(container)) > 300:
                        break
            if container and container not in cards:
                cards.append(container)

        return cards

    def _parse_card(self, card, county: str) -> RawListing | None:
        try:
            text = card.get_text(separator=" ", strip=True)

            text_lower = text.lower()
            if any(w in text_lower for w in ["sold prior", "postponed", "withdrawn"]):
                return None

            # Location / address — h3 in EIG format: "Nottingham, Nottinghamshire, NG7"
            location_el = card.select_one("h3")
            address = location_el.get_text(strip=True) if location_el else ""

            # Extract postcode from address
            postcode_match = re.search(
                r"\b([A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2})\b", address, re.IGNORECASE
            )
            # EIG often only has the outward code (e.g. "NG7") not full postcode
            outward_match = re.search(r"\b([A-Z]{1,2}\d{1,2}[A-Z]?)\b", address)
            postcode = postcode_match.group(1).strip() if postcode_match else None
            outward_code = outward_match.group(1) if outward_match else None

            # Guide price — h4 containing "Guide Price:"
            price_el = card.select_one("h4")
            price_text = ""
            if price_el:
                raw = price_el.get_text(strip=True)
                price_text = raw.replace("Guide Price:", "").strip()
            price_pence = parse_price(price_text)

            # Description
            desc_el = card.select_one("p") or card.select_one("[class*='description']")
            description = desc_el.get_text(strip=True) if desc_el else ""

            # Fallback description from full text
            if not description:
                desc_match = re.search(r"Description\s+(.*?)(?:Auctioneer|$)", text, re.DOTALL)
                if desc_match:
                    description = desc_match.group(1).strip()[:300]

            description = re.sub(r"^Description\s*", "", description, flags=re.IGNORECASE).strip()

            # External ID — try to find a lot URL
            lot_link = card.select_one("a[href*='/lot/']") or \
                       card.select_one("a[href*='lot-']") or \
                       card.select_one("a[href]")

            if lot_link:
                href = lot_link.get("href", "")
                if not href.startswith("http"):
                    href = BASE_URL + href
                url = href
                id_match = re.search(r"/lot[s]?/([a-zA-Z0-9\-]+)", url)
                external_id = id_match.group(1) if id_match else url
            else:
                # Use address + price as a fallback ID
                external_id = f"eig_{county}_{address[:30]}_{price_text[:10]}".replace(" ", "_")
                url = f"{BASE_URL}/search/property/{county}"

            # Auction date
            date_match = re.search(r"(\d{2}/\d{2}/\d{4})", text)
            auction_date = date_match.group(1) if date_match else None

            # Title — combine address and description snippet
            title = address or description[:80]

            if not title and not price_text:
                return None

            return RawListing(
                source_id         = self.source_id,
                external_id       = external_id,
                url               = url,
                title             = title,
                description       = f"{description} | Auction: {auction_date or 'TBC'}",
                price_pence       = price_pence,
                price_text        = price_text,
                postcode          = postcode or outward_code,
                address           = address,
                property_type_raw = self._extract_type(description),
                is_auction        = True,
                brochure_url      = None,
            )

        except Exception as e:
            logger.debug(f"[eig] Card parse error: {e}")
            return None

    def _extract_type(self, description: str) -> str:
        """Pull property type keywords from EIG description."""
        desc_lower = description.lower()
        if any(w in desc_lower for w in ["retail", "shop", "commercial premises"]):
            return "Retail"
        if any(w in desc_lower for w in ["mixed use", "mixed-use", "flat above"]):
            return "Mixed Use"
        if any(w in desc_lower for w in ["office"]):
            return "Office"
        if any(w in desc_lower for w in ["industrial", "warehouse"]):
            return "Industrial"
        if any(w in desc_lower for w in ["ground rent"]):
            return "Ground Rent"
        return "Commercial"

    def is_healthy(self) -> bool:
        try:
            resp = self.session.get(f"{BASE_URL}/search/property/nottinghamshire", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False
