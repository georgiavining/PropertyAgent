"""
Allsop Commercial Auctions connector.
Allsop publishes a paginated catalogue — no search parameters.
We fetch all lots and filter client-side against criteria.

Note: Allsop's HTML structure changes between auction cycles.
If this connector returns zero results, check the selectors below
against the current live catalogue page.
"""

import re
import time
import logging
import requests
from bs4 import BeautifulSoup

from .base import BaseConnector, SearchCriteria, RawListing
from utils.postcode import extract_from_text
from utils.prices import parse_price

logger = logging.getLogger(__name__)


class AllsopConnector(BaseConnector):
    source_id   = "allsop"
    source_name = "Allsop Commercial Auctions"

    # Allsop's commercial auction lots page
    CATALOGUE_URL = "https://www.allsop.co.uk/auctions/commercial-auctions/"
    BASE_URL      = "https://www.allsop.co.uk"

    def __init__(self, user_agent: str, delay: float = 1.5):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self.delay = delay

    def fetch_listings(self, criteria: SearchCriteria) -> list[RawListing]:
        lots = self._fetch_all_lots()
        logger.info(f"[allsop] Fetched {len(lots)} lots total")

        results = []
        for lot in lots:
            if self._passes_basic_filter(lot, criteria):
                results.append(lot)

        logger.info(f"[allsop] {len(results)} lots pass basic filter")
        return results[:criteria.max_results]

    def _fetch_all_lots(self) -> list[RawListing]:
        """Fetch all pages of the current auction catalogue."""
        listings = []
        page = 1

        while True:
            time.sleep(self.delay)
            url = self.CATALOGUE_URL if page == 1 else f"{self.CATALOGUE_URL}?page={page}"

            try:
                resp = self.session.get(url, timeout=10)
                resp.raise_for_status()
            except requests.RequestException as e:
                logger.warning(f"[allsop] Failed to fetch page {page}: {e}")
                break

            soup = BeautifulSoup(resp.text, "lxml")

            # Try multiple selector patterns — Allsop redesigns periodically
            lots = (soup.select("article.lot-item") or
                    soup.select(".auction-lot") or
                    soup.select("[class*='lot']"))

            if not lots:
                logger.debug(f"[allsop] No lots found on page {page}")
                break

            for lot in lots:
                listing = self._parse_lot(lot)
                if listing:
                    listings.append(listing)

            # Check for next page
            next_btn = soup.select_one("a[rel='next']") or soup.select_one(".pagination-next a")
            if not next_btn:
                break
            page += 1

            if page > 20:   # safety cap
                break

        return listings

    def _parse_lot(self, lot) -> RawListing | None:
        try:
            link = lot.select_one("a")
            if not link:
                return None
            href = link.get("href", "")
            if not href.startswith("http"):
                href = self.BASE_URL + href
            url = href

            lot_num_el = lot.select_one(".lot-number") or lot.select_one("[class*='lot-num']")
            external_id = lot_num_el.get_text(strip=True) if lot_num_el else re.search(r"/lot/(\d+)", url) and re.search(r"/lot/(\d+)", url).group(1) or url

            # Title / description
            title_el = (lot.select_one("h2") or
                        lot.select_one("h3") or
                        lot.select_one(".lot-title"))
            title = title_el.get_text(strip=True) if title_el else ""

            desc_el = lot.select_one(".lot-description") or lot.select_one("p")
            description = desc_el.get_text(strip=True) if desc_el else ""

            # Address
            addr_el = (lot.select_one(".lot-address") or
                       lot.select_one("[class*='address']") or
                       lot.select_one("address"))
            address = addr_el.get_text(strip=True) if addr_el else title

            # Guide price — often marked with *
            guide_el = (lot.select_one(".guide-price") or
                        lot.select_one("[class*='guide']") or
                        lot.select_one("[class*='price']"))
            price_text = guide_el.get_text(strip=True) if guide_el else ""
            # Strip asterisks and "Guide:" prefixes
            price_text_clean = re.sub(r"^[Gg]uide\s*(price)?:?\s*\*?\s*", "", price_text).strip("* ")
            price_pence = parse_price(price_text_clean)

            # Property type
            type_el = lot.select_one(".lot-type") or lot.select_one("[class*='type']")
            property_type_raw = type_el.get_text(strip=True) if type_el else ""

            # Postcode
            postcode = extract_from_text(address) or extract_from_text(description)

            # Brochure — look for PDF link on the lot page (we store url here,
            # and fetch the actual brochure link at Tier 3)
            brochure_url = None
            pdf_link = lot.select_one("a[href$='.pdf']")
            if pdf_link:
                href = pdf_link.get("href", "")
                brochure_url = href if href.startswith("http") else self.BASE_URL + href

            return RawListing(
                source_id        = self.source_id,
                external_id      = str(external_id),
                url              = url,
                title            = title,
                description      = description,
                price_pence      = price_pence,
                price_text       = price_text_clean,
                postcode         = postcode,
                address          = address,
                property_type_raw = property_type_raw,
                is_auction       = True,
                brochure_url     = brochure_url,
            )
    

        except Exception as e:
            logger.debug(f"[allsop] Failed to parse lot: {e}")
            return None

    def _passes_basic_filter(self, listing: RawListing, criteria: SearchCriteria) -> bool:
        """
        Client-side filter since Allsop has no search parameters.
        We're intentionally lenient here — Tier 1 does the hard filtering.
        Keep if price is unknown (POA) or within generous bounds.
        """
        if listing.price_pence is None:
            return True   # keep for review

        return (criteria.price_min_with_buffer <= listing.price_pence
                <= criteria.price_max_with_buffer)

    def is_healthy(self) -> bool:
        try:
            resp = self.session.get(self.CATALOGUE_URL, timeout=5)
            return resp.status_code == 200
        except Exception:
            return False
