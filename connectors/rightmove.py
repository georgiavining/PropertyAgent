"""
Rightmove Commercial connector — refactored to navigator/extractor pattern.
Navigator uses Playwright for JS rendering and brochure access.
Extractor uses SharedLLMExtractor for resilient field extraction.
"""

import asyncio
import logging
import re
import time
from pathlib import Path

from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeout

from connectors.base import BaseConnector, BaseNavigator, RawListing, SearchCriteria
from connectors.navigator import save_html, strip_html
from connectors.extractor import SharedLLMExtractor

logger = logging.getLogger(__name__)

BASE_URL = "https://www.rightmove.co.uk"

SEARCH_LOCATIONS = [
    ("Nottingham",      "REGION%5E61227"),
    ("Derby",           "REGION%5E61208"),
    ("Leicester",       "REGION%5E61223"),
    ("Lincoln",         "REGION%5E61224"),
    ("Peterborough",    "REGION%5E61231"),
    ("Northampton",     "REGION%5E61229"),
    ("Loughborough",    "REGION%5E274"),
    ("Mansfield",       "REGION%5E274"),
    ("Newark",          "REGION%5E274"),
    ("Chesterfield",    "REGION%5E61207"),
    ("Melton Mowbray",  "REGION%5E274"),
]


class RightmoveNavigator(BaseNavigator):
    """
    Fetches Rightmove search results pages using Playwright.
    Saves raw HTML to disk. Returns (url, html) tuples.
    """

    source_id = "rightmove_commercial"

    def __init__(self, delay: float = 2.0):
        self.delay = delay

    def fetch_results_pages(self, criteria: SearchCriteria) -> list[tuple[str, str]]:
        return asyncio.run(self._fetch_all(criteria))

    async def _fetch_all(self, criteria: SearchCriteria) -> list[tuple[str, str]]:
        pages = []
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            )
            page = await context.new_page()

            for location_name, location_id in SEARCH_LOCATIONS:
                try:
                    url = (
                        f"{BASE_URL}/commercial-property/for-sale/find.html"
                        f"?locationIdentifier={location_id}"
                        f"&maxPrice={criteria.price_max_with_buffer // 100}"
                        f"&minPrice={criteria.price_min_with_buffer // 100}"
                        f"&propertyTypes=&mustHave=&dontShow=&featureTypes="
                        f"&furnishTypes=&areaSizeUnit=sqft&currency=GBP"
                        f"&viewport=&sortType=2&index=0"
                        f"&_includeSSTC=on"
                    )

                    await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    await page.wait_for_timeout(2000)

                    html = await page.content()
                    page_id = f"{location_name.lower().replace(' ', '_')}_0"
                    save_html(html, self.source_id, page_id)
                    pages.append((url, html))

                    logger.debug(f"[rightmove] Fetched {location_name}: {len(html)} chars")
                    await asyncio.sleep(self.delay)

                except PlaywrightTimeout:
                    logger.warning(f"[rightmove] Timeout for {location_name}")
                except Exception as e:
                    logger.warning(f"[rightmove] Error for {location_name}: {e}")

            await browser.close()
        return pages

    def fetch_listing_page(self, url: str) -> str | None:
        return asyncio.run(self._fetch_listing(url))

    async def _fetch_listing(self, url: str) -> str | None:
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context()
                page = await context.new_page()

                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await page.wait_for_timeout(2000)

                # Try to click brochure button and skip form
                try:
                    await page.click("[data-test='brochure-button']", timeout=3000)
                    await page.wait_for_timeout(1000)
                    skip = page.locator("text=Skip to brochure")
                    if await skip.count() > 0:
                        await skip.click()
                        await page.wait_for_timeout(1000)
                except Exception:
                    pass  # no brochure button — that's fine

                html = await page.content()
                await browser.close()
                return html

        except Exception as e:
            logger.debug(f"[rightmove] Listing fetch error {url}: {e}")
            return None


class RightmoveConnector(BaseConnector):
    """
    Rightmove Commercial connector.
    Uses RightmoveNavigator + SharedLLMExtractor.
    """

    source_id = "rightmove_commercial"
    source_name = "Rightmove Commercial"

    def __init__(self, llm_client, config: dict):
        self.navigator = RightmoveNavigator(
            delay=config.get("request_delay_seconds", 2.0)
        )
        self.extractor = SharedLLMExtractor(
            llm_client=llm_client,
            model=config.get("llm", {}).get("extraction_model", "claude-haiku-4-5-20251001"),
            source_id=self.source_id,
        )
        self.max_results = config.get("max_results_per_source", 50)

    def fetch_listings(self, criteria: SearchCriteria) -> list[RawListing]:
        pages = self.navigator.fetch_results_pages(criteria)

        listings = []
        seen_ids = set()

        for url, html in pages:
            stripped = strip_html(html)
            page_listings = self.extractor.extract_listings(stripped, url)

            for listing in page_listings:
                if listing.external_id and listing.external_id not in seen_ids:
                    seen_ids.add(listing.external_id)
                    listings.append(listing)
                    if len(listings) >= self.max_results:
                        return listings

        logger.info(f"[rightmove] {len(listings)} listings extracted")
        return listings