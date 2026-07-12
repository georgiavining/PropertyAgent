"""
Config-driven Playwright navigator.
Reads portal_config.yaml and executes defined steps for any portal.
No portal-specific parsing logic — that's the extractor's job.
"""

import asyncio
import logging
import re
import yaml
from pathlib import Path
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeout

from connectors.base import BaseNavigator, SearchCriteria
from connectors.navigator import save_html, strip_html

logger = logging.getLogger(__name__)

PORTAL_CONFIG_PATH = Path("portal_config.yaml")


def load_portal_configs() -> list[dict]:
    """Load all portal configurations from portal_config.yaml."""
    with open(PORTAL_CONFIG_PATH, "r") as f:
        data = yaml.safe_load(f)
    return data.get("portals", [])


def get_portal_config(portal_id: str) -> dict | None:
    """Get config for a specific portal by ID."""
    for portal in load_portal_configs():
        if portal["id"] == portal_id:
            return portal
    return None


class GenericNavigator(BaseNavigator):
    """
    Config-driven Playwright navigator.
    Executes the action sequence defined in portal_config.yaml.
    Saves raw HTML to disk. Returns (url, html) tuples.
    """

    def __init__(self, portal_config: dict, delay: float = 1.5):
        self.config = portal_config
        self.delay = delay
        self.source_id = portal_config["id"]

    def fetch_results_pages(self, criteria: SearchCriteria) -> list[tuple[str, str]]:
        return asyncio.run(self._fetch_all(criteria))

    def fetch_listing_page(self, url: str) -> str | None:
        return asyncio.run(self._fetch_listing(url))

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

            locations = self.config.get("search_locations", [])
            pagination = self.config.get("pagination", {})
            max_pages = pagination.get("max_pages", 1)
            actions = self.config.get("actions", [])

            for location in locations:
                for page_num in range(max_pages):
                    url = self._build_url(
                        location["url"], criteria, page_num, pagination
                    )

                    try:
                        logger.debug(f"[{self.source_id}] Fetching {location['name']} page {page_num + 1}: {url}")
                        await page.goto(url, wait_until="domcontentloaded", timeout=30000)

                        # Execute configured actions
                        await self._execute_actions(page, actions)

                        # Check for next page on button-based pagination
                        if pagination.get("type") == "button" and page_num > 0:
                            next_sel = pagination.get("next_selector", "")
                            if not await self._has_next_page(page, next_sel):
                                logger.debug(f"[{self.source_id}] No more pages for {location['name']}")
                                break

                        html = await page.content()
                        page_id = f"{location['name'].lower().replace(' ', '_')}_{page_num}"
                        save_html(html, self.source_id, page_id)
                        pages.append((url, html))

                        await asyncio.sleep(self.delay)

                    except PlaywrightTimeout:
                        logger.warning(f"[{self.source_id}] Timeout: {url}")
                    except Exception as e:
                        logger.warning(f"[{self.source_id}] Error fetching {url}: {e}")

            await browser.close()

        logger.info(f"[{self.source_id}] Fetched {len(pages)} results pages")
        return pages

    async def _fetch_listing(self, url: str) -> str | None:
        """Fetch an individual listing page, handling brochure clicks if configured."""
        brochure_config = self.config.get("brochure", {})

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context()
                page = await context.new_page()

                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await page.wait_for_timeout(2000)

                # Execute cookie/banner actions
                actions = self.config.get("actions", [])
                await self._execute_actions(page, actions)

                # Handle brochure access if configured
                if brochure_config.get("enabled"):
                    await self._handle_brochure(page, brochure_config)

                html = await page.content()
                await browser.close()
                return html

        except Exception as e:
            logger.debug(f"[{self.source_id}] Listing fetch error {url}: {e}")
            return None

    async def _execute_actions(self, page, actions: list):
        """Execute a sequence of configured actions on the page."""
        for action in actions:
            action_type = action.get("type")
            optional = action.get("optional", False)

            try:
                if action_type == "wait":
                    await page.wait_for_timeout(action.get("ms", 1000))

                elif action_type == "click":
                    selector = action.get("selector", "")
                    timeout = action.get("timeout_ms", 3000)
                    # Try each selector variant separated by comma
                    for sel in [s.strip() for s in selector.split(",")]:
                        try:
                            await page.click(sel, timeout=timeout)
                            break
                        except Exception:
                            continue

                elif action_type == "fill":
                    selector = action.get("selector", "")
                    value = action.get("value", "")
                    await page.fill(selector, value, timeout=3000)

                elif action_type == "wait_for":
                    selector = action.get("selector", "")
                    await page.wait_for_selector(selector, timeout=10000)

                elif action_type == "scroll":
                    times = action.get("times", 3)
                    for _ in range(times):
                        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                        await page.wait_for_timeout(1000)

            except Exception as e:
                if not optional:
                    logger.debug(f"[{self.source_id}] Action {action_type} failed: {e}")

    async def _handle_brochure(self, page, brochure_config: dict):
        """Click through to brochure if configured."""
        try:
            # Rightmove-style — click button then skip form
            if brochure_config.get("click"):
                await page.click(
                    brochure_config["click"],
                    timeout=brochure_config.get("timeout_ms", 3000)
                )
                await page.wait_for_timeout(1000)

                if brochure_config.get("skip"):
                    skip = page.locator(brochure_config["skip"])
                    if await skip.count() > 0:
                        await skip.click()
                        await page.wait_for_timeout(1000)

        except Exception as e:
            logger.debug(f"[{self.source_id}] Brochure click failed: {e}")

    async def _has_next_page(self, page, next_selector: str) -> bool:
        """Check if a next page button exists and is visible."""
        if not next_selector:
            return False
        for sel in [s.strip() for s in next_selector.split(",")]:
            try:
                el = page.locator(sel)
                if await el.count() > 0:
                    return True
            except Exception:
                continue
        return False

    def _build_url(
        self,
        url_template: str,
        criteria: SearchCriteria,
        page_num: int,
        pagination: dict,
    ) -> str:
        """Build URL with criteria and pagination values substituted."""
        pagination_type = pagination.get("type", "url")
        increment = pagination.get("increment", 1)
        url_param = pagination.get("url_param", "page")

        index_value = page_num * increment

        url = url_template.format(
            min_price=criteria.price_min_with_buffer // 100,
            max_price=criteria.price_max_with_buffer // 100,
            index=index_value,
            page=page_num + 1,
        )

        # For button-based pagination, index param not in template
        if pagination_type == "button" and "{" + url_param + "}" not in url_template:
            if page_num > 0:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}{url_param}={index_value}"

        return url