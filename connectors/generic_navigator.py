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


def snap_price(value: int, steps: list[int], direction: str) -> int | None:
    """
    Snap a price (£) to the portal's preset steps.
    direction "up":   smallest step >= value, or None if value is above the top step.
    direction "down": largest step <= value, or None if value is below the bottom step.
    """
    ordered = sorted(int(s) for s in steps)
    if direction == "up":
        return next((s for s in ordered if s >= value), None)
    if direction == "down":
        return next((s for s in reversed(ordered) if s <= value), None)
    raise ValueError(f"direction must be 'up' or 'down', not {direction!r}")


def _drop_query_param(url_template: str, placeholder: str) -> str:
    """
    Remove the `name={placeholder}` pair from a URL template's query string,
    keeping the ? and & separators valid wherever the pair sits.
    """
    token = "{" + placeholder + "}"
    # Middle or last: "&name={ph}" — drop with its leading &
    url, n = re.subn(r"&[^&?=#]+=" + re.escape(token), "", url_template)
    if n:
        return url
    # First: "?name={ph}&rest" -> "?rest", or "?name={ph}" alone -> ""
    url = re.sub(r"\?[^&?=#]+=" + re.escape(token) + r"&", "?", url_template)
    return re.sub(r"\?[^&?=#]+=" + re.escape(token) + r"(?=#|$)", "", url)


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
        self.last_error = None   # why the last fetch_listing_page returned None
        self._price_logged = set()   # templates whose price search was logged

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
        """
        Fetch an individual listing page. Every page that responds is saved
        (HTML and stripped text) under data/html/ for diagnosis, including
        error pages. Returns the HTML, or None with self.last_error set.
        """
        self.last_error = None

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context()
                page = await context.new_page()

                response = await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                if response is None:
                    self.last_error = "no response"
                    logger.warning(f"[{self.source_id}] Listing page {url} returned no response")
                    await browser.close()
                    return None
                if response.status >= 400:
                    self.last_error = f"HTTP {response.status}"
                    logger.warning(f"[{self.source_id}] Listing page {url} returned {response.status}")
                    self._save_listing_page(url, await page.content(), f"_http{response.status}")
                    await browser.close()
                    return None
                await page.wait_for_timeout(2000)

                # Execute cookie/banner actions
                actions = self.config.get("actions", [])
                await self._execute_actions(page, actions)

                html = await page.content()
                await browser.close()
                self._save_listing_page(url, html)
                return html

        except Exception as e:
            self.last_error = f"load error: {e}"
            logger.warning(f"[{self.source_id}] Listing fetch error {url}: {e}")
            return None

    def _save_listing_page(self, url: str, html: str, suffix: str = "") -> None:
        """Save a listing page's HTML and stripped text; never raises."""
        try:
            slug = re.sub(r"[^A-Za-z0-9]+", "_", url.rstrip("/").split("/")[-1].split("?")[0])
            path = save_html(html, self.source_id, f"listing_{slug}{suffix}")
            text = strip_html(html)
            path.with_suffix(".txt").write_text(text, encoding="utf-8")
            logger.info(
                f"[{self.source_id}] Saved listing page {url}: {path} "
                f"({len(html)} chars HTML, {len(text)} chars text)"
            )
        except Exception as e:
            logger.warning(f"[{self.source_id}] Could not save listing page {url}: {e}")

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

        min_price, max_price, url_template = self._search_prices(url_template, criteria)

        url = url_template.format(
            min_price=min_price,
            max_price=max_price,
            index=index_value,
            page=page_num + 1,
        )

        # For button-based pagination, index param not in template
        if pagination_type == "button" and "{" + url_param + "}" not in url_template:
            if page_num > 0:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}{url_param}={index_value}"

        return url

    def _search_prices(
        self, url_template: str, criteria: SearchCriteria
    ) -> tuple[int | None, int | None, str]:
        """
        Price values to put in the search URL, and the template with any
        price parameter dropped. With price_steps, max rounds up and min rounds
        down to a preset; a value outside the steps drops its parameter.
        Without price_steps, the buffered values are used as they are.
        """
        req_min = criteria.price_min_with_buffer // 100
        req_max = criteria.price_max_with_buffer // 100
        steps = self.config.get("price_steps")
        original = url_template

        if not steps:
            min_price, max_price = req_min, req_max
            note = " (no price_steps, exact)"
        else:
            min_price = snap_price(req_min, steps, "down")
            max_price = snap_price(req_max, steps, "up")
            if min_price is None:
                url_template = _drop_query_param(url_template, "min_price")
            if max_price is None:
                url_template = _drop_query_param(url_template, "max_price")
            note = ""

        # Log once per search location (template), not once per page
        uses_price = "{min_price}" in original or "{max_price}" in original
        if uses_price and original not in self._price_logged:
            self._price_logged.add(original)
            shown = lambda v: "omitted" if v is None else str(v)
            logger.info(
                f"[{self.source_id}] Price search: requested "
                f"£{req_min:,}–£{req_max:,} → URL minPrice={shown(min_price)}, "
                f"maxPrice={shown(max_price)}{note}"
            )

        return min_price, max_price, url_template