"""
Generic config-driven connector.
Orchestrates GenericNavigator + SharedLLMExtractor for any portal.
No portal-specific logic — everything defined in portal_config.yaml.
"""

import logging
from connectors.base import BaseConnector, RawListing, SearchCriteria
from connectors.generic_navigator import GenericNavigator
from connectors.extractor import SharedLLMExtractor
from connectors.navigator import strip_html

logger = logging.getLogger(__name__)


class GenericConnector(BaseConnector):
    """
    Config-driven connector — works for any portal defined in portal_config.yaml.
    """

    def __init__(self, llm_client, config, portal_config: dict):
        self.portal_config = portal_config
        self.source_id = portal_config["id"]
        self.source_name = portal_config["name"]
        self.max_results = config.max_results_per_source

        self.navigator = GenericNavigator(
            portal_config=portal_config,
            delay=config.request_delay_seconds,
        )
        self.extractor = SharedLLMExtractor(
            llm_client=llm_client,
            model=config.llm.connector_extraction_model,
            source_id=self.source_id,
        )

    def fetch_listings(self, criteria: SearchCriteria) -> list[RawListing]:
        """
        Fetch and extract listings for this portal.
        1. Navigator fetches results pages and saves HTML
        2. Extractor reads stripped HTML and returns RawListings
        """
        pages = self.navigator.fetch_results_pages(criteria)

        if not pages:
            logger.warning(f"[{self.source_id}] No pages fetched")
            return []

        if self.extractor.llm is None:
            logger.info(f"[{self.source_id}] No LLM client — skipping extraction (dry run)")
            return []

        listings = []
        seen_ids = set()

        for url, html in pages:
            stripped = strip_html(html)
            logger.debug(f"[{self.source_id}] Stripped text sample: {stripped[:500]}")

            if not stripped.strip():
                logger.warning(f"[{self.source_id}] Empty stripped HTML for {url}")
                continue

            page_listings = self.extractor.extract_listings(stripped, url)

            for listing in page_listings:
                if not listing.external_id:
                    continue
                if listing.external_id in seen_ids:
                    continue
                seen_ids.add(listing.external_id)
                listings.append(listing)

                if len(listings) >= self.max_results:
                    logger.debug(f"[{self.source_id}] Hit max_results cap: {self.max_results}")
                    return listings

        logger.info(f"[{self.source_id}] {len(listings)} listings extracted")
        return listings

    def is_healthy(self) -> bool:
        """Check if the portal is reachable."""
        import requests
        try:
            locations = self.portal_config.get("search_locations", [])
            if not locations:
                return False
            url = locations[0]["url"].split("?")[0]
            resp = requests.get(url, timeout=8)
            return resp.status_code == 200
        except Exception:
            return False