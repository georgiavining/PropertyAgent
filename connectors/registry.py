"""
Connector registry.
Loads portal configurations from portal_config.yaml and builds
a GenericConnector for each enabled portal.
No bespoke connector classes needed — all portals use GenericConnector.
"""

import logging
from pathlib import Path

from connectors.base import BaseConnector, SearchCriteria, RawListing
from connectors.generic_connector import GenericConnector
from connectors.generic_navigator import load_portal_configs

logger = logging.getLogger(__name__)


def build_registry(llm_client, config) -> dict[str, BaseConnector]:
    """
    Build connector registry from portal_config.yaml.
    Only builds connectors for sources enabled in config.yaml.
    """
    # Get enabled source IDs from config
    enabled_ids = {
        source["id"]
        for source in config.sources
        if source.get("enabled", False)
    }

    # Load portal configs
    portal_configs = load_portal_configs()

    registry = {}
    for portal_config in portal_configs:
        portal_id = portal_config["id"]
        if portal_id in enabled_ids:
            registry[portal_id] = GenericConnector(
                llm_client=llm_client,
                config=config,
                portal_config=portal_config,
            )
            logger.debug(f"[registry] Registered connector: {portal_id}")

    logger.info(f"[registry] {len(registry)} connectors registered: {list(registry.keys())}")
    return registry


def fetch_from_source(
    source_id: str,
    criteria: SearchCriteria,
    registry: dict[str, BaseConnector]
) -> list[RawListing]:
    """
    Fetch listings from a single source.
    Returns empty list on any error — never raises.
    """
    connector = registry.get(source_id)
    if not connector:
        logger.warning(f"No connector registered for source_id: {source_id}")
        return []

    try:
        listings = connector.fetch_listings(criteria)
        logger.info(f"[{source_id}] Fetched {len(listings)} listings")
        return listings
    except Exception as e:
        logger.error(f"[{source_id}] Connector error: {e}", exc_info=True)
        return []