"""
Base connector contract.
Every portal connector inherits BaseConnector and implements fetch_listings().
The pipeline only ever sees RawListing objects — never portal-specific logic.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SearchCriteria:
    price_min_pence: int
    price_max_pence: int
    price_buffer_pct: float
    postcode_prefixes: list[str]
    property_types: list[str]
    max_results: int = 50

    @property
    def price_min_with_buffer(self) -> int:
        return int(self.price_min_pence * (1 - self.price_buffer_pct / 100))

    @property
    def price_max_with_buffer(self) -> int:
        return int(self.price_max_pence * (1 + self.price_buffer_pct / 100))


@dataclass
class RawListing:
    source_id:          str
    external_id:        str
    url:                str
    title:              str
    description:        str
    price_pence:        Optional[int]
    price_text:         str
    postcode:           Optional[str]
    address:            str
    property_type_raw:  str
    is_auction:         bool
    brochure_url:       Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "source_id":         self.source_id,
            "external_id":       self.external_id,
            "url":               self.url,
            "title":             self.title,
            "description":       self.description,
            "price_pence":       self.price_pence,
            "price_text":        self.price_text,
            "postcode":          self.postcode,
            "address":           self.address,
            "property_type_raw": self.property_type_raw,
            "is_auction":        self.is_auction,
            "brochure_url":      self.brochure_url,
        }


class BaseConnector(ABC):
    source_id: str = ""
    source_name: str = ""

    @abstractmethod
    def fetch_listings(self, criteria: SearchCriteria) -> list[RawListing]:
        """
        Fetch listings from this portal matching criteria.
        Must return a list of RawListing — never raise, return [] on error.
        """
        ...

    def is_healthy(self) -> bool:
        """Quick reachability check. Override for portals needing auth."""
        return True
    
class BaseNavigator(ABC):
    """
    Fetches pages from a portal and saves raw HTML to disk.
    No parsing logic — that's the extractor's job.
    """
    source_id: str = ""

    @abstractmethod
    def fetch_results_pages(self, criteria: SearchCriteria) -> list[tuple[str, str]]:
        """
        Fetch search results pages matching criteria.
        Returns list of (url, raw_html) tuples.
        Never raises — returns [] on error.
        """
        ...

    @abstractmethod
    def fetch_listing_page(self, url: str) -> str | None:
        """
        Fetch an individual listing page.
        Returns raw HTML string or None on error.
        """
        ...
