"""
Shared test helpers. Nothing here calls Rightmove or the Anthropic API:
the LLM is a fake that returns canned JSON, and network calls are blocked.
"""

import json
from pathlib import Path
from unittest import mock

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeLLM:
    """Stands in for pipeline.llm.LLMClient; records prompts, returns canned JSON."""

    def __init__(self, response: dict):
        self.response = json.dumps(response)
        self.prompts = []

    def extract(self, prompt: str, model: str) -> str:
        self.prompts.append(prompt)
        return self.response


def llm_response(**fields) -> dict:
    """A full extraction response with every field null except those given."""
    base = {
        "passing_rent_pa": None, "rent_review_basis": None,
        "rent_review_next": None, "break_clause_date": None,
        "lease_start": None, "lease_expiry": None, "lease_term_years": None,
        "holding_over": None, "wault_years": None, "tenant_name": None,
        "tenant_covenant": "unknown", "tenure_type": "freehold",
        "location_type": "city_centre", "location_description": None,
        "vat_elected": None, "vat_raw_text": None, "vat_ambiguous": False,
        "confidence": "medium",
    }
    base.update(fields)
    return base


def _no_network(*args, **kwargs):
    raise AssertionError("Test tried to make a network request")


def block_network(test_case):
    """Patch out every network path in pipeline.extract for one test case."""
    for target, kwargs in [
        ("pipeline.extract.requests.get", {"side_effect": _no_network}),
        ("pipeline.extract._find_brochure_url", {"return_value": None}),
    ]:
        patcher = mock.patch(target, **kwargs)
        patcher.start()
        test_case.addCleanup(patcher.stop)


def listing_from_card(card_text: str, url: str, title: str, **extra) -> dict:
    """A Tier-2 listing dict whose description is saved search-card text."""
    listing = {
        "listing_id": "test-listing",
        "url": url,
        "title": title,
        "description": card_text,
        "brochure_url": None,
        "is_auction": 0,
    }
    listing.update(extra)
    return listing
