"""Config loader — reads config.yaml and exposes a typed config object."""

import yaml
from pathlib import Path
from dataclasses import dataclass, field

from utils.vat import VAT_RULE_DEFAULTS, validate_vat_rules


@dataclass
class SearchCriteria:
    price_min: int
    price_max: int
    price_buffer_pct: float
    postcode_prefixes: list[str]
    max_latitude: float
    min_residential_value_psf: float
    property_types: list[str]
    min_yield_on_purchase: float
    wault_flag_years: float
    vat_elected_auction: str = "reject"          # reject | manual_check | allow
    vat_elected_private: str = "manual_check"    # reject | manual_check | allow


@dataclass
class LLMConfig:
    classification_model: str
    classification_endpoint: str
    connector_extraction_model: str
    extraction_model: str
    narrative_model: str
    narrative_escalation_model: str
    escalate_on: list[str]
    narrative_max_tokens: int = 4000


@dataclass
class DashboardConfig:
    client_name: str | None = None   # None: the dashboard shows "Unknown"
    title: str | None = None


@dataclass
class Config:
    search_criteria: SearchCriteria
    sources: list[dict]
    llm: LLMConfig
    reports_dir: str
    brochures_dir: str
    db_path: str
    max_results_per_source: int
    request_delay_seconds: float
    user_agent: str
    max_listing_page_fetches: int = 20
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)


def load_config(path: str = "config.yaml") -> Config:
    with open(Path(path)) as f:
        raw = yaml.safe_load(f)

    sc = raw["search_criteria"]
    validate_vat_rules(sc)
    llm = raw["llm"]
    out = raw["output"]
    run = raw["run"]
    dash = raw.get("dashboard") or {}

    return Config(
        search_criteria=SearchCriteria(
            price_min=sc["price_min"],
            price_max=sc["price_max"],
            price_buffer_pct=sc.get("price_buffer_pct", 5),
            postcode_prefixes=[p.upper() for p in sc["postcode_prefixes"]],
            max_latitude=sc["max_latitude"],
            min_residential_value_psf=sc["min_residential_value_psf"],
            property_types=sc["property_types"],
            min_yield_on_purchase=sc["min_yield_on_purchase"],
            wault_flag_years=sc.get("wault_flag_years", 2.0),
            vat_elected_auction=sc.get("vat_elected_auction", VAT_RULE_DEFAULTS["vat_elected_auction"]),
            vat_elected_private=sc.get("vat_elected_private", VAT_RULE_DEFAULTS["vat_elected_private"]),
        ),
        sources=raw["sources"],
        llm=LLMConfig(
            classification_model=llm["classification_model"],
            classification_endpoint=llm["classification_endpoint"],
            connector_extraction_model=llm.get("connector_extraction_model", "claude-haiku-4-5-20251001"),
            extraction_model=llm["extraction_model"],
            narrative_model=llm["narrative_model"],
            narrative_escalation_model=llm["narrative_escalation_model"],
            escalate_on=llm.get("escalate_on", []),
            narrative_max_tokens=int(llm.get("narrative_max_tokens", 4000)),
        ),
        reports_dir=out["reports_dir"],
        brochures_dir=out["brochures_dir"],
        db_path=out["db_path"],
        max_results_per_source=run["max_results_per_source"],
        request_delay_seconds=run["request_delay_seconds"],
        user_agent=run["user_agent"],
        max_listing_page_fetches=run.get("max_listing_page_fetches", 20),
        dashboard=DashboardConfig(
            client_name=_text_or_none(dash.get("client_name")),
            title=_text_or_none(dash.get("title")),
        ),
    )


def _text_or_none(value) -> str | None:
    """A config string, or None if missing or blank."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def criteria_dict(sc: SearchCriteria) -> dict:
    """
    The criteria dict passed to Tier 2, 3 and 4. Pipeline code reads its
    rules only from this dict, so a different dict (e.g. per client) can be
    passed instead.
    """
    return {
        "price_min":                 sc.price_min,
        "price_max":                 sc.price_max,
        "min_yield_on_purchase":     sc.min_yield_on_purchase,
        "wault_flag_years":          sc.wault_flag_years,
        "max_latitude":              sc.max_latitude,
        "min_residential_value_psf": sc.min_residential_value_psf,
        "vat_elected_auction":       sc.vat_elected_auction,
        "vat_elected_private":       sc.vat_elected_private,
    }
