"""
Display rules shared by the markdown report and the dashboard.
They decide what to show; each caller formats it its own way.
Only the standard library and utils here, so the dashboard can import this
without the model clients or PDF libraries.
"""

import json

from utils.statuses import NARRATIVE_FAILED
from utils.vat import as_tristate, togc_sentence


def narrative_failed(prop: dict) -> bool:
    if prop.get("t4_status") == NARRATIVE_FAILED:
        return True
    # Rows written before t4_status recorded the failure
    return (prop.get("headline") or "").startswith("Narrative generation failed")


def listed_str(prop: dict) -> str:
    if not prop.get("is_listed"):
        return "No"
    grade = prop.get("listed_grade")
    return f"Yes — Grade {grade}" if grade else "Yes"


def vat_str(prop: dict, unknown: str = "Not confirmed") -> str:
    elected = as_tristate(prop.get("vat_elected"))
    ambig   = prop.get("vat_ambiguous")
    if elected is True:
        togc = togc_sentence(prop.get("vat_raw_text") or "")
        return "Elected ⚠️ (TOGC expected)" if togc else "Elected ⚠️"
    if elected is False:
        return "Not elected ✓"
    if ambig:
        return "Ambiguous — check legal pack"
    return unknown


def parse_json_list(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


# Warning kinds returned by property_warnings()
SHORT_LEASE    = "short_lease"
LISTED         = "listed"
VAT_TOGC       = "vat_togc"
VAT_ELECTED    = "vat_elected"
VAT_UNCLEAR    = "vat_unclear"
VAT_KEYWORD    = "vat_keyword"
VAT_UNCONFIRMED = "vat_unconfirmed"


def property_warnings(prop: dict) -> list[tuple[str, str | None]]:
    """
    The structured-data warnings for a property, in report order, as
    (kind, detail) pairs. detail is the listed grade, or the listing's own
    VAT wording for VAT_TOGC / VAT_UNCLEAR, else None.
    Database values are 1 / 0 / None.
    """
    warnings = []
    if prop.get("wault_flag"):
        warnings.append((SHORT_LEASE, None))
    if prop.get("listed_flag"):
        warnings.append((LISTED, prop.get("listed_grade")))

    vat_elected = as_tristate(prop.get("vat_elected"))
    vat_keyword = prop.get("is_auction") and prop.get("vat_keyword_flag") == "elected"
    togc = togc_sentence(prop.get("vat_raw_text") or "")
    vat_raw = (prop.get("vat_raw_text") or "").strip()
    if vat_elected is True and togc:
        warnings.append((VAT_TOGC, togc))
    elif vat_elected is True:
        warnings.append((VAT_ELECTED, None))
    elif vat_elected is None and as_tristate(prop.get("vat_ambiguous")):
        warnings.append((VAT_UNCLEAR, vat_raw or None))
    elif vat_keyword:
        warnings.append((VAT_KEYWORD, None))
    elif prop.get("is_auction") and vat_elected is None:
        warnings.append((VAT_UNCONFIRMED, None))
    return warnings
