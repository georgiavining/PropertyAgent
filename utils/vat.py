"""
VAT election rules, shared by Tier 2 (keyword scan), Tier 3 (extraction) and
Tier 4 (scoring).

Rules come only from the criteria dict passed in, never from global config,
so a different criteria dict (e.g. per client) can be used without changes
here. Missing keys fall back to the defaults below.
"""

import re

VAT_RULE_VALUES = ("reject", "manual_check", "allow")

VAT_RULE_DEFAULTS = {
    "vat_elected_auction": "reject",
    "vat_elected_private": "manual_check",
}

# VAT election keywords for the Tier 2 listing-text scan
VAT_ELECTED_KEYWORDS = [
    "opted to tax", "option to tax", "elected for vat",
    "vat elected", "vat will be charged", "vat is payable",
    "subject to vat", "plus vat", "+ vat",
]
VAT_CLEAR_KEYWORDS = [
    "no vat", "not subject to vat", "vat exempt",
    "no option to tax", "vat not applicable",
]

# A negation directly before an elected keyword ("not subject to vat",
# "no option to tax") means the keyword does not indicate an election.
_NEGATION_BEFORE = re.compile(r"\b(?:not|no|non)[\s-]+$")


def validate_vat_rules(rules: dict) -> None:
    """Raise ValueError if any VAT rule in `rules` is not an allowed value."""
    for key in VAT_RULE_DEFAULTS:
        if key in rules and rules[key] not in VAT_RULE_VALUES:
            raise ValueError(
                f"Invalid {key}: {rules[key]!r} — must be one of {', '.join(VAT_RULE_VALUES)}"
            )


def vat_rule(criteria: dict | None, is_auction: bool) -> str:
    """The configured rule for a VAT-elected listing of this sale type."""
    key = "vat_elected_auction" if is_auction else "vat_elected_private"
    return (criteria or {}).get(key, VAT_RULE_DEFAULTS[key])


def vat_action(criteria: dict | None, is_auction: bool, vat_elected) -> str | None:
    """
    'reject', 'manual_check' or 'allow' when VAT is elected; None when VAT
    is not elected or unknown.
    """
    if as_tristate(vat_elected) is not True:
        return None
    return vat_rule(criteria, is_auction)


def as_tristate(value) -> bool | None:
    """True / False / None from a bool, a database 1 / 0, or None."""
    if value is None:
        return None
    return bool(value)


def vat_keyword_scan(text: str) -> tuple[str, str | None]:
    """
    Scan listing text for VAT wording.
    Returns ('elected', keyword), ('clear', keyword) or ('unknown', None).
    Elected keywords preceded by a negation are ignored.
    """
    text = (text or "").lower()
    for kw in VAT_ELECTED_KEYWORDS:
        start = 0
        while (i := text.find(kw, start)) >= 0:
            if not _NEGATION_BEFORE.search(text[:i]):
                return "elected", kw
            start = i + 1
    for kw in VAT_CLEAR_KEYWORDS:
        if kw in text:
            return "clear", kw
    return "unknown", None


def listing_vat_keyword(record: dict) -> str | None:
    """The elected keyword in a listing's title + description, or None."""
    text = (record.get("title") or "") + " " + (record.get("description") or "")
    flag, kw = vat_keyword_scan(text)
    return kw if flag == "elected" else None
