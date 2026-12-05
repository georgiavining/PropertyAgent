"""
VAT election rules, shared by Tier 2 (keyword scan), Tier 3 (extraction) and
Tier 4 (scoring).

Rules come only from the criteria dict passed in, never from global config,
so a different criteria dict (e.g. per client) can be used without changes
here. Missing keys fall back to the defaults below.
"""

import re
from typing import NamedTuple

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


class VatFinding(NamedTuple):
    status: str               # 'elected', 'clear' or 'unknown'
    keyword: str | None       # what matched, e.g. 'plus vat' or 'VAT: Applicable'
    evidence: str | None      # the listing text it came from (original case)


# A label line: "VAT", "VAT:", "VAT: Not applicable", "VAT applicable: No",
# "VAT is applicable? No", "VAT - Applicable". A bare "VAT" / "VAT:" takes
# its value from the next non-empty line.
_LABEL_LINE = re.compile(
    r"^\s*(?P<label>vat(?:\s+(?:is\s+)?applicable)?)\s*"
    r"(?:(?P<sep>[:?]|\s[-–])\s*(?P<value>.*?))?\s*$",
    re.IGNORECASE,
)

# Checked before any positive wording: these values mean VAT is not elected.
_NEGATIVE_VALUE = re.compile(
    r"^\s*(?:no\b|n/?a\b|none\b|nil\b|not\b|exempt\b)"
    r"|\bnot\s+(?:be\s+)?(?:applicable|payable|chargeable|charged|elected|opted|subject)\b"
    r"|\bhas\s+not\b|\bexempt\b|\bno\s+vat\b",
    re.IGNORECASE,
)
_POSITIVE_VALUE = re.compile(
    r"^\s*(?:yes\b|applicable\b|payable\b|chargeable\b|elected\b|opted\b"
    r"|(?:is|will\s+be)\s+(?:payable|applicable|chargeable|charged)\b"
    r"|(?:the\s+)?property\s+(?:has\s+been|is)\s+(?:opted|elected)\b)",
    re.IGNORECASE,
)

# Inline wording meaning VAT is charged on the property or its price
VAT_ELECTED_PHRASES = VAT_ELECTED_KEYWORDS + [
    "vat applicable", "vat is applicable", "vat will be applicable",
    "vat chargeable", "vat is chargeable", "vat will be payable",
]
# "VAT applicable? No" written inline
_NEGATIVE_ANSWER_AFTER = re.compile(r"^\s*[:?\-–]?\s*(?:no|n/?a|none|nil)\b", re.IGNORECASE)

# VAT on these is not about the property or its price, so it doesn't count
_FEE_OR_RENT = re.compile(
    r"buyer'?s?'?\s+premium|\bpremium\b|\badmin(?:istration)?\b|\bfees?\b|\blegal\b"
    r"|\bcosts?\b|\bservice\s+charge|\binsurance\b|\bdeposit\b|\bcommission\b"
    r"|\brent(?:al|s)?\b|\bper\s+annum\b|\bpax?\b|\bp\.a\.?|\bper\s+year\b"
    r"|\bsearch(?:es)?\b|\bcontribution\b",
    re.IGNORECASE,
)
# Clause boundaries; commas and full stops inside numbers (£1,500, £1.5m) don't
# count. A colon is not a boundary, so "Administration fee: £1,200 + VAT" stays
# one clause with its label.
_CLAUSE_BOUNDARY = re.compile(
    r"[;\n]|\.(?!\d)|,(?!\d{3})|\b(?:and|but|whilst|while|with)\b", re.IGNORECASE
)

# Inline wording meaning VAT is not charged
VAT_CLEAR_PHRASES = VAT_CLEAR_KEYWORDS + [
    "vat is not applicable", "vat is not payable", "vat is not chargeable",
    "vat will not be charged", "vat will not be payable",
    "not elected for vat", "not opted to tax",
]

_TOGC = re.compile(r"\btogc\b|transfer\s+of\s+(?:a\s+|the\s+)?going\s+concern", re.IGNORECASE)


def vat_text_check(text: str) -> VatFinding:
    """
    Decide from listing text alone whether VAT is elected on the property.
    Elected wording wins over clear wording anywhere in the text. VAT wording
    about fees, premiums, service charges or rent is ignored.
    """
    lines = (text or "").split("\n")
    elected, clear = [], []
    used = set()   # lines already handled as a label or its value

    # 1 — Label layouts. Negative values are checked first.
    for i, line in enumerate(lines):
        m = _LABEL_LINE.match(line)
        if not m:
            continue
        label, sep, value = m.group("label"), m.group("sep"), m.group("value") or ""
        value_line = None
        if not value:
            if sep is None and label.lower() != "vat":
                # "VAT applicable" on its own line is a statement, not a label
                elected.append(VatFinding("elected", label.lower(), line.strip()))
                used.add(i)
                continue
            value_line = next((j for j in range(i + 1, len(lines)) if lines[j].strip()), None)
            if value_line is None:
                continue
            value = lines[value_line].strip()
        evidence = (line.strip() if value_line is None
                    else f"{line.strip()} {value}")
        keyword = f"{label}: {value}"[:60]
        used.add(i)
        if value_line is not None:
            used.add(value_line)
        if _NEGATIVE_VALUE.search(value):
            clear.append(VatFinding("clear", keyword, evidence))
        elif label.lower() != "vat" and re.match(r"\s*yes\b", value, re.IGNORECASE):
            elected.append(VatFinding("elected", keyword, evidence))
        elif _POSITIVE_VALUE.search(value) and not _FEE_OR_RENT.search(_first_clause(value)):
            elected.append(VatFinding("elected", keyword, evidence))

    # 2 — Inline phrases on the remaining lines
    for i, line in enumerate(lines):
        if i in used:
            continue
        low = line.lower()
        for kw in VAT_ELECTED_PHRASES:
            start = 0
            while (pos := low.find(kw, start)) >= 0:
                start = pos + 1
                if _NEGATION_BEFORE.search(low[:pos]):
                    continue
                if _NEGATIVE_ANSWER_AFTER.match(low[pos + len(kw):]):
                    clear.append(VatFinding("clear", kw, line.strip()))
                    continue
                if _FEE_OR_RENT.search(_clause_at(line, pos, pos + len(kw))):
                    continue
                elected.append(VatFinding("elected", kw, line.strip()))
        for kw in VAT_CLEAR_PHRASES:
            if kw in low:
                clear.append(VatFinding("clear", kw, line.strip()))

    if elected:
        return elected[0]
    if clear:
        return clear[0]
    return VatFinding("unknown", None, None)


def _clause_at(text: str, start: int, end: int) -> str:
    """The clause of `text` containing text[start:end]."""
    left = 0
    for b in _CLAUSE_BOUNDARY.finditer(text, 0, start):
        left = b.end()
    b = _CLAUSE_BOUNDARY.search(text, end)
    right = b.start() if b else len(text)
    return text[left:right]


def _first_clause(text: str) -> str:
    b = _CLAUSE_BOUNDARY.search(text)
    return text[:b.start()] if b else text


def togc_sentence(text: str) -> str | None:
    """The sentence mentioning a TOGC (transfer of a going concern), or None."""
    for line in (text or "").split("\n"):
        if _TOGC.search(line):
            for sentence in re.split(r"(?<=[.!?])\s+", line.strip()):
                if _TOGC.search(sentence):
                    return sentence
    return None


def vat_keyword_scan(text: str) -> tuple[str, str | None]:
    """('elected' | 'clear' | 'unknown', what matched) — see vat_text_check."""
    finding = vat_text_check(text)
    return finding.status, finding.keyword


def listing_vat_keyword(record: dict) -> str | None:
    """The elected keyword in a listing's title + description, or None."""
    text = (record.get("title") or "") + " " + (record.get("description") or "")
    flag, kw = vat_keyword_scan(text)
    return kw if flag == "elected" else None
