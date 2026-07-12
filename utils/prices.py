"""
Price parsing helpers.
UK property listings express prices in many ways:
  "£280,000", "280000", "£280k", "£280,000 + VAT",
  "Guide price: £280,000 - £320,000", "POA", "*£295,000"
All functions return pence (int) or None.
"""

import re


# Patterns for price extraction
_PRICE_RANGE = re.compile(r"£?([\d,]+)\s*[-–—to]+\s*£?([\d,]+)", re.IGNORECASE)
_SINGLE_PRICE = re.compile(r"£([\d,]+(?:\.\d+)?)\s*([kKmM]?)(?!\d)", re.IGNORECASE)
_POA = re.compile(r"\bP\.?O\.?A\.?\b|\bprice on application\b", re.IGNORECASE)


def parse_price(text: str | None) -> int | None:
    if not text:
        return None

    text = text.strip()

    text = re.sub(r"^Starting Bid:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^Lot\s+\d+\s+-\s+", "", text, flags=re.IGNORECASE)
    text = text.replace("Plus", "").strip()

    # Strip floor area and other trailing info that EIG appends to price
    text = re.sub(r'(\d{3}),(\d{3})\d.*', r'\1,\2', text)
    text = re.split(r'\n', text)[0]
    text = text.strip()

    if _POA.search(text):
        return None

    # Range — take lower bound
    m = _PRICE_RANGE.search(text)
    if m:
        return _to_pence(m.group(1), "")

    # Single price
    m = _SINGLE_PRICE.search(text)
    if m:
        return _to_pence(m.group(1), m.group(2))
    

    return None


def _to_pence(number_str: str, suffix: str) -> int | None:
    try:
        value = float(number_str.replace(",", ""))
        suffix = suffix.lower()
        if suffix == "k":
            value *= 1_000
        elif suffix == "m":
            value *= 1_000_000
        return int(value * 100)
    except (ValueError, TypeError):
        return None


def format_price(pence: int | None) -> str:
    if pence is None:
        return "POA"
    pounds = pence / 100
    if pounds >= 1_000_000:
        return f"£{pounds/1_000_000:.2f}m"
    if pounds >= 1_000:
        return f"£{int(pounds):,}"
    return f"£{int(pounds)}"


def purchase_price_assumption(guide_pence: int, discount: float = 0.25) -> int:
    """Calculate assumed purchase price at a given discount to guide."""
    return int(guide_pence * (1 - discount))


def yield_on_price(annual_rent: int, price: int) -> float | None:
    """Returns gross yield as a decimal, e.g. 0.095 = 9.5%."""
    if not annual_rent or not price or price == 0:
        return None
    return annual_rent / price
