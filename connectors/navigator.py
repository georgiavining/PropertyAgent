"""
Shared navigation utilities.
Handles HTML saving and stripping for all connectors.
"""

import re
import logging
from pathlib import Path
from datetime import date
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

HTML_DIR = Path("data/html")


def save_html(html: str, source_id: str, page_id: str) -> Path:
    """
    Save raw HTML to disk.
    Path: data/html/{source_id}/{date}/{page_id}.html
    """
    today = date.today().isoformat()
    out_dir = HTML_DIR / source_id / today
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / f"{page_id}.html"
    path.write_text(html, encoding="utf-8")
    logger.debug(f"[navigator] Saved HTML: {path}")
    return path


def strip_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Remove boilerplate elements
    for tag in soup.find_all(["nav", "footer", "header", "script", "style",
                               "noscript", "iframe", "svg", "meta", "link"]):
        tag.decompose()

    # Remove elements by common boilerplate class/id patterns
    for tag in soup.find_all(True):
        try:
            attrs = tag.attrs
            if not attrs:
                continue
            cls = " ".join(attrs.get("class") or [])
            tid = attrs.get("id") or ""
            if any(pattern in cls.lower() or pattern in tid.lower() for pattern in [
                "cookie", "banner", "popup", "modal", "newsletter",
                "social", "share", "breadcrumb", "pagination",
                "sidebar", "advert", "promo", "related",
            ]):
                tag.decompose()
        except Exception:
            continue

    base = "https://www.rightmove.co.uk"
    last = None
    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0]
        if "/properties/" not in href:
            continue
        full = href if href.startswith("http") else base + href
        if full != last:
            a.append(f"\n[LINK: {full}]\n")
            last = full

    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()