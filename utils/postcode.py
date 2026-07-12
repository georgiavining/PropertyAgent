"""
Postcode lookup via postcodes.io (free, no key required).
Results are cached in SQLite to avoid repeat API calls for the same postcode.
"""

import re
import requests
import sqlite3
import json
from pathlib import Path


POSTCODE_RE = re.compile(
    r"\b([A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2})\b", re.IGNORECASE
)

CACHE_PATH = "data/postcode_cache.db"


def _get_cache():
    Path(CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS postcodes (
            postcode TEXT PRIMARY KEY,
            data     TEXT NOT NULL,
            cached_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

def _add_space(postcode: str) -> str:
    """Re-add space to a normalised postcode: 'NG60DW' → 'NG6 0DW'."""
    # Inward code is always 3 chars
    if len(postcode) >= 5:
        return postcode[:-3] + " " + postcode[-3:]
    return postcode

def normalise(postcode: str) -> str:
    return postcode.upper().replace(" ", "")

def is_outward_only(postcode: str) -> bool:
    return bool(re.match(r"^[A-Z]{1,2}\d{1,2}[A-Z]?$", normalise(postcode)))


def extract_from_text(text: str) -> str | None:
    """Pull the first UK postcode found in a string."""
    m = POSTCODE_RE.search(text or "")
    return normalise(m.group(1)) if m else None


def lookup(postcode: str) -> dict | None:
    """
    Returns dict with keys:
      latitude, longitude, region, rural_urban, admin_district, postcode_district
    Returns None if lookup fails.
    """
    if not postcode:
        return None

    pc = normalise(postcode)
    cache = _get_cache()

    # Check cache first
    row = cache.execute(
        "SELECT data FROM postcodes WHERE postcode = ?", (pc,)
    ).fetchone()
    if row:
        cache.close()
        return json.loads(row[0])

    # Hit the API
    try:
        if is_outward_only(pc):
            resp = requests.get(f"https://api.postcodes.io/outcodes/{pc}", timeout=5)
        else:
            resp = requests.get(f"https://api.postcodes.io/postcodes/{_add_space(pc)}",timeout=5)

            
        if resp.status_code != 200:
            cache.close()
            return None

        result = resp.json().get("result", {})
        data = {
            "postcode":          result.get("postcode"),
            "postcode_district": result.get("outward_code") or pc[:pc.index(" ")] if " " in pc else pc[:4],
            "latitude":          result.get("latitude"),
            "longitude":         result.get("longitude"),
            "region":            result.get("region"),
            "rural_urban":       result.get("rural_urban"),
            "admin_district":    result.get("admin_district"),
            "admin_county":      result.get("admin_county"),
        }

        # Cache it
        from datetime import datetime
        cache.execute(
            "INSERT OR REPLACE INTO postcodes (postcode, data, cached_at) VALUES (?, ?, ?)",
            (pc, json.dumps(data), datetime.utcnow().isoformat())
        )
        cache.commit()
        cache.close()
        return data

    except Exception:
        cache.close()
        return None


def is_north_of_chesterfield(latitude: float | None, max_lat: float = 53.23) -> bool:
    if latitude is None:
        return False   # can't confirm, don't exclude
    return latitude > max_lat


def postcode_prefix(postcode: str) -> str:
    """Extract the outward code prefix, e.g. 'NG1' → 'NG'."""
    pc = normalise(postcode)
    m = re.match(r"^([A-Z]{1,2})", pc)
    return m.group(1) if m else ""
