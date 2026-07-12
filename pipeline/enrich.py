"""
Step 2 — Structured data enrichment.
Uses free APIs: postcodes.io, Historic England, EPC register.
No LLM calls. Results written to enriched_listings.
"""

import re
import time
import logging
import requests
import sqlite3
import json
from datetime import datetime, timedelta
from pathlib import Path

from utils.postcode import lookup as postcode_lookup, is_north_of_chesterfield

logger = logging.getLogger(__name__)

# VAT election keywords for quick scan
VAT_ELECTED_KEYWORDS = [
    "opted to tax", "option to tax", "elected for vat",
    "vat elected", "vat will be charged", "vat is payable",
    "subject to vat", "plus vat", "+ vat",
]
VAT_CLEAR_KEYWORDS = [
    "no vat", "not subject to vat", "vat exempt",
    "no option to tax", "vat not applicable",
]


# ── Main enrichment function ─────────────────────────────────────────────────

def enrich_listing(listing: dict, criteria: dict) -> tuple[str, dict]:
    """
    Run all Tier 2 checks on a listing that passed Tier 1.

    Returns:
        (status, enriched_data_dict)
        status is 'pass', 'fail', or 'flag'
    """
    data = {}
    notes = []

    # 1 — Postcode lookup (coordinates, region)
    postcode_data = _lookup_postcode(listing.get("postcode"))
    if postcode_data:
        data.update({
            "latitude":          postcode_data.get("latitude"),
            "longitude":         postcode_data.get("longitude"),
            "region":            postcode_data.get("region"),
            "rural_urban_code":  postcode_data.get("rural_urban"),
        })
    else:
        notes.append("postcode_lookup_failed")

    # 2 — Geography hard cut: north of Chesterfield
    lat = data.get("latitude")
    lon = data.get("longitude")
    max_lat = criteria.get("max_latitude", 53.23)
    if is_north_of_chesterfield(lat, max_lat):
        return "fail", {"t2_notes": f"Latitude {lat:.4f} is north of Chesterfield cut ({max_lat})"}

    # 3 — Listed building check (Historic England)
    listed_data = _check_listed_building(lat, lon)
    data.update(listed_data)

    # 4 — EPC data (floor area, rating)
    epc_data = _get_epc_data(
        listing.get("postcode", ""),
        listing.get("address", "")
    )
    data.update(epc_data)

    # 5 — Residential value benchmark
    postcode_district = _extract_district(listing.get("postcode", ""))
    if postcode_district:
        res_data = _get_residential_value(postcode_district)
        data.update(res_data)

    # 6 — VAT keyword scan on listing text
    combined_text = (
        (listing.get("title") or "") + " " +
        (listing.get("description") or "")
    ).lower()
    vat_flag = _vat_keyword_scan(combined_text)
    data["vat_keyword_flag"] = vat_flag

    # If auction and VAT elected keyword found — hard fail
    if listing.get("is_auction") and vat_flag == "elected":
        return "fail", {**data, "t2_notes": "Auction property with VAT election keyword in description"}

    data["t2_notes"] = "; ".join(notes) if notes else None
    return "pass", data


# ── Postcode lookup ───────────────────────────────────────────────────────────

def _lookup_postcode(postcode: str | None) -> dict | None:
    if not postcode:
        return None
    return postcode_lookup(postcode)


def _extract_district(postcode: str) -> str | None:
    """Extract postcode district, e.g. 'NG1 1AA' → 'NG1'."""
    if not postcode:
        return None
    m = re.match(r"^([A-Z]{1,2}\d{1,2}[A-Z]?)", postcode.upper().replace(" ", ""))
    return m.group(1) if m else None


# ── Historic England listed building check ────────────────────────────────────

LISTED_CACHE_PATH = "data/listed_cache.db"

def _listed_cache():
    Path(LISTED_CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(LISTED_CACHE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS checks (
            postcode TEXT PRIMARY KEY,
            result   TEXT NOT NULL,
            cached_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def _check_listed_building(lat: float | None, lon: float | None) -> dict:
    """
    Query Historic England ArcGIS API by coordinates.
    Returns dict with is_listed, listed_grade, listed_entry_ref.
    """
    if lat is None or lon is None:
        return {"is_listed": None, "listed_grade": None, "listed_entry_ref": None}

    result = {"is_listed": False, "listed_grade": None, "listed_entry_ref": None}

    try:
        delta = 0.001  # roughly 100m bounding box
        resp = requests.get(
            "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/"
            "National_Heritage_List_for_England_NHLE_v02_VIEW/FeatureServer/0/query",
            params={
                "geometry": f"{lon-delta},{lat-delta},{lon+delta},{lat+delta}",
                "geometryType": "esriGeometryEnvelope",
                "inSR": "4326",
                "spatialRel": "esriSpatialRelIntersects",
                "outFields": "Grade,Name,ListEntry",
                "f": "json",
                "resultRecordCount": 5,
            },
            timeout=8
        )
        if resp.status_code == 200:
            features = resp.json().get("features", [])
            if features:
                attrs = features[0].get("attributes", {})
                result = {
                    "is_listed":        True,
                    "listed_grade":     attrs.get("Grade"),
                    "listed_entry_ref": attrs.get("ListEntry"),
                }
    except Exception as e:
        logger.debug(f"[listed_building] API error: {e}")

    return result


# ── EPC data ──────────────────────────────────────────────────────────────────

EPC_BASE = "https://epc.opendatacommunities.org/api/v1/commercial/search"

def _get_epc_data(postcode: str, address: str) -> dict:
    """
    Query the EPC Open Data Communities API.
    Requires ENERGY_PERFORMANCE_CERT_API_KEY in environment if rate-limited.
    Returns floor area and EPC rating.
    """
    import os
    key = os.environ.get("EPC_API_KEY", "")
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Basic {key}"

    if not postcode:
        return {"floor_area_sqm": None, "epc_rating": None}

    try:
        resp = requests.get(
            EPC_BASE,
            params={"postcode": postcode, "size": 5},
            headers=headers,
            timeout=8
        )
        if resp.status_code != 200:
            return {"floor_area_sqm": None, "epc_rating": None}

        rows = resp.json().get("rows", [])
        if not rows:
            return {"floor_area_sqm": None, "epc_rating": None}

        # Take the most recent entry
        row = rows[0]
        return {
            "floor_area_sqm": _parse_float(row.get("floor-area") or row.get("total-floor-area")),
            "epc_rating":     row.get("asset-rating-band") or row.get("energy-rating"),
        }

    except Exception as e:
        logger.debug(f"[epc] Error for {postcode}: {e}")
        return {"floor_area_sqm": None, "epc_rating": None}


def _parse_float(val) -> float | None:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


# ── Residential value benchmark ───────────────────────────────────────────────

RES_VALUE_CACHE_PATH = "data/residential_values.db"

def _res_value_cache():
    Path(RES_VALUE_CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(RES_VALUE_CACHE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS values_by_district (
            district    TEXT PRIMARY KEY,
            median_psf  REAL,
            sample_size INTEGER,
            updated_at  TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def _get_residential_value(district: str) -> dict:
    """
    Get median residential £/sqft for a postcode district.
    Uses local cache updated by the separate refresh script (utils/refresh_prices.py).
    Falls back to Land Registry API if cache is stale or missing.
    """
    cache = _res_value_cache()
    row = cache.execute(
        "SELECT median_psf, sample_size, updated_at FROM values_by_district WHERE district = ?",
        (district.upper(),)
    ).fetchone()

    if row:
        # Use cache if less than 30 days old
        updated = datetime.fromisoformat(row["updated_at"])
        if datetime.utcnow() - updated < timedelta(days=30):
            cache.close()
            return {
                "residential_value_psf":      row["median_psf"],
                "residential_sample_size":    row["sample_size"],
            }

    # Cache miss or stale — try to fetch from Land Registry
    result = _fetch_land_registry_values(district)
    if result["residential_value_psf"]:
        cache.execute(
            "INSERT OR REPLACE INTO values_by_district (district, median_psf, sample_size, updated_at) VALUES (?, ?, ?, ?)",
            (district.upper(), result["residential_value_psf"],
             result.get("residential_sample_size", 0), datetime.utcnow().isoformat())
        )
        cache.commit()

    cache.close()
    return result


def _fetch_land_registry_values(district: str) -> dict:
    """
    Query Land Registry Price Paid API for recent residential sales
    in a postcode district, then compute median £/sqft using EPC floor areas.

    This is a best-effort calculation — if floor area data is unavailable
    we fall back to a simple median price which is less accurate.
    """
    try:
        from datetime import date
        cutoff = (date.today().replace(year=date.today().year - 2)).isoformat()

        # SPARQL query against Land Registry Linked Data
        sparql = f"""
        PREFIX lrppi: <http://landregistry.data.gov.uk/def/ppi/>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

        SELECT ?price ?date WHERE {{
            ?trans lrppi:propertyAddress ?addr ;
                lrppi:pricePaid ?price ;
                lrppi:transactionDate ?date ;
                lrppi:propertyType lrppi:terraced ;
                lrppi:newBuild lrppi:false .
            ?addr lrppi:postcode ?pc .
            FILTER(STRSTARTS(STR(?pc), "{district}"))
            FILTER(?date >= "{cutoff}"^^xsd:date)
        }}
        LIMIT 200
        """

        resp = requests.get(
            "https://landregistry.data.gov.uk/landregistry/query",
            params={"query": sparql, "output": "application/sparql-results+json"},
            timeout=15
        )

        if resp.status_code != 200:
            return {"residential_value_psf": None, "residential_sample_size": 0}

        results = resp.json().get("results", {}).get("bindings", [])
        if not results:
            return {"residential_value_psf": None, "residential_sample_size": 0}

        prices = [float(r["price"]["value"]) for r in results if r.get("price")]

        if not prices:
            return {"residential_value_psf": None, "residential_sample_size": 0}

        # Without floor areas we estimate £/sqft from a typical terraced house
        # floor area of ~90sqm (968sqft) for the district
        TYPICAL_SQFT = 968
        median_price = sorted(prices)[len(prices) // 2]
        median_psf = median_price / TYPICAL_SQFT

        return {
            "residential_value_psf": round(median_psf, 2),
            "residential_sample_size": len(prices),
        }

    except Exception as e:
        logger.debug(f"[land_registry] Error for {district}: {e}")
        return {"residential_value_psf": None, "residential_sample_size": 0}


# ── VAT keyword scan ──────────────────────────────────────────────────────────

def _vat_keyword_scan(text: str) -> str:
    """
    Returns 'elected', 'clear', or 'unknown'.
    """
    for kw in VAT_ELECTED_KEYWORDS:
        if kw in text:
            return "elected"
    for kw in VAT_CLEAR_KEYWORDS:
        if kw in text:
            return "clear"
    return "unknown"
