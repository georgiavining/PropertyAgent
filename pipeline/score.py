"""
Step 4 — Scoring and narrative.
calculate_scores() is pure Python — deterministic, auditable.
generate_narrative() is the one LLM call that does actual reasoning.
"""
 
import json
import logging
import re

from utils.statuses import MODEL_FAILED, NARRATIVE_FAILED  # noqa: F401  (re-exported)
from pipeline.llm import NARRATIVE_MAX_TOKENS, LLMRefusalError, LLMTruncatedError
from utils.vat import as_tristate, listing_vat_keyword, vat_action, vat_rule
 
logger = logging.getLogger(__name__)
 
NARRATIVE_SYSTEM_PROMPT = """You are an investment analyst for a private commercial property buyer 
with the following acquisition strategy:
 
TARGET PROPERTY: Retail or mixed-use commercial in the East Midlands — 
specifically market towns and suburban parades. Not city centres.
 
FINANCIAL CRITERIA:
- Purchase price £200,000–£480,000
- For tenanted: minimum 9% yield on purchase price (assuming -25% on guide)
- For vacant/short lease: must have a clear identifiable uplift angle
- Residential values in the area must exceed £280/sq ft
 
FLAGS (note prominently, not automatic disqualifiers):
- Listed buildings: Grade II manageable; Grade I or II* flag strongly
- WAULT under 2 years or tenant holding over: requires uplift thesis
- Auction properties: confirm no VAT election before proceeding
- Leasehold with short unexpired term: flag lease extension cost/risk
 
RESPONSE FORMAT: Return valid JSON only — no preamble, no markdown.
Keep it short: headline one sentence, opportunity_summary 2-3 sentences,
at most 4 items in each list, and narrative one paragraph of at most 150 words.
{
  "recommendation": "pursue" | "monitor" | "pass",
  "headline": "<one sentence>",
  "opportunity_summary": "<2-3 sentences>",
  "key_risks": ["<risk 1>", "<risk 2>"],
  "uplift_angles": ["<angle 1>"],
  "dd_flags": ["<flag 1>", "<flag 2>"],
  "narrative": "<full paragraph for briefing pack>"
}

Use only the facts supplied. If something is unknown, say so. Do not
add claims about local demand, history or planning.
"""
 
 
# ── Scoring ───────────────────────────────────────────────────────────────────
 
def calculate_scores(record: dict, criteria: dict) -> dict:
    """
    Pure Python scoring. No LLM.
    Reads from the merged record (raw + enriched + extracted).
    Returns a scores dict ready for insertion.
    """
    scores = {}
 
    # — Yield calculation
    rent = record.get("passing_rent_pa")
    price = record.get("price_pence")
 
    if rent and price:
        scores["yield_on_guide"]    = round(rent / (price / 100), 4)
        purchase_price = int((price / 100) * 0.75)
        scores["yield_on_purchase"] = round(rent / purchase_price, 4)
        min_yield = criteria.get("min_yield_on_purchase", 0.09)
        scores["yield_pass"]        = scores["yield_on_purchase"] >= min_yield
        scores["yield_gap"]         = round(scores["yield_on_purchase"] - min_yield, 4)
    else:
        scores["yield_on_guide"]    = None
        scores["yield_on_purchase"] = None
        scores["yield_pass"]        = None   # unknown — don't fail
        scores["yield_gap"]         = None
 
    # — Geography (already checked at T2, but record here for the scorecard)
    lat = record.get("latitude")
    max_lat = criteria.get("max_latitude", 53.23)
    scores["geography_pass"] = (lat is None) or (lat <= max_lat)
 
    # — VAT: the configured rule for this sale type decides (see utils/vat.py).
    # Database values arrive as 1 / 0 / None, so normalise first.
    vat_elected = as_tristate(record.get("vat_elected"))
    is_auction  = bool(record.get("is_auction"))
    vat_reason  = None
    action = vat_action(criteria, is_auction, vat_elected)
    if action is not None:
        vat_reason = f"VAT elected ({'auction' if is_auction else 'private treaty'})"
    elif is_auction:
        # Tier 2 found VAT election wording in the auction listing text, but
        # extraction did not confirm it: the auction rule still applies.
        keyword = listing_vat_keyword(record)
        if keyword:
            action = vat_rule(criteria, is_auction=True)
            vat_reason = f"VAT keyword '{keyword}' in auction listing text"

    if action == "reject":
        scores["vat_pass"] = False
    elif action == "manual_check":
        scores["vat_pass"] = None   # a person decides
    elif action == "allow":
        scores["vat_pass"] = True
    elif vat_elected is None:
        scores["vat_pass"] = None   # unknown
    else:
        scores["vat_pass"] = True   # not elected
 
    # — WAULT flag
    wault = record.get("wault_years")
    holding_over = bool(record.get("holding_over"))
    flag_years = criteria.get("wault_flag_years", 2.0)
    scores["wault_flag"] = holding_over or (wault is not None and wault < flag_years)
 
    # — Listed building flag
    scores["listed_flag"] = bool(record.get("is_listed"))
 
    # — Location
    loc = record.get("location_type")
    scores["location_pass"] = loc != "city_centre"
 
    # — Residential value
    res_psf = record.get("residential_value_psf")
    min_psf = criteria.get("min_residential_value_psf", 280)
    scores["residential_value_pass"] = (res_psf is None) or (res_psf >= min_psf)
 
    # — Hard fails — anything that is definitively False (not None)
    hard_fails = [
        scores["geography_pass"] is False,
        scores["vat_pass"]       is False,
        scores["residential_value_pass"] is False,
    ]
 
    if any(hard_fails):
        scores["total_score"]   = 0.0
        scores["recommendation"] = "pass"
        scores["t4_status"]     = "failed_hard_check"
        scores["manual_check_reasons"] = []
        return scores
 
    # — Numeric score (0–100)
    score = 50.0   # base
 
    # Yield contribution (up to +30)
    if scores["yield_on_purchase"] is not None:
        yp = scores["yield_on_purchase"]
        if yp >= 0.12:
            score += 30
        elif yp >= 0.09:
            score += 15 + (yp - 0.09) / 0.03 * 15
        elif yp >= 0.07:
            score += (yp - 0.07) / 0.02 * 15
        # below 0.07 — no yield contribution, but don't fail if uplift possible
 
    # Residential value premium (up to +10)
    if res_psf and res_psf > min_psf:
        premium_factor = min((res_psf - min_psf) / min_psf, 0.5)
        score += premium_factor * 20
 
    # Penalty for flags
    if scores["wault_flag"]:
        score -= 10
    if scores["listed_flag"]:
        score -= 5   # slight penalty — adds complexity/cost
 
    # VAT unknown on auction — penalise (not when a VAT rule already applies)
    if is_auction and vat_elected is None and action is None:
        score -= 10
 
    scores["total_score"] = round(max(0, min(100, score)), 1)
 
    # — Preliminary recommendation (narrative may override)
    if scores["total_score"] >= 65:
        scores["recommendation"] = "pursue"
    elif scores["total_score"] >= 40:
        scores["recommendation"] = "monitor"
    else:
        scores["recommendation"] = "pass"

    # Too little data, doubtful location, or VAT rule: a person decides
    reasons = []
    if action == "manual_check":
        reasons.append(vat_reason)
    elif action is None and vat_elected is None and as_tristate(record.get("vat_ambiguous")):
        # VAT mentioned but unclear, any sale type: a person reads the wording
        raw = (record.get("vat_raw_text") or "").strip()
        if len(raw) > 150:
            raw = raw[:147] + "..."
        reasons.append(f"VAT position unclear: '{raw}'" if raw else "VAT position unclear")
    if not price:
        reasons.append("no guide price")
    if not rent:
        reasons.append("no passing rent")
    if not scores["location_pass"]:
        reasons.append("location classified as city_centre")
    # Extraction model failed: the figures above come from code checks only,
    # so it can never be pursue or monitor; hard fails above still reject it
    if record.get("t3_status") == MODEL_FAILED:
        error = record.get("extraction_error") or "unknown error"
        reasons.insert(0, f"Tier 3 extraction failed ({error})")
        scores["recommendation"] = "manual_check"
    scores["manual_check_reasons"] = reasons
    if scores["recommendation"] != "pass" and reasons:
        scores["recommendation"] = "manual_check"
 
    scores["t4_status"] = "scored"
    return scores
 
 
# ── Narrative generation ──────────────────────────────────────────────────────
 
def _should_escalate(record: dict, escalate_on: list[str]) -> bool:
    """Determine if this record warrants the escalation model (e.g. Opus)."""
    grade = record.get("listed_grade", "")
    wault = record.get("wault_years")
    tenure = record.get("tenure_type", "")
 
    if "listed_grade_I" in escalate_on and grade == "I":
        return True
    if "listed_grade_II_star" in escalate_on and grade == "II*":
        return True
    if "wault_under_1_year" in escalate_on and wault is not None and wault < 1:
        return True
    if "leasehold_short_unexpired" in escalate_on and tenure == "leasehold":
        if wault is not None and wault < 5:
            return True
 
    return False
 
 
def generate_narrative(
    record: dict,
    scores: dict,
    llm_client,
    narrative_model: str,
    escalation_model: str,
    escalate_on: list[str],
    max_tokens: int = NARRATIVE_MAX_TOKENS,
) -> dict:
    """
    Generate investment narrative using LLM.
    Returns a dict with headline, opportunity_summary, key_risks,
    uplift_angles, dd_flags, narrative, narrative_model.
    max_tokens applies to whichever model runs, the escalation model included.
    If no usable narrative comes back, returns narrative_failed() instead:
    t4_status 'narrative_failed' and a headline giving the reason.
    """
    lid = record.get("listing_id", "?")
    model = escalation_model if _should_escalate(record, escalate_on) else narrative_model
    logger.info(f"[t4] [{lid}] Generating narrative with {model} (max_tokens={max_tokens})")

    # Build a structured summary of everything we know
    record_summary = _build_record_summary(record, scores)

    prompt = f"""Assess this commercial property investment opportunity against the strategy.

Property data:
{record_summary}

Return JSON as specified."""

    try:
        response = llm_client.reason(
            prompt, model=model, system=NARRATIVE_SYSTEM_PROMPT, max_tokens=max_tokens,
        )
    except LLMTruncatedError as e:
        logger.error(
            f"[t4] [{lid}] Narrative TRUNCATED: {e.model} hit max_tokens={e.max_tokens} "
            f"(output_tokens={e.output_tokens}, {len(e.partial_text)} chars received). "
            f"Raise llm.narrative_max_tokens in config.yaml."
        )
        return narrative_failed(scores, model, "response truncated at token limit")
    except LLMRefusalError as e:
        logger.error(f"[t4] [{lid}] Narrative REFUSED by {e.model} (category={e.category})")
        return narrative_failed(scores, model, "model declined the request")
    except Exception as e:
        logger.error(f"[t4] [{lid}] Narrative API call FAILED on {model}: {type(e).__name__}: {e}")
        return narrative_failed(scores, model, "model call failed")

    clean = re.sub(r"```(?:json)?", "", response).strip()
    try:
        result = json.loads(clean)
    except json.JSONDecodeError as e:
        logger.error(
            f"[t4] [{lid}] Narrative INVALID JSON from {model} "
            f"(complete reply, {len(clean)} chars): {e}. Start: {clean[:120]!r}"
        )
        return narrative_failed(scores, model, "model returned invalid JSON")
    if not isinstance(result, dict):
        logger.error(f"[t4] [{lid}] Narrative from {model} is {type(result).__name__}, not an object")
        return narrative_failed(scores, model, "model returned invalid JSON")

    result["narrative_model"] = model
    return result


def narrative_failed(scores: dict, model: str, reason: str) -> dict:
    """The narrative fields for a listing whose narrative could not be generated."""
    return {
        "recommendation":      scores.get("recommendation", "monitor"),
        "headline":            f"Automated assessment unavailable: {reason}",
        "opportunity_summary": "",
        "key_risks":           [],
        "uplift_angles":       [],
        "dd_flags":            [],
        "narrative":           "",
        "narrative_model":     model,
        "t4_status":           NARRATIVE_FAILED,
    }


def _build_record_summary(record: dict, scores: dict) -> str:
    """Build a concise text summary of the property for the LLM prompt."""
    from utils.prices import format_price
 
    lines = [
        f"Address: {record.get('address', 'Unknown')}",
        f"Postcode: {record.get('postcode', 'Unknown')}",
        f"Guide price: {format_price(record.get('price_pence'))}",
        f"Property type: {record.get('property_type_raw', 'Unknown')}",
        f"Source: {record.get('source_id', '')} | Auction: {bool(record.get('is_auction'))}",
        "",
        f"Tenure: {record.get('tenure_type', 'Unknown')}",
        f"Tenant: {record.get('tenant_name', 'Vacant/Unknown')}",
        f"Passing rent (pa): {record.get('passing_rent_pa', 'Unknown')}",
        f"Lease expiry: {record.get('lease_expiry', 'Unknown')}",
        f"WAULT: {record.get('wault_years', 'Unknown')} years",
        f"Holding over: {record.get('holding_over', False)}",
        f"Break clause: {record.get('break_clause_date', 'None')}",
        f"Rent review basis: {record.get('rent_review_basis', 'Unknown')}",
        "",
        f"VAT elected: {record.get('vat_elected', 'Unknown')}",
        f"VAT raw text: {record.get('vat_raw_text', '')}",
        "",
        f"Listed: {record.get('is_listed', False)} | Grade: {record.get('listed_grade', 'N/A')}",
        f"EPC rating: {record.get('epc_rating', 'Unknown')}",
        f"Floor area: {record.get('floor_area_sqm', 'Unknown')} sqm",
        f"Location type: {record.get('location_type', 'Unknown')}",
        f"Location description: {record.get('location_description', '')}",
        "",
        f"Residential values nearby: £{record.get('residential_value_psf', 'Unknown')}/sqft",
        "",
        "SCORES:",
        f"  Yield on guide: {_pct(scores.get('yield_on_guide'))}",
        f"  Yield on purchase (at -25%): {_pct(scores.get('yield_on_purchase'))}",
        f"  Yield pass (≥9%): {scores.get('yield_pass')}",
        f"  VAT pass: {scores.get('vat_pass')}",
        f"  WAULT flag: {scores.get('wault_flag')}",
        f"  Listed flag: {scores.get('listed_flag')}",
        f"  Total score: {scores.get('total_score')}/100",
        f"  Preliminary recommendation: {scores.get('recommendation')}",
    ]
 
    return "\n".join(lines)
 
 
def _pct(val) -> str:
    if val is None:
        return "Unknown"
    return f"{val*100:.1f}%"