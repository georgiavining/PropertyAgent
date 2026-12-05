"""
Report writer — assembles the markdown briefing report from shortlisted properties.
No LLM calls here. Pure formatting from structured data already in SQLite.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

from pipeline.extract import MODEL_FAILED
from pipeline.score import NARRATIVE_FAILED
from utils.prices import format_price
from utils.vat import as_tristate, togc_sentence

logger = logging.getLogger(__name__)


def write_report(
    shortlist: list[dict],
    run_id: str,
    run_stats: dict,
    reports_dir: str,
) -> Path:
    """
    Write the markdown report for this run.
    Returns the path to the generated file.
    """
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    date_str = datetime.utcnow().strftime("%Y-%m-%d")
    report_path = Path(reports_dir) / f"{date_str}_run_{run_id}.md"

    lines = []
    lines += _header(run_id, date_str, run_stats, shortlist)

    if not shortlist:
        lines.append("\n_No properties met all criteria this run._\n")
    else:
        for i, prop in enumerate(shortlist, 1):
            lines += _property_section(i, prop)

    lines += _footer(run_stats)

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Report written: {report_path}")
    return report_path


def _header(run_id, date_str, stats, shortlist) -> list[str]:
    pursue  = sum(1 for p in shortlist if p.get("recommendation") == "pursue")
    monitor = sum(1 for p in shortlist if p.get("recommendation") == "monitor")
    manual  = sum(1 for p in shortlist if p.get("recommendation") == "manual_check")
    failed  = sum(1 for p in shortlist if _narrative_failed(p))
    # From the run's own count when there is one; --report-only uses the shortlist
    extract_failed = stats.get("extractions_failed")
    if extract_failed is None:
        extract_failed = sum(1 for p in shortlist if p.get("t3_status") == MODEL_FAILED)

    lines = [
        f"# Property search report — {date_str}",
        "",
        f"**Run ID:** `{run_id}`  ",
        f"**Generated:** {datetime.utcnow().strftime('%d %B %Y %H:%M UTC')}",
        "",
        "## Run summary",
        "",
        f"| Stage | Count |",
        f"|---|---|",
        f"| Listings found | {stats.get('listings_found', 0)} |",
    ]
    # Runs made before new listings were counted have None: say nothing
    # rather than show a wrong figure.
    if stats.get("listings_new") is not None:
        lines.append(f"| — New (not seen in earlier runs) | {stats['listings_new']} |")
    lines += [
        f"| Passed Tier 1 (price / type / postcode) | {stats.get('listings_t1_pass', 0)} |",
        f"| Passed Tier 2 (geography / listed / EPC) | {stats.get('listings_t2_pass', 0)} |",
        f"| Passed Tier 3 (brochure extraction) | {stats.get('listings_t3_pass', 0)} |",
    ]
    if extract_failed:
        lines.append(f"| — Tier 3 model call failed (sent to manual check) | {extract_failed} |")
    lines += [
        f"| **Shortlisted** | **{stats.get('listings_shortlisted', 0)}** |",
        f"| — Pursue | {pursue} |",
        f"| — Monitor | {monitor} |",
        f"| — Needs manual check | {manual} |",
        "",
    ]
    if failed:
        lines += [
            f"> ❌ **Automated assessment unavailable for {failed} shortlisted "
            f"propert{'y' if failed == 1 else 'ies'}** — marked _(unassessed)_ below. "
            "Their scores, figures and warnings come from structured data; "
            "review them manually.",
            "",
        ]
    if extract_failed:
        lines += [
            f"> ❌ **Extraction model call failed for {extract_failed} "
            f"propert{'y' if extract_failed == 1 else 'ies'}** — sent to manual check "
            "(or rejected by a code check); the reason is given under each. "
            "They will be extracted again on the next run.",
            "",
        ]
    truncated = stats.get("truncated_pages") or []
    if truncated:
        lines += [
            f"> ❌ **{len(truncated)} results page(s) were cut off during extraction** — "
            "listings on them may be missing from this run:",
            ">",
        ]
        lines += [f"> - {sid}: {url}" for sid, url in truncated]
        lines.append("")
    lines += [
        "---",
        "",
        "## Shortlisted properties",
        "",
    ]
    return lines


def _property_section(index: int, prop: dict) -> list[str]:
    rec = prop.get("recommendation", "monitor").upper()
    rec_emoji = {"PURSUE": "🟢", "MONITOR": "🟡", "MANUAL_CHECK": "🟠", "PASS": "🔴"}.get(rec, "⚪")

    yield_pct = _pct(prop.get("yield_on_purchase"))
    yield_guide_pct = _pct(prop.get("yield_on_guide"))
    wault = prop.get("wault_years")
    wault_str = f"{wault:.1f} years" if wault else "Unknown"

    failed = _narrative_failed(prop)
    extract_error = prop.get("extraction_error") if prop.get("t3_status") == MODEL_FAILED else None
    unassessed = " (unassessed)" if failed or extract_error else ""

    lines = [
        f"## {index}. {prop.get('title', 'Unknown property')}",
        "",
        f"**Recommendation: {rec_emoji} {rec}{unassessed}**  ",
        f"**Score:** {prop.get('total_score', 0):.0f}/100",
        "",
        "### Key facts",
        "",
        f"| | |",
        f"|---|---|",
        f"| Address | {prop.get('address', '—')} |",
        f"| Postcode | {prop.get('postcode', '—')} |",
        f"| Guide price | {format_price(prop.get('price_pence'))} |",
        f"| Source | {prop.get('source_id', '—')}{' (auction)' if prop.get('is_auction') else ''} |",
        f"| Tenure | {(prop.get('tenure_type') or 'Unknown').replace('_', ' ').title()} |",
        f"| Tenant | {prop.get('tenant_name', 'Vacant / unknown')} |",
        f"| Passing rent (pa) | {format_price(prop['passing_rent_pa'] * 100) if prop.get('passing_rent_pa') else 'Unknown'} |",
        f"| WAULT | {wault_str} |",
        f"| Yield on guide | {yield_guide_pct} |",
        f"| Yield on purchase (−25%) | {yield_pct} |",
        f"| EPC | {prop.get('epc_rating', '—')} |",
        f"| Listed | {_listed_str(prop)} |",
        f"| VAT | {_vat_str(prop)} |",
        f"| Location type | {_location_str(prop)} |",
        f"| Residential £/sqft nearby | {_res_value_str(prop)} |",
        "",
    ]

    # Headline and narrative
    if extract_error:
        lines += [
            "### Assessment",
            "",
            f"> ❌ **Extraction model call failed** ({extract_error}) — lease, rent "
            "and tenant figures were not extracted. VAT, auction and other code "
            "checks still ran. Review the listing manually.",
            "",
        ]
    elif failed:
        prefix = "Automated assessment unavailable: "
        headline = prop.get("headline") or ""
        reason = headline[len(prefix):] if headline.startswith(prefix) else ""
        lines += [
            "### Assessment",
            "",
            "> ❌ **Automated assessment unavailable**"
            + (f" ({reason})" if reason else "")
            + " — the recommendation is from the score alone. Figures and warnings "
            "here come from structured data; review the listing manually.",
            "",
        ]
    elif prop.get("headline"):
        lines += [
            "### Assessment",
            "",
            f"_{prop['headline']}_",
            "",
        ]

    if prop.get("opportunity_summary"):
        lines += [prop["opportunity_summary"], ""]

    if prop.get("narrative"):
        lines += [prop["narrative"], ""]

    # Flags
    key_risks = _parse_json_list(prop.get("key_risks"))
    uplift    = _parse_json_list(prop.get("uplift_angles"))
    dd_flags  = _parse_json_list(prop.get("dd_flags"))

    if key_risks:
        lines += ["**Key risks**", ""]
        lines += [f"- {r}" for r in key_risks]
        lines.append("")

    if uplift:
        lines += ["**Uplift angles**", ""]
        lines += [f"- {u}" for u in uplift]
        lines.append("")

    if dd_flags:
        lines += ["**Due diligence flags**", ""]
        lines += [f"- {d}" for d in dd_flags]
        lines.append("")

    # WAULT / lease warning box
    if prop.get("wault_flag"):
        lines += [
            "> ⚠️ **Short lease / holding over** — uplift thesis required before proceeding.",
            "",
        ]

    if prop.get("listed_flag"):
        grade = prop.get("listed_grade", "unknown grade")
        lines += [
            f"> 🏛️ **Listed building** (Grade {grade}) — additional consent requirements apply.",
            "",
        ]

    # VAT warnings (database values are 1 / 0 / None)
    vat_elected = as_tristate(prop.get("vat_elected"))
    vat_keyword = prop.get("is_auction") and prop.get("vat_keyword_flag") == "elected"
    togc = togc_sentence(prop.get("vat_raw_text") or "")
    vat_raw = (prop.get("vat_raw_text") or "").strip()
    if vat_elected is True and togc:
        lines += [
            "> ⚠️ **VAT elected — TOGC expected.** The listing says: "
            f"\"{togc}\" Confirm with the legal pack that the TOGC conditions "
            "will be met before proceeding.",
            "",
        ]
    elif vat_elected is True:
        lines += [
            "> ⚠️ **VAT elected** — confirm VAT treatment before proceeding.",
            "",
        ]
    elif vat_elected is None and as_tristate(prop.get("vat_ambiguous")):
        lines += [
            "> ⚠️ **VAT position unclear** — "
            + (f"the listing says: \"{vat_raw}\" " if vat_raw else "")
            + "Check the legal pack before proceeding.",
            "",
        ]
    elif vat_keyword:
        lines += [
            "> ⚠️ **VAT election wording in listing text** — confirm VAT treatment before bidding at auction.",
            "",
        ]
    elif prop.get("is_auction") and vat_elected is None:
        lines += [
            "> ⚠️ **VAT status unconfirmed** — confirm before bidding at auction.",
            "",
        ]

    # Links
    lines += [
        "### Links",
        "",
        f"- [Portal listing]({prop.get('url', '#')})",
    ]
    if prop.get("brochure_path"):
        lines.append(f"- [Brochure PDF]({prop['brochure_path']})")

    lines += ["", "---", ""]
    return lines


def _footer(stats: dict) -> list[str]:
    return [
        "",
        "---",
        "",
        "_Report generated by property-agent. "
        "All data extracted automatically — verify key figures before proceeding._",
        "",
    ]


# ── Formatting helpers ────────────────────────────────────────────────────────

def _pct(val) -> str:
    if val is None:
        return "—"
    return f"{val*100:.1f}%"


def _location_str(prop: dict) -> str:
    loc = (prop.get("location_type") or "—").replace("_", " ").title()
    override = prop.get("location_override")
    if override:
        # Table cell: no pipes or line breaks
        reason = " ".join(override.replace("|", "/").split())
        loc += f" ⚠️ changed by code check from City Centre — {reason}"
    return loc


def _listed_str(prop: dict) -> str:
    if not prop.get("is_listed"):
        return "No"
    grade = prop.get("listed_grade")
    return f"Yes — Grade {grade}" if grade else "Yes"


def _vat_str(prop: dict) -> str:
    elected = as_tristate(prop.get("vat_elected"))
    ambig   = prop.get("vat_ambiguous")
    if elected is True:
        togc = togc_sentence(prop.get("vat_raw_text") or "")
        return "Elected ⚠️ (TOGC expected)" if togc else "Elected ⚠️"
    if elected is False:
        return "Not elected ✓"
    if ambig:
        return "Ambiguous — check legal pack"
    return "Not confirmed"


def _narrative_failed(prop: dict) -> bool:
    if prop.get("t4_status") == NARRATIVE_FAILED:
        return True
    # Rows written before t4_status recorded the failure
    return (prop.get("headline") or "").startswith("Narrative generation failed")


def _res_value_str(prop: dict) -> str:
    psf = prop.get("residential_value_psf")
    if psf is None:
        return "—"
    status = "✓" if psf >= 280 else "⚠️ below threshold"
    return f"£{psf:.0f} {status}"


def _parse_json_list(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []
