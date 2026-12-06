"""
Local dashboard for the property agent's results.

    streamlit run dashboard/app.py

Reads the database named in config.yaml read-only. All data comes from
dashboard/data.py; this file only lays it out.

Database and model text is untrusted: it is shown only with st.text, st.code
and st.dataframe, never st.markdown or anything else that renders markdown
or HTML, and only URLs data.safe_url() accepts are linked.

The list view's state (run, ratings, sort) lives in the URL's query
parameters, so opening a listing and going back keeps it.
"""

import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import data  # noqa: E402
from utils.config import load_config  # noqa: E402

LATEST = "latest"   # run picker value: the latest result for each property
SORT_ORDERS = {"High to low": True, "Low to high": False}
COLUMN_WIDTHS = {"New": "small", "Score": "small", "Rating": "medium", "Address": "medium",
                 "Price": "small", "Type": "small", "Warnings": "large"}


def plain(value: str) -> None:
    """Untrusted text, shown as-is and wrapped."""
    st.code(value, language=None, wrap_lines=True)


def lines(items: list[str]) -> None:
    plain("\n".join(f"• {item}" for item in items))


def pairs_table(pairs: list[tuple[str, str]]) -> None:
    st.dataframe([{"Field": k, "Value": v} for k, v in pairs],
                 hide_index=True, use_container_width=True)


def _param_ratings() -> list[str]:
    raw = st.query_params.get("ratings")
    if raw is None:
        return list(data.DEFAULT_RATINGS)
    return [r for r in raw.split(",") if r in data.RATINGS]


def _start_widget(key: str, value) -> None:
    """Start a widget from the URL when the list view is (re)entered."""
    if key not in st.session_state:
        st.session_state[key] = value


# ── List view ────────────────────────────────────────────────────────────────

def list_view(conn) -> None:
    runs = data.list_runs(conn)
    run_ids = [r["run_id"] for r in runs if r["listings"]]
    labels = {r["run_id"]: r["label"] for r in runs}
    labels[LATEST] = "Latest result for each property"

    wanted_run = st.query_params.get("run")
    _start_widget("run", wanted_run if wanted_run in run_ids else LATEST)
    _start_widget("ratings", _param_ratings())
    wanted_sort = st.query_params.get("sort")
    _start_widget("sort", wanted_sort if wanted_sort in data.SORT_KEYS else "Score")
    _start_widget("order", "Low to high" if st.query_params.get("order") == "asc" else "High to low")

    with st.expander("Run details", expanded=st.session_state["run"] != LATEST):
        run_id = st.selectbox("Show", [LATEST] + run_ids, key="run",
                              format_func=lambda r: labels[r])
    records = data.latest_records(conn) if run_id == LATEST else data.run_records(conn, run_id)

    counts = data.rating_counts(records)
    for col, key in zip(st.columns(len(data.RATINGS)), data.RATINGS):
        col.metric(data.RATING_LABELS[key], counts[key])

    filters = st.columns([3, 1, 1])
    ratings = filters[0].multiselect("Ratings", data.RATINGS, key="ratings",
                                     format_func=lambda r: data.RATING_LABELS[r])
    sort_by = filters[1].selectbox("Sort by", data.SORT_KEYS, key="sort")
    order = filters[2].selectbox("Order", list(SORT_ORDERS), key="order")

    st.query_params.update({
        "run": run_id, "ratings": ",".join(ratings), "sort": sort_by,
        "order": "desc" if SORT_ORDERS[order] else "asc",
    })

    newest = data.latest_run(conn)
    st.text(f"Latest run: {data.format_time(newest['started_at']) if newest else data.UNKNOWN}")

    rows = data.table_rows(data.sort_records(data.filter_records(records, ratings),
                                             sort_by, descending=SORT_ORDERS[order]))
    if not rows:
        st.text("No listings match.")
        return
    event = st.dataframe(
        rows, hide_index=True, use_container_width=True,
        column_order=data.TABLE_COLUMNS,
        column_config={c: st.column_config.TextColumn(c, width=w) for c, w in COLUMN_WIDTHS.items()},
        on_select="rerun", selection_mode="single-row",
        # A new key after each visit, so a row selected before opening a
        # listing is not selected again on the way back
        key=f"table-{st.session_state.get('visits', 0)}",
    )
    selected = event.selection.rows
    if selected:
        st.session_state["visits"] = st.session_state.get("visits", 0) + 1
        st.query_params["listing"] = rows[selected[0]]["listing_id"]
        st.rerun()


# ── Investigation view ───────────────────────────────────────────────────────

def back_to_list() -> None:
    if "listing" in st.query_params:
        del st.query_params["listing"]


def detail_view(conn, listing_id: str) -> None:
    detail = data.listing_detail(conn, listing_id)
    if detail is None:
        st.warning("That listing is not in the database.")
        st.button("← Back", on_click=back_to_list)
        return

    # 1. Address, rating, score, links
    plain(detail["address"])
    st.text(f"{detail['rating']}  ·  Score {detail['score']}  ·  "
            f"Last processed {detail['last_processed']} ({detail['runs_seen']})")
    if detail["rating_key"] in (data.PURSUE, data.MONITOR) and not detail["confirmed"]:
        st.warning("Not confirmed. Review the listing before acting on this rating.")
    buttons = st.columns([1, 1, 6])
    if detail["source_url"]:
        buttons[0].link_button("Open listing", detail["source_url"])
    else:
        buttons[0].button("Open listing", disabled=True, help="No http(s) link stored")
    buttons[1].button("← Back", on_click=back_to_list)

    # 2. Checks still needed
    st.subheader("Checks still needed")
    if detail["checks"] is None:
        plain(f"{data.UNKNOWN}: the listing was not scored.")
    elif detail["checks"]:
        lines(detail["checks"])
    else:
        plain("None recorded. This does not mean no checks are needed.")

    # 3. Key facts
    st.subheader("Key facts")
    if detail["facts"]:
        pairs_table(detail["facts"])
    if detail["unknown_facts"]:
        plain(f"{data.UNKNOWN}: " + ", ".join(detail["unknown_facts"]))

    # 4. Headline and summary
    narrative = detail["narrative"]
    st.subheader("Assessment")
    if narrative["status"]:
        plain(narrative["status"])
    else:
        plain(narrative["headline"])
        plain(narrative["summary"])

    # 5. Details
    with st.expander("Full narrative"):
        plain(narrative["narrative"] or narrative["status"])
    for label, key in (("Key risks", "key_risks"), ("Uplift angles", "uplift_angles")):
        with st.expander(label):
            if narrative[key]:
                lines(narrative[key])
            else:
                plain("None stored.")
    with st.expander("Score details"):
        pairs_table(detail["score_details"])
    with st.expander("What was read"):
        pairs_table(detail["read"])
        if detail["brochure_url"]:
            st.link_button("Open brochure", detail["brochure_url"])
        st.caption("Listing text as stored (search results card). "
                   "Listing-page text read during extraction is not stored.")
        plain(detail["listing_text"])


# ── Page ─────────────────────────────────────────────────────────────────────

def main() -> None:
    config = load_config(str(ROOT / "config.yaml"))
    heading = data.page_heading(config.dashboard.client_name, config.dashboard.title)
    st.set_page_config(page_title=heading, layout="wide")

    db_path = Path(config.db_path)
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    try:
        conn = data.connect_readonly(db_path)
    except FileNotFoundError:
        st.title(heading)
        st.error(f"Database not found: {db_path}")
        return

    with closing(conn):
        listing_id = st.query_params.get("listing")
        if listing_id:
            detail_view(conn, listing_id)
        else:
            st.title(heading)
            list_view(conn)


main()
