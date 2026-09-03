"""Sidebar navigation.

Streamlit's built-in ``pages/`` navigation is switched off
(``client.showSidebarNavigation = false`` in ``.streamlit/config.toml``)
because it derives every label from the filename. That gave us two visible
defects: the entry point rendered as a lowercase **"dashboard"**, and every
file in ``pages/`` appeared whether or not it belonged in the nav — a leading
underscore does *not* hide a page (``script_runner._mpa_v1`` filters only
dot-prefixed files and ``__init__.py``).

Defining the nav here gives each page a real title, a real icon and a fixed
order, and keeps archived pages out of it entirely.

The labels are written for someone who has never seen the app. Round 8's
council read the old set cold and could not tell "Detection" from "Scans", or
guess that "Evidence & limits" was the page proving the tool is honest rather
than a legal disclaimer. Each label now says what the page *does* for the
reader, in words that do not need the product explained first.
"""

import streamlit as st

# (path, label, icon) in the order a first-time visitor should meet them:
# what was found, where it was, how it was found, try it, take the report,
# then what it gets wrong. Paths stay relative to the entrypoint file, which is
# what st.page_link and st.switch_page both expect.
#
# Evidence stays LAST on purpose and tests/test_evidence_page.py asserts it:
# the honest limitations belong after the claims they qualify, not before.
#
# DEFECTS_PAGE is named because the Report links to it -- a worst segment can be
# opened on the frame its worst defect was photographed on. A second literal
# path elsewhere in the app is a path that will one day disagree with this list.
DEFECTS_PAGE = "pages/2_Defects.py"

_PAGES: list[tuple[str, str, str]] = [
    ("dashboard.py", "Overview", ":material/home:"),
    ("pages/1_Route.py", "The route", ":material/map:"),
    (DEFECTS_PAGE, "How it finds them", ":material/search:"),
    ("pages/3_Inspect.py", "Try it yourself", ":material/add_photo_alternate:"),
    ("pages/4_Report.py", "Report", ":material/description:"),
    ("pages/6_Evidence.py", "What it gets wrong", ":material/fact_check:"),
]


def sidebar_nav() -> None:
    """Render the app navigation. Call once, right after set_page_config."""
    with st.sidebar:
        for path, label, icon in _PAGES:
            st.page_link(path, label=label, icon=icon)
        st.divider()
