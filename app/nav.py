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
"""

import streamlit as st

# (path, label, icon) in the order a first-time visitor should meet them.
# Paths stay relative to the entrypoint file, which is what st.page_link and
# st.switch_page both expect.
_PAGES: list[tuple[str, str, str]] = [
    ("dashboard.py", "Overview", ":material/home:"),
    ("pages/1_Upload.py", "Upload photos", ":material/add_photo_alternate:"),
    ("pages/2_Detection.py", "Detection", ":material/search:"),
    ("pages/3_Map.py", "Map", ":material/map:"),
    ("pages/4_Report.py", "Report", ":material/description:"),
    ("pages/5_Scans.py", "Dashcam scans", ":material/videocam:"),
    ("pages/6_Evidence.py", "Evidence & limits", ":material/fact_check:"),
]


def sidebar_nav() -> None:
    """Render the app navigation. Call once, right after set_page_config."""
    with st.sidebar:
        for path, label, icon in _PAGES:
            st.page_link(path, label=label, icon=icon)
        st.divider()
