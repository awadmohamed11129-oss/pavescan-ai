"""Make every page survive being the first one a stranger opens.

Before this, four of the six pages stopped with a variant of "No detection
results found. Run detection first." Anyone arriving from a shared link — which
is the entire audience this redesign is for — hit a dead end on whichever page
the link pointed at, and the only way forward was to find the Overview page and
press a button they had not been told about.

The bundled scan is already a finished result on disk, so there is nothing to
compute: loading it is a JSON read. Pages call this instead of guarding on
session state themselves.
"""

from __future__ import annotations

import streamlit as st

from src.demo.samples import demo_scan_available, load_demo_scan


def scan_is_loaded() -> bool:
    return bool(st.session_state.get("detection_results"))


def ensure_scan_loaded() -> bool:
    """True once there is something to draw; False means the caller should stop.

    Loads the bundled drive on a cold arrival. A load that fails is reported in
    place rather than raised: a truncated or hand-edited ``results.json`` would
    otherwise put a traceback on the first screen a visitor sees.
    """
    if scan_is_loaded():
        return True

    if not demo_scan_available():
        st.info(
            "Nothing is loaded yet. Open **Try it yourself** to run the detector "
            "on a sample photo or on your own."
        )
        st.page_link(
            "pages/3_Inspect.py",
            label="Try it yourself",
            icon=":material/add_photo_alternate:",
        )
        return False

    try:
        load_demo_scan()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"The bundled drive could not be loaded: {exc}")
        return False
    return True
