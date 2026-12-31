"""One cached street lookup, shared by the Report and the Map page.

Both pages need the same answer -- which street is this stretch of road, and
which street is this defect on -- and both would otherwise compute it
themselves. `src/reporting/counts.py` exists because three pages each rolled
their own defect tally and drifted apart; there is no reason to repeat that
here, and two reasons not to: matching the demo scan costs about a second even
on a warm cache, and the two pages would be free to feed it different defect
lists and print different street PCIs.

So the exclusion, the cache key and the call all live here.

**Covers are dropped before matching.** The Report scores 353 defects, not the
raw 361, and the street segments have to score the same set or the two cuts of
the route stop being comparable.

**The result is memoised per scan.** A cold OpenStreetMap fetch is about 94
seconds and Streamlit renders synchronously, so an unmemoised call would be a
blank page for a minute and a half every rerun. The defects and the coords
are not part of the cache key -- Streamlit skips arguments whose name starts with an underscore --
because hashing several hundred defects on every rerun would cost more than
the lookup it protects. `scan_key` carries the identity instead: the scan's
path plus the size of what was handed over, so re-running a scan in place is a
different key rather than a stale hit. The entry expires after `CACHE_TTL_S`,
because "no streets" is also what a hung Overpass looks like and that answer
must not outlive the outage.

**Nothing here can raise.** Street naming is a nicety; the Report page is not.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import streamlit as st

from src.mapping.streets import StreetSegment, segments_by_street
from src.reporting.counts import defect_counts

log = logging.getLogger(__name__)


# A miss expires instead of lasting the life of the process. `[]` is a
# legitimate return value here -- osmnx missing, nothing matched -- and it is
# also what one hung Overpass request produces, and the two are
# indistinguishable from the outside. Without a TTL the second kind of `[]`
# meant no street names on that scan until the server was restarted. Ten
# minutes is short enough that a reload after a hiccup gets streets back, and
# long enough that a genuinely unavailable Overpass is not re-queried per page
# view. A hit costs about a second on the committed graph cache.
CACHE_TTL_S = 600


@st.cache_data(
    show_spinner="Matching the route to street names...",
    max_entries=4,
    ttl=CACHE_TTL_S,
)
def street_segments_for_scan(
    _defects: list[dict],
    _coords: Mapping[str, tuple[float | None, float | None]],
    scan_key: str | None = None,
) -> list[StreetSegment]:
    """Street-bounded segments for one scan, or `[]` if there are none.

    `[]` is the documented signal to keep today's chainage labels -- it is what
    every caller gets when osmnx is missing, Overpass is down, the cache is
    cold with the network off, or nothing matched. Never an exception.
    """
    if not _defects or not _coords:
        return []

    # The same exclusion the Report and the Map apply before counting, so the
    # street PCI is scored on exactly the defects the page shows.
    counted = defect_counts(_defects).counted
    if not counted:
        return []

    try:
        return segments_by_street({"defects": counted, "coords": _coords})
    except Exception as exc:  # noqa: BLE001 — street naming must never take a page down
        log.debug("street segments unavailable for %s: %s", scan_key, exc)
        return []


def street_segments_for_session() -> list[StreetSegment]:
    """Street segments for whatever scan is open, or `[]` for none.

    The photo-upload path has no route, so it takes the empty branch and never
    pays for any of this.
    """
    defects = st.session_state.get("scan_defects")
    coords = st.session_state.get("scan_coords")
    if not defects or not coords:
        return []
    scan = st.session_state.get("active_scan")
    return street_segments_for_scan(
        defects, coords, f"{scan}|{len(defects)}|{len(coords)}"
    )
