"""Resolving `?defect=N` to a frame, and a frame back to N.

Every defect the drive found is a row in `st.session_state["scan_defects"]`, in
route order -- the order they were driven past, which is what the Route page
draws. `?defect=N` names one of those rows by its 1-based position so a find can
be sent to somebody in a link rather than described to them.

Route order, not priority order: on the bundled drive the list runs f00000,
f00026, f00029 and so on. The Overview page sorts a copy by priority to pick its
hero, which is why N and "how bad it is" have nothing to do with each other.

The position is the identifier because it is the only one that already exists.
The defect records carry no stable id of their own, and the frame file is not
unique -- one frame often holds several defects, so a frame cannot name which
one was meant.

Both functions are total. A link that has gone stale, been hand-edited, or
points at a defect whose frame was never shipped resolves to `None`, and the
page says so in a caption. Nothing here raises, because the failure mode this
protects against is a stranger opening a URL somebody pasted into a chat.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# The page a defect link opens. Kept as the source path rather than the URL
# slug because that is the thing `tests/test_nav_pages_exist.py` already pins to
# the filesystem -- a rename that breaks the link breaks that test too.
DEFECTS_PAGE = "pages/2_Defects.py"

# Streamlit builds a page's URL from its filename, dropping the ordering prefix
# and the extension: `pages/2_Defects.py` is served at `/Defects`.
_ORDER_PREFIX = re.compile(r"^[0-9]*[_ -]*")


def defect_to_frame(
    defects: Sequence[dict], n: object, shipped: set[str] | None = None
) -> str | None:
    """The frame file for the Nth defect (1-based), or None.

    `shipped` is the set of frames that exist on disk as both a raw frame and
    an annotated render. Only those can drive the four-stage strip, so a defect
    outside that set is not addressable even though its N is perfectly valid.
    Pass None to skip the check.

    `n` is deliberately typed `object`: it arrives from a URL, so it is a string
    at best and anything at all in practice.
    """
    index = _as_index(n)
    if index is None or not 0 <= index < len(defects):
        return None

    frame = defects[index].get("best_frame")
    if not isinstance(frame, str) or not frame:
        return None
    if shipped is not None and frame not in shipped:
        return None
    return frame


def frame_to_defect(defects: Sequence[dict], frame: str | None) -> int | None:
    """The 1-based N of the first defect on `frame`, or None if there is none.

    A frame often carries several defects and they are not ranked, so "first"
    is simply the earliest row -- an arbitrary but stable choice. The strip
    addresses frames rather than defects, so any N on the right frame opens the
    right picture. A frame with nothing on it -- the strip calls those "Clear
    frame" -- has no N at all, and the page removes the query parameter rather
    than inventing one.
    """
    if not frame:
        return None
    for i, defect in enumerate(defects):
        if defect.get("best_frame") == frame:
            return i + 1
    return None


def page_slug(page_path: str = DEFECTS_PAGE) -> str:
    """The URL segment Streamlit serves a page file at.

    `pages/2_Defects.py` -> `Defects`. Derived rather than written down so a
    renamed page cannot leave a link pointing at a path that no longer exists.
    """
    stem = page_path.rsplit("/", 1)[-1].removesuffix(".py")
    return _ORDER_PREFIX.sub("", stem)


def defect_href(n: int, base_url_path: str = "") -> str:
    """A root-relative link to defect N on the four-stage page.

    Root-relative, never absolute: the app is served from Streamlit Community
    Cloud, from a VPS, and from localhost, and a hard-coded host would be wrong
    on two of the three. `base_url_path` is Streamlit's own
    `server.baseUrlPath`, empty in every deployment so far.
    """
    base = (base_url_path or "").strip("/")
    prefix = f"/{base}" if base else ""
    return f"{prefix}/{page_slug()}?defect={int(n)}"


def _as_index(n: object) -> int | None:
    """`n` as a 0-based index, or None if it is not a usable 1-based position.

    Rejects bools before ints on purpose: `True` is an `int` in Python and
    would otherwise read as defect 1.
    """
    if isinstance(n, bool):
        return None
    if isinstance(n, int):
        value = n
    elif isinstance(n, str):
        try:
            value = int(n.strip())
        except ValueError:
            return None
    else:
        return None
    return value - 1 if value >= 1 else None
