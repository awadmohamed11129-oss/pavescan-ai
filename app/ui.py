"""Shared chrome for the Asphalt visual identity.

Nearly all of the identity lives in ``.streamlit/config.toml`` as native theme
tokens. This module holds the three things tokens cannot express, and the two
components that were previously copy-pasted between pages.

Import once per page, right after ``set_page_config``, next to ``sidebar_nav()``.
"""

from __future__ import annotations

import streamlit as st

# The Asphalt ramp. Road-paint white -> high-vis yellow -> warning red is the
# colour language already painted on the road being surveyed.
INK = "#EDEAE4"  # road-paint white
INK_DIM = "#C9C6BC"
# LABEL is used for text on BOTH grounds, and PANEL is the tighter of the two.
# #8A857A measures 4.78:1 on GROUND but only 4.32:1 on PANEL, which is where the
# Report's priority tiles put it -- so it failed AA on the surface it is most
# used on. #8F8A7F is 5.11:1 / 4.61:1. Measured 2026-09-03, contrast_sweep.py.
LABEL = "#8F8A7F"
# NOTE is for note TEXT, so it has to clear AA: #75705F measures 3.55:1 on the
# ground and fails. #9A958A is 5.89:1. The dimmer value survives as RULE_DIM for
# hairlines and axes, where contrast minimums do not apply.
NOTE = "#9A958A"
RULE_DIM = "#75705F"
RULE = "#4A463F"
PANEL = "#242220"
GROUND = "#1A1917"
ACCENT = "#F2C200"  # high-vis yellow

# Priority ink for on-screen surfaces. Deliberately NOT src.mapping.geo's
# PRIORITY_COLORS: that set is the stock traffic-light palette (#FF1744 neon red
# through #00C853 neon green), which is correct on the printed PDF and wrong on
# a mineral-dark screen. src/ is untouched, so the PDF keeps its own set.
PRIORITY_INK = {
    "critical": "#DC675A",
    "urgent": "#E07B1E",
    "monitor": "#F2C200",
    "routine": "#C9C6BC",
}

# The five D6433 condition ratings, on the Asphalt ramp: road-paint white
# through high-vis yellow to warning red. src/reporting/generator.py's
# PCI_RATINGS carries its own traffic-light set for the printed PDF; this is the
# screen's.
CONDITION_INK = {
    "Good": "#C9C6BC",
    "Satisfactory": "#A8A697",
    "Fair": "#F2C200",
    "Poor": "#E07B1E",
    "Very Poor": "#DC675A",
}

SEVERITY_INK = {
    "high": "#DC675A",
    "medium": "#F2C200",
    "low": "#C9C6BC",
}

# Single-quoted family names on purpose: these get interpolated into
# style="..." attributes, and double quotes there close the attribute early --
# which silently dropped every declaration after font-family.
_HEADING = "'Barlow Condensed', 'Arial Narrow', sans-serif"
_MONO = "'IBM Plex Mono', ui-monospace, monospace"

# Everything below is here because no theme token reaches it. Each rule carries
# the reason it could not be a token.
_CSS = f"""
<style>
/* Streamlit paints the primary button's label white whatever the accent's
   luminance is. On #F2C200 that measures 1.68:1 — a hard WCAG failure. The
   mockup's button is dark ink on the accent, which measures 11.4:1. There is no
   token for the button's label colour. */
[data-testid="stBaseButton-primary"] {{
    color: {GROUND};
    font-family: {_HEADING};
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}}

/* Instrument labels: uppercase and tracked, the way a gauge is lettered. No
   token controls metric label case, tracking or colour. */
[data-testid="stMetricLabel"] p {{
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-size: 0.72rem;
    font-weight: 500;
    color: {LABEL};
}}

/* Data reads in the mono face while prose stays sans: this is the "IBM Plex
   Mono for data" half of the direction. No token sets the metric value family
   (only its size and weight), so it has to be a rule. */
[data-testid="stMetricValue"] {{
    font-family: {_MONO};
    font-variant-numeric: tabular-nums;
}}

/* Multiselect chips take primaryColor, which put six loud yellow tags in the
   Map sidebar and undercut the one rule this direction has: the accent is spent
   once, on the primary action. BaseWeb sets these inline, hence !important. */
[data-baseweb="tag"] {{
    background-color: {PANEL} !important;
    border: 1px solid {RULE};
    color: {INK} !important;
}}
[data-baseweb="tag"] span {{ color: {INK} !important; }}

/* The page name is highway signage. headingFont sets the family but nothing
   sets case or tracking. Scoped to h1 so body headings stay sentence case. */
h1 {{
    text-transform: uppercase;
    letter-spacing: 0.02em;
}}

/* Every one of the app's own nav links renders `outline: none 0px` when tabbed
   to (measured 2026-09-03, names_probe.py: 47 of 73 tab stops had no visible
   indicator at all, the six sidebar links among them). A keyboard user could
   not see where they were in the navigation -- WCAG 2.4.7. There is no theme
   token for a focus ring, so it has to be a rule.

   :focus-visible, not :focus, so a mouse click does not leave a ring behind;
   the accent is the app's one loud colour and this is a good place to spend it.
   The offset keeps the ring off the glyph.

   Written as a plain selector list rather than :where(...), which was the first
   attempt: :where() has zero specificity by definition, so Streamlit's own
   `outline: none` won every tie and eleven stops -- the main region, the
   component iframes, the tab strip -- still had no ring on the re-measure. */
a:focus-visible,
button:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
summary:focus-visible,
[role="button"]:focus-visible,
[role="link"]:focus-visible,
[tabindex]:focus-visible,
[data-testid="stMain"]:focus-visible,
[data-testid="stTab"]:focus-visible,
[data-testid="stPageLink-NavLink"]:focus-visible,
[data-testid="stBaseButton-elementToolbar"]:focus-visible {{
    outline: 2px solid {ACCENT} !important;
    outline-offset: 2px;
    border-radius: 2px;
}}

/* The main region is a scroll container Streamlit makes focusable, so it is a
   real tab stop and needs a real indicator -- but a 2 px ring around the whole
   page reads as an error state. Inset and dimmed: enough to say "you are here",
   not enough to shout. */
[data-testid="stMain"]:focus-visible {{
    outline-offset: -3px;
}}

/* NOT styled here, deliberately: the three component iframes (the Folium map and
   the two st.iframe embeds) are the last tab stops with no focus ring, and no
   rule in this file can give them one. Tabbing to a frame moves focus into the
   document inside it, and Chrome then reports the frame as document.activeElement
   while `iframe.matches(':focus')` is FALSE -- measured 2026-09-03 with both
   `iframe:focus` and `iframe:focus-visible` present in the rendered stylesheet
   and neither matching. The indicator has to come from inside each embedded
   document, which belongs to Folium and to Streamlit, not to this app. Recorded
   in the ledger as an accepted gap rather than papered over with dead CSS. */

/* The app declares no animation of its own, but Streamlit's chrome transitions
   the sidebar, the expanders and every input on a 0.15-0.3 s curve, and none of
   it asks. Anyone who has set "reduce motion" at the OS level has asked once,
   globally, and should not have to ask a web page again. Kept as
   near-instant rather than 0 s so state changes still read as changes.

   Deliberately broad: this is the one place where reaching into framework
   markup is right, because the alternative is motion the user has already
   declined. */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }}
}}
</style>
"""


def apply_theme() -> None:
    """Inject the small CSS block. Call once per page, after set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, caption: str | None = None) -> None:
    """One header shape for every page.

    Before this, ``dashboard.py`` used ``st.subheader`` under its title,
    ``1_Upload.py`` and ``5_Scans.py`` used a plain markdown paragraph, and
    ``2_Detection.py`` / ``3_Map.py`` / ``4_Report.py`` used nothing at all.
    """
    st.title(title)
    if caption:
        st.caption(caption)


def priority_tiles(counts: dict[str, int]) -> None:
    """The four safety-priority counts, as one implementation.

    Replaces two divergent hardcoded copies (``2_Detection.py`` at 8 px padding
    and 2em numerals, ``4_Report.py`` at 6 px and 1.5em), both of which
    re-hardcoded the neon priority hexes.

    Asphalt renders these as dark panels with a coloured edge rather than filled
    saturated blocks: a wall of neon fill fights the mineral ground, and the
    accent is supposed to be spent once, on the primary action.
    """
    for col, key in zip(
        st.columns(4), ("critical", "urgent", "monitor", "routine"), strict=False
    ):
        col.markdown(
            f"""<div style="background:{PANEL}; border-left:3px solid {PRIORITY_INK[key]};
                 padding:10px 12px;">
              <div style="font-size:0.68rem; letter-spacing:0.12em; color:{LABEL};
                   text-transform:uppercase;">{key}</div>
              <div style="font-family:{_HEADING}; font-size:1.9rem; font-weight:600;
                   line-height:1.1; color:{PRIORITY_INK[key]};">{counts.get(key, 0)}</div>
            </div>""",
            unsafe_allow_html=True,
        )


def pci_card(score: int, rating: str, sub: str) -> None:
    """The headline condition score.

    ``sub`` must state the segment length: the same route scores 89 / 68 / 37 at
    25 / 100 / 300 m segments, so a bare PCI is close to meaningless.
    """
    ink = CONDITION_INK.get(rating, INK)
    st.markdown(
        f"""<div style="border:1px solid {RULE}; border-top:3px solid {ink};
             background:{PANEL}; padding:18px 20px;">
          <div style="font-size:0.68rem; letter-spacing:0.12em; color:{LABEL};
               text-transform:uppercase;">Network PCI</div>
          <div style="font-family:{_HEADING}; font-size:3.4rem; line-height:1;
               font-weight:600; color:{ink}; margin:6px 0 2px;">{score}</div>
          <div style="font-family:{_HEADING}; font-size:1.15rem; letter-spacing:0.04em;
               text-transform:uppercase; color:{ink};">{rating}</div>
          <div style="font-size:0.78rem; color:{NOTE}; margin-top:8px;">{sub}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def _relative_luminance(colour: str) -> float:
    """WCAG 2.1 relative luminance of a #rrggbb colour."""
    r, g, b = (int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)
    ]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(a: str, b: str) -> float:
    """WCAG 2.1 contrast ratio between two #rrggbb colours, 1.0 to 21.0."""
    la, lb = _relative_luminance(a), _relative_luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def ink_on(background: str) -> str:
    """Dark or light label for a coloured chip: whichever actually reads better.

    The priority ramp spans #C9C6BC to #DC675A, so a single hardcoded label
    colour fails WCAG at one end or the other -- white on the yellow monitor
    chip measures 1.9:1.

    This used to pick by luminance against a 0.32 threshold, which is a proxy for
    the thing that matters and got the middle of the ramp wrong: the map popup's
    `urgent` chip (#E07B1E, luminance 0.301) fell just under the threshold and
    was given white text at **2.49:1** -- a plain AA failure, and one no page
    audit catches because the popup only exists after a marker is clicked.
    Comparing the two candidates directly is both simpler and provably optimal:
    urgent now reads 5.87:1 and critical 5.13:1. Measured 2026-09-03.
    """
    return max((GROUND, INK), key=lambda ink: contrast_ratio(ink, background))


# Scan lifecycle on the same ramp the defects use, so one colour language covers
# the whole app: in-progress yellow, finished road-paint white, trouble red.
STATUS_INK = {
    "running": "#F2C200",
    "done": "#C9C6BC",
    "error": "#DC675A",
    "stalled": "#E07B1E",
    "new": "#75705F",
}


def status_chip(state: str, label: str) -> str:
    """A scan's state as a marker and a tracked label. Returns HTML, not a widget.

    Replaces the emoji set the Scans page used, which read as clip-art against
    the mineral ground and carried no colour meaning.
    """
    ink = STATUS_INK.get(state, LABEL)
    return (
        f'<span style="display:inline-flex; align-items:center; gap:7px;">'
        f'<span style="width:8px; height:8px; background:{ink}; flex:none;"></span>'
        f'<span style="font-size:0.78rem; letter-spacing:0.1em; text-transform:uppercase;'
        f' color:{ink};">{label}</span></span>'
    )
