"""Evidence and limits — what has been measured here, and what has not.

Every figure on this page is read out of a committed JSON artifact at render
time. Nothing is recomputed: the analysis that produced the rank-agreement
number was pre-registered and run once, and a page that re-ran it could quietly
disagree with the pre-registration. See ``app/evidence.py`` for the three files
and why the analysis code is deliberately not imported here.

Numbers are never typed into this file. Every one of them is formatted from the
artifact by the helpers below, so a figure cannot go stale by being edited in
one place and not the other -- ``tests/test_evidence_page.py`` enforces that.
"""

import html
import sys
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from app.evidence import artifact_paths, notes, pci_sensitivity, rank_agreement
from app.nav import sidebar_nav
from app.ui import (
    ACCENT,
    INK,
    LABEL,
    NOTE,
    PANEL,
    RULE,
    apply_theme,
    page_header,
)

st.set_page_config(
    page_title="What it gets wrong | PaveScan AI",
    page_icon=":material/road:",
    layout="wide",
)
sidebar_nav()
apply_theme()
# The heading, the tab title and the sidebar label all have to be the same
# words. Round 8 renamed this page because "Evidence & limits" read as a legal
# disclaimer, so the one page proving the tool is honest was the page nobody
# opened -- and the trailer's honesty checker cites app page titles as receipts,
# which makes a heading that disagrees with the nav an actual defect rather than
# an inconsistency.
page_header(
    "What it gets wrong",
    "What this pipeline has actually been measured at, and what it has not.",
)


# --- rendering helpers -------------------------------------------------------
#
# Verbatim text goes through html.escape into a div rather than through
# markdown. The strings below are quoted from a pre-registered artifact and from
# model cards, and markdown would be free to reflow an asterisk, a bracket or a
# run of spaces inside them. Escaped HTML renders back to the original
# characters exactly, which is what the page's own verbatim check reads.


def _quote(text: str, *, edge: str = RULE, size: str = "0.92rem") -> None:
    st.markdown(
        f"""<div style="border-left:3px solid {edge}; background:{PANEL};
             padding:12px 16px; margin:6px 0 14px; color:{INK};
             font-size:{size}; line-height:1.55;">{html.escape(text)}</div>""",
        unsafe_allow_html=True,
    )


def _label(text: str, *, verbatim: bool = False) -> None:
    """A section label. ``verbatim`` when the text came out of an artifact.

    The house label style is uppercased in CSS, and Chromium reports
    ``text-transform`` in ``innerText`` -- so a string quoted from a committed
    file would render as a shout and stop matching its source. Anything the
    artifacts wrote keeps its own case; only labels written here are shouted.
    """
    transform = "none" if verbatim else "uppercase"
    size = "0.78rem" if verbatim else "0.68rem"
    st.markdown(
        f"""<div style="font-size:{size}; letter-spacing:0.1em; color:{LABEL};
             text-transform:{transform}; margin:18px 0 6px;">{html.escape(text)}</div>""",
        unsafe_allow_html=True,
    )


def _note(text: str) -> None:
    st.markdown(
        f"""<div style="font-size:0.76rem; color:{NOTE}; line-height:1.5;
             margin:-8px 0 16px;">{html.escape(text)}</div>""",
        unsafe_allow_html=True,
    )


def _stats(pairs: list[tuple[str, str]]) -> None:
    """A row of small labelled figures, all formatted from the artifact."""
    cells = "".join(
        f"""<div style="flex:1 1 120px; border-left:2px solid {RULE};
             padding:2px 0 2px 12px;">
          <div style="font-size:0.64rem; letter-spacing:0.1em; color:{LABEL};
               text-transform:uppercase;">{html.escape(k)}</div>
          <div style="font-size:1.25rem; color:{INK}; line-height:1.35;
               font-variant-numeric:tabular-nums;">{html.escape(v)}</div>
        </div>"""
        for k, v in pairs
    )
    st.markdown(
        f"""<div style="display:flex; flex-wrap:wrap; gap:18px 24px;
             margin:6px 0 14px;">{cells}</div>""",
        unsafe_allow_html=True,
    )


def _numbered(items: list[str]) -> None:
    for i, text in enumerate(items, start=1):
        st.markdown(
            f"""<div style="display:flex; gap:12px; margin:0 0 12px;">
              <div style="flex:0 0 22px; font-size:0.78rem; color:{LABEL};
                   padding-top:2px;">{i}</div>
              <div style="flex:1; font-size:0.88rem; color:{INK};
                   line-height:1.55;">{html.escape(text)}</div>
            </div>""",
            unsafe_allow_html=True,
        )


def _rho(value: float) -> str:
    return f"{value:+.3f}"


def _interval(bounds: list[float]) -> str:
    return f"{bounds[0]:+.3f} to {bounds[1]:+.3f}"


def _p(value: float) -> str:
    return f"{value:.4f}"


result = rank_agreement()
sens = pci_sensitivity()
curated = notes()

st.markdown(
    "Everything below is read from a file that was written by the run that "
    "produced it. This page computes nothing, so it cannot report a number "
    "other than the one that was recorded."
)

# --- 1. the rank-agreement result -------------------------------------------

st.markdown("---")
st.subheader("1 · Rank agreement with a blind rater")
_note(result["framing"])

_label("The one sentence to quote")
_quote(result["quotable_sentence"], edge=ACCENT, size="1.0rem")

primary, sensitivity = result["primary"], result["sensitivity"]
left, right = st.columns(2)

with left:
    _label(primary["label"], verbatim=True)
    _stats(
        [
            ("Segments", str(primary["n"])),
            ("Drives", str(primary["n_clips"])),
            ("Spearman", _rho(primary["rho"])),
            ("95% CI", _interval(primary["ci_95"])),
            ("Permutation p", _p(primary["permutation_p"])),
        ]
    )
    _quote(primary["verdict"])

with right:
    _label(sensitivity["label"], verbatim=True)
    _stats(
        [
            ("Segments", str(sensitivity["n"])),
            ("Drives", str(sensitivity["n_clips"])),
            ("Spearman", _rho(sensitivity["rho"])),
            ("95% CI", _interval(sensitivity["ci_95"])),
            ("Permutation p", _p(sensitivity["permutation_p"])),
        ]
    )
    _quote(sensitivity["verdict"])

_note(
    "Both sets are always reported together. Reporting the friendlier one on "
    "its own is the cherry-pick the pre-registration exists to prevent. The "
    f"verdict is taken from {result['verdict_taken_from']}."
)

_label("What travels with the number, every time")
_numbered(result["caveats"])

_label("Correction to the pre-registered null write-up")
_quote(result["null_correction_C2"])

_label("Inter-rater agreement")
_quote(result["inter_rater"])

_label("Pre-registration trail")
_note(result["pre_registration"]["note"])
for commit in result["pre_registration"]["commits"]:
    st.markdown(
        f"""<div style="display:flex; flex-wrap:wrap; gap:4px 16px; padding:8px 0;
             border-top:1px solid {RULE};">
          <div style="flex:0 0 84px; font-family:ui-monospace,monospace;
               font-size:0.82rem; color:{ACCENT};">{html.escape(commit["hash"])}</div>
          <div style="flex:0 0 200px; font-size:0.78rem; color:{NOTE};
               font-variant-numeric:tabular-nums;">{html.escape(commit["iso"])}</div>
          <div style="flex:1 1 320px; font-size:0.84rem; color:{INK};
               line-height:1.5;">{html.escape(commit["what"])}</div>
        </div>""",
        unsafe_allow_html=True,
    )

_note(
    "Blindness on this run is "
    f"{result['rating']['blindness']}. Rated by {result['rating']['rater']}; "
    f"ratings file written {result['rating']['file_mtime']}, un-blinding key "
    f"written {result['rating']['key_file_mtime']}."
)

# --- 2. how far the PCI moves when the assumptions move ----------------------

st.markdown("---")
st.subheader("2 · How far the reported PCI moves when its assumptions move")
_note(f"{sens['what_this_is']} Scan: {sens['scan']}.")

band = sens["headline_band"]
_stats(
    [
        ("As reported", str(band["as_reported"])),
        ("Plausible range", f"{band['low']} to {band['high']}"),
        ("Driven by", band["driver"]),
        ("Defects scored", str(sens["defects"]["scored"])),
        ("Frames", str(sens["frames"]["with_gps_fix"])),
    ]
)

for key in ("distress_extent_per_detection", "sample_unit_length", "lane_width"):
    knob = sens["assumptions"][key]
    _label(knob["label"], verbatim=True)
    if knob.get("why_it_matters"):
        _note(knob["why_it_matters"])
    points = knob["points"]
    setting = {
        "distress_extent_per_detection": lambda p: f"x{p['scale']:g}",
        "sample_unit_length": lambda p: f"{p['sample_unit_m']:g} m",
        "lane_width": lambda p: f"{p['lane_width_m']:g} m",
    }[key]
    _stats(
        [
            (
                setting(p) + (" as reported" if p.get("as_reported") else ""),
                f"{p['pci']}" + (f" {p['rating']}" if p.get("rating") else ""),
            )
            for p in points
        ]
    )

invariance = sens["segment_length_invariance"]
_label("What does not move it")
_note(invariance["note"])
_stats(
    [
        (f"{length:g} m segments", str(pci))
        for length, pci in zip(invariance["lengths_m"], invariance["pci"], strict=True)
    ]
)

_label("What this score is not")
_quote(sens["not_an_astm_survey"])

# --- 3. the judges -----------------------------------------------------------

st.markdown("---")
st.subheader("3 · What the classifiers were measured at")
_note(
    "Every figure in this section is a verbatim quote from the model card "
    "cited under it. One of the two judges was measured and deliberately not "
    "shipped."
)

for judge in curated["judges"]:
    _label(f"{judge['name']} · {judge['status']}", verbatim=True)
    _note(judge["one_line"])
    for claim in judge["claims"]:
        _quote(claim["quote"])
    _note("Quoted from " + ", ".join(sorted({c["source"] for c in judge["claims"]})))

# --- 4. stated limitations ---------------------------------------------------

st.markdown("---")
st.subheader("4 · Stated limitations")
_note(
    "The first list ships inside the result artifact itself and prints with "
    "every run of the analysis. The second is what is open right now."
)

_label("Recorded with the result")
_numbered(result["limitations"])

# One list in the file, two headings on the page. Printing a CLOSED item under
# "open today" would be a false statement on a page whose whole job is not
# making them, and dropping it would hide a limitation a reader may have already
# seen quoted. Status is still the single switch the notes file flips.
_limits = curated["open_limitations"]
_open = [i for i in _limits if i["status"] != "CLOSED"]
_closed = [i for i in _limits if i["status"] == "CLOSED"]

_label("Open in the pipeline today")
if not _open:
    _note("None. Every limitation on this list has been fixed and re-measured.")
for item in _open:
    _quote(f"{item['title']} · {item['status']}. {item['text']}")
    _note(f"Fix lands in {item['pending_phase']}. Recorded in {item['recorded_in']}.")

if _closed:
    _label("Closed, and what the fix moved")
    for item in _closed:
        _quote(f"{item['title']} · {item['status']}. {item['text']}")
        _note(f"Fixed in {item['pending_phase']}. Recorded in {item['recorded_in']}.")

# --- where all of this comes from -------------------------------------------

st.markdown("---")
_label("Where these numbers live")
for name, path in artifact_paths().items():
    _note(f"{name}: {path.relative_to(project_root).as_posix()}")
_note(f"Reproduce the sensitivity sweep: {sens['reproduce']}")
