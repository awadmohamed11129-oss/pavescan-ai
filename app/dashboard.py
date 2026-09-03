"""PaveScan AI — the page a stranger lands on.

The old Overview opened with four metric tiles, a two-column "two ways in"
block and a five-step how-it-works list. Everything on it was true and none of
it was a road: a visitor learned the product's vocabulary before seeing what it
does.

This one leads with the thing itself — a frame off the dashcam next to the same
frame with the model's findings on it — and one sentence saying what came out of
the drive. The score, the route length, the frame count and the priority
breakdown are all still here, one click down, and all of them are in the PDF.
"""

import sys
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# set_page_config must be the first Streamlit call, and it is the only place the
# browser tab title and favicon get set for this page.
st.set_page_config(
    page_title="PaveScan AI",
    page_icon=":material/road:",
    layout="wide",
    # "auto", not "expanded": Streamlit keeps the sidebar open on a desktop but
    # collapses it under ~768 px. Forcing it expanded meant the app opened on a
    # phone with the nav covering the entire page.
    initial_sidebar_state="auto",
)

import cv2

from app.components.compare import compare_slider
from app.components.gauge import pci_gauge
from app.deeplinks import defect_href, frame_to_defect
from app.demo_gate import ensure_scan_loaded
from app.nav import sidebar_nav
from app.stages import annotated_dir_for, frames_dir_for
from app.ui import apply_theme
from src.detection.model import SAFETY_PRIORITIES
from src.reporting.counts import PRIORITY_KEYS, defect_counts
from src.reporting.segments import network_pci, segment_pci

sidebar_nav()
apply_theme()

# The model weights are NOT verified here any more. list_missing_or_invalid()
# sha256s 232.5 MB across five files, and this page never runs inference: the
# bundled drive is a finished result on disk. The check moved to
# pages/3_Inspect.py, which is the only page that loads a model, so a cold
# visitor's first screen is no longer waiting on a hash of weights it will not
# use.

_HERO_PANEL_HEIGHT = 460

if not ensure_scan_loaded():
    st.stop()

scan_defects = st.session_state.get("scan_defects") or []
active_scan = st.session_state.get("active_scan")
counts = defect_counts(scan_defects)


@st.cache_data(show_spinner=False)
def _network_score(defect_count: int) -> tuple[int, str]:
    """The drive's PCI, recomputed rather than written down.

    Scored over `counts.counted`, i.e. with the flagged utility covers already
    out -- that is what makes it 85 Good. Passing the raw 385 defects instead
    scores the same drive 84 Satisfactory, which is how easy it is to publish a
    wrong headline here. The argument is only a cache key; the data comes from
    session state.
    """
    del defect_count
    segments = segment_pci(counts.counted, st.session_state.get("scan_coords") or {})
    if not segments:
        return 0, "not scored"
    score, rating, _colour = network_pci(segments)
    return int(score), str(rating)


_DEMO_PCI, _DEMO_RATING = _network_score(len(scan_defects))

# --- The headline ------------------------------------------------------------
#
# A sentence, not a gauge. The round-8 council read a PCI dial reading "85 Good"
# cold and all five advisors landed on the same problem: a hero saying the road
# is fine tells a visitor the tool found nothing worth their attention, and the
# acronym is unreadable without the standard in front of you. The score is real
# and it stays -- in Details, and in the PDF, where a number belongs.
#
# 3.6 km is 3,571 m, the length the sample units and the reporting segments
# actually tile. The ingest manifest's odometer reads 3,489 m over the same
# drive; B-Phase 5 measured why and picked this one. Never the odometer here.
# The headline counts what the detector FOUND -- 385 on the bundled drive --
# not what survived scoring. `counts.total` is 377, because defect_counts drops
# the 8 detections the cover judge flagged as utility covers before it tallies
# anything. Both numbers are canonical and they mean different things: 385
# found, 377 scored, 8 excluded. Details below carries the split; putting 377
# here would quietly restate a headline figure the whole project cites as 385.
st.title("PaveScan AI")
st.markdown(f"### {len(scan_defects)} defects found in 3.6 km of Toronto road")
st.caption("Filmed from a car windshield. No survey crew, no lane closure.")


def _hero_pair() -> tuple | None:
    """The worst frame of the drive, raw and with the findings drawn on it.

    `(raw, annotated, caption, frame_file)`. The filename comes back so the hero
    can carry the same `?defect=N` link the map popups do.

    Returns None when the raw frames are not on disk -- they ship with the
    bundled drive, but a fresh checkout that has not run the asset build has
    only the annotated renders.
    """
    if not active_scan:
        return None
    frames_dir = frames_dir_for(active_scan)
    annotated_dir = annotated_dir_for(active_scan)
    if not frames_dir.is_dir() or not annotated_dir.is_dir():
        return None

    order = {key: i for i, key in enumerate(SAFETY_PRIORITIES)}
    ranked = sorted(
        (
            d
            for d in counts.counted
            if (frames_dir / str(d.get("best_frame", ""))).exists()
            and (annotated_dir / str(d.get("best_frame", ""))).exists()
        ),
        key=lambda d: (
            order.get(d.get("safety_priority", "routine"), 99),
            -float(d.get("severity_score", 0.0)),
        ),
    )
    if not ranked:
        return None

    worst = ranked[0]
    name = str(worst["best_frame"])
    raw = cv2.imread(str(frames_dir / name))
    found = cv2.imread(str(annotated_dir / name))
    if raw is None or found is None:
        return None

    label = SAFETY_PRIORITIES.get(worst.get("safety_priority", "routine"), {}).get(
        "label", "ROUTINE"
    )
    # Class names are stored in the model's own vocabulary
    # ("Transverse_Crack"), which is fine in a table and wrong under a hero.
    kind = str(worst.get("class_name", "Defect")).replace("_", " ").lower()
    caption = (
        f"Drag the handle. {kind.capitalize()} — {label.lower()}, "
        "the highest-priority find on the drive."
    )
    return raw, found, caption, name


hero = _hero_pair()
if hero:
    raw_frame, found_frame, hero_caption, hero_frame_name = hero
    # The labels never say "before / after". Everywhere else on the internet
    # that pair means before and after *repair*, which would claim this
    # software fixes roads rather than finding what needs fixing.
    compare_slider(
        raw_frame,
        found_frame,
        height=_HERO_PANEL_HEIGHT,
        labels=("The frame", "What the model found"),
    )
    st.caption(hero_caption)
    # The hero frame, addressable. Same link the map popups carry, so the
    # first thing a visitor sees is also the first thing they can send on.
    _hero_n = frame_to_defect(scan_defects, hero_frame_name)
    if _hero_n is not None:
        _base = st.get_option("server.baseUrlPath") or ""
        st.markdown(f"[Open this defect]({defect_href(_hero_n, _base)})")
else:
    st.info(
        "The bundled drive's frames are not on disk. Run "
        "`scripts/build_demo_assets.py` to regenerate them."
    )

if st.button("Open the drive", type="primary", width="stretch"):
    st.switch_page("pages/1_Route.py")

# --- Everything the old Overview opened with ---------------------------------

with st.expander("Details — the score, the route and how it works"):
    # The gauge lives here rather than in the hero, which is the round-8
    # council's single most-repeated finding: as a headline it reads "the road
    # is fine, this tool found nothing". One click down, next to the sentence
    # that explains what PCI is, it does the job a gauge is actually good at --
    # showing a value against a scale without making the reader do arithmetic.
    st.html(pci_gauge(_DEMO_PCI, _DEMO_RATING))
    st.markdown(
        f"**Network PCI {_DEMO_PCI} — {_DEMO_RATING}.** Scored as distress "
        "density over a fixed sample-unit grid, ASTM D6433-informed. The score "
        "does not move with the segment length: the same 85 at 25, 50, 100, "
        "150, 200, 300 and 500 m."
    )
    st.markdown(
        "- **3,571 m scored** across 7 dashcam clips joining into 6 stretches\n"
        "- **693 frames analysed**, GPS-sampled every 5 m\n"
        f"- **{len(scan_defects)} unique defects** from 613 raw sightings, "
        "deduplicated\n"
        f"- **{counts.total} of them scored** — the other "
        f"{counts.manholes_excluded} were flagged as possible utility covers, "
        "which are infrastructure rather than damage"
    )

    st.markdown("**By urgency**")
    for key in PRIORITY_KEYS:
        meta = SAFETY_PRIORITIES.get(key, {})
        st.markdown(
            f"- {meta.get('label', key.upper())} — {counts.by_priority[key]} · "
            f"{meta.get('timeline', '')}"
        )

    st.markdown(
        "**How it works.** Capture pavement photos or dashcam clips of a whole "
        "route. An ensemble of segmentation and detection models finds cracks, "
        "potholes and surface defects, with road-surface gating so anything "
        "that is not pavement is ignored. Trained filters flag likely shadows "
        "and utility covers so they do not inflate the score. Any severity call "
        "can be overridden, and the report records which calls were "
        "AI-suggested and which a human reviewed."
    )
    st.page_link(
        "pages/2_Defects.py",
        label="See the four stages on a real frame",
        icon=":material/search:",
    )
    st.page_link(
        "pages/6_Evidence.py",
        label="What it gets wrong",
        icon=":material/fact_check:",
    )
