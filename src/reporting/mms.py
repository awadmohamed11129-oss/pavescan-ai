"""O. Reg. 239/02 — Minimum Maintenance Standards for Municipal Highways.

The repair timelines this app prints are not ours. Ontario legislates them, and
until B-Phase 7 the report carried invented ones ("Immediate — within 24-48
hours", "Short-term — within 1-2 weeks") that a city engineer would not
recognise. Every timeline below is transcribed from the consolidated regulation
on e-Laws (`ontario.ca/laws/regulation/020239`, consolidation period
May 3, 2018 — e-Laws currency date, read 2026-09-03) and carries the section and
table it came from, so a reader can check it against the source.

Three things this module refuses to do, because doing them would put the
invention back in a different place:

1. **It does not pick a highway class.** The MMS clock depends on the class
   (s. 1 (2), Table: speed limit x average daily traffic, Class 1 to 6), and a
   dashcam knows neither the posted limit nor the traffic count. So a lookup
   returns the whole per-class row and the caller prints it. The municipality
   already knows the class of its own road; we do not.

2. **It does not claim a threshold is exceeded.** Every MMS standard is
   conditional on a measurement in centimetres — a pothole over 8 cm deep, a
   crack over 5 cm wide *and* 5 cm deep for 3 continuous metres. PaveScan
   measures pixels, not centimetres; converting one to the other is the open
   research question, not a shipped feature. So a timeline is always printed as
   the timeline that *would* apply once a field measurement confirms the
   condition, never as a deadline this scan has established.

3. **It does not invent a timeline for defects the regulation skips.** Alligator
   cracking, rutting, ravelling and every crack under the s. 8 dimensions have
   no MMS repair standard at all. `lookup` returns None for those and the report
   prints `NO_STANDARD_NOTE` in words.

Two MMS standards are included for completeness even though nothing in this app
detects them — surface discontinuities (s. 16) and shoulder drop-offs (s. 7).
They are what `UNDETECTED_STANDARDS` is for: a report that lists the standards
it is silent on is more useful to a city than one that pretends the list is
complete.

Class 6 highways are outside the regulation entirely (s. 2 (3)).
"""

from __future__ import annotations

from typing import NamedTuple

CITATION = "O. Reg. 239/02 (Minimum Maintenance Standards for Municipal Highways)"
SOURCE_URL = "https://www.ontario.ca/laws/regulation/020239"
CONSOLIDATION = (
    "consolidation period beginning May 3, 2018; last amendment O. Reg. 366/18"
)

# s. 1 (2) and its Table classify a highway 1..6 by speed limit and average
# daily traffic. Reproduced as prose rather than as a lookup because nothing in
# this app has the two inputs; it exists so the PDF can tell a reader where the
# class they must supply comes from.
CLASSIFICATION_NOTE = (
    "Highway class is assigned by "
    + CITATION
    + ", s. 1 (2) and its Table, from the posted speed limit and the average "
    "daily traffic. A dashcam scan measures neither, so this report prints "
    "every class rather than assuming one. Class 6 highways are outside the "
    "regulation (s. 2 (3))."
)


class Standard(NamedTuple):
    """One MMS repair standard, keyed by the defect class that triggers it."""

    section: str
    """Section and table, e.g. "s. 6, Table 1"."""

    heading: str
    """The regulation's own heading for the provision, e.g. "Potholes"."""

    condition: str
    """The measurement that has to be confirmed before the clock starts."""

    days_by_class: dict[int, int]
    """Highway class -> days to repair after becoming aware of the fact."""


# s. 6 (1), Table 1 — potholes on the paved surface of a roadway.
POTHOLES_PAVED = Standard(
    section="s. 6, Table 1",
    heading="Potholes",
    condition=(
        "surface area and depth both exceed the Table 1 values for the class "
        "(600 cm² Class 1, 800 cm² Class 2, 1,000 cm² Classes 3-5; 8 cm deep "
        "throughout)"
    ),
    days_by_class={1: 4, 2: 4, 3: 7, 4: 14, 5: 30},
)

# s. 8 (1), Table — cracks on the paved surface of a roadway.
CRACKS_PAVED = Standard(
    section="s. 8, Table",
    heading="Cracks",
    condition=(
        "greater than 5 cm wide and 5 cm deep for a continuous distance of "
        "three metres or more"
    ),
    days_by_class={1: 30, 2: 30, 3: 60, 4: 180, 5: 180},
)

# s. 16 (1), Table — roadway surface discontinuities (step formations at joints
# or cracks). Nothing in this app detects one; kept for the "not detected" note.
SURFACE_DISCONTINUITIES = Standard(
    section="s. 16, Table",
    heading="Roadway surface discontinuities",
    condition="vertical step formation at a joint or crack exceeding 5 cm",
    days_by_class={1: 2, 2: 2, 3: 7, 4: 21, 5: 21},
)

# s. 7 (1), Table — shoulder drop-offs. Also not detected here.
SHOULDER_DROP_OFFS = Standard(
    section="s. 7, Table",
    heading="Shoulder drop-offs",
    condition=(
        "shoulder more than 8 cm below the paved roadway for a continuous "
        "distance of 20 metres or more"
    ),
    days_by_class={1: 4, 2: 4, 3: 7, 4: 14, 5: 30},
)

# Detector class -> the MMS standard it could trigger. Both spellings of each
# defect (RDD2022 code and segmentation-model name) map to the same provision.
#
# Alligator cracking is deliberately absent. s. 8 governs *a crack* over 5 cm
# wide and 5 cm deep across 3 continuous metres; fatigue cracking is a network
# of hairline cracks and does not meet that description, so the regulation sets
# no repair timeline for it. Saying "60 days" there would be exactly the
# invention this module exists to remove.
_BY_CLASS_NAME: dict[str, Standard] = {
    "D40": POTHOLES_PAVED,
    "Pothole": POTHOLES_PAVED,
    "D00": CRACKS_PAVED,
    "Longitudinal_Crack": CRACKS_PAVED,
    "D10": CRACKS_PAVED,
    "Transverse_Crack": CRACKS_PAVED,
    "crack": CRACKS_PAVED,
}

# What the regulation covers that this scan cannot see. Printed so a reader
# knows the silence is a limit of the tool, not a clean bill of health.
UNDETECTED_STANDARDS = (SURFACE_DISCONTINUITIES, SHOULDER_DROP_OFFS)

# Defect classes the detector reports that the regulation sets no timeline for.
NO_STANDARD_NOTE = (
    "No repair timeline: " + CITATION + " sets a standard for potholes (s. 6), "
    "cracks over 5 cm wide and deep (s. 8), surface discontinuities (s. 16) and "
    "shoulder drop-offs (s. 7). Fatigue (alligator) cracking is not among them, "
    "and neither is any crack under the s. 8 dimensions."
)


def lookup(class_name: str) -> Standard | None:
    """The MMS standard a detector class could trigger, or None if there is none.

    None is a real answer and callers must print it as one — see
    `NO_STANDARD_NOTE`. It never means "unknown".
    """
    return _BY_CLASS_NAME.get(class_name)


def days_by_class_text(standard: Standard) -> str:
    """ "Class 1: 4 days · Class 2: 4 days · …" — every class, none assumed."""
    return " · ".join(
        f"Class {cls}: {days} days"
        for cls, days in sorted(standard.days_by_class.items())
    )


def days_by_class_compact(standard: Standard) -> str:
    """ "1:4 2:4 3:7 4:14 5:30" — one spreadsheet cell, same content."""
    return " ".join(
        f"{cls}:{days}" for cls, days in sorted(standard.days_by_class.items())
    )


def timeline_sentence(class_name: str) -> str:
    """One sentence a report can print under a defect, with its citation.

    Always conditional on the field measurement, because the scan has not made
    one and cannot.
    """
    standard = lookup(class_name)
    if standard is None:
        return NO_STANDARD_NOTE
    return (
        f"If a field measurement confirms {standard.condition}, "
        f"{CITATION}, {standard.section} requires repair within "
        f"{days_by_class_text(standard)} of the municipality becoming aware of it."
    )


def footnote() -> str:
    """The source line every surface printing an MMS timeline has to carry."""
    return (
        f"Repair timelines are quoted from {CITATION}, {SOURCE_URL} "
        f"({CONSOLIDATION}). {CLASSIFICATION_NOTE} PaveScan measures pixels, not "
        "centimetres, so it cannot establish that any defect exceeds an MMS "
        "threshold; the timelines above are the ones that apply once a field "
        "measurement does."
    )
