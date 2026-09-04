"""PDF inspection report generation for PaveScan AI.

Generates professional, engineering-grade PDF reports from detection results.
Includes ASTM D6433-informed PCI scoring, safety priority assessment,
recommended maintenance plan, and the legislated repair timelines that
apply to what was found (src/reporting/mms.py).
"""

import base64
import io
from datetime import datetime
from html import escape as esc

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from xhtml2pdf import pisa

# Re-exported for back-compat: these moved to src/reporting/pci.py so that
# callers wanting only a PCI number can skip matplotlib + xhtml2pdf.
from src.reporting.pci import (  # noqa: F401  (deliberate re-exports)
    _CLASS_TO_CATEGORY,
    DEFAULT_DEDUCTS,
    PCI_DEDUCT_VALUES,
    PCI_RATINGS,
    PCI_RATINGS_D6433,
    compute_pci_score,
    exclude_manhole_suspects,
    rating_for,
)
from src.reporting.segments import condition_bands, network_pci

# The inventory lists one row per defect. A dashcam scan produces hundreds
# -- 385 on the reference scan -- and every one of them was going into
# xhtml2pdf, and then into an 800 px iframe on the Report page. Rows are
# already ordered worst-first, so a cap keeps the part anyone reads and
# says out loud what it dropped. Nothing is hidden silently.
MAX_INVENTORY_ROWS = 100

# What the Latitude/Longitude columns print for a defect with no fix. It was
# "N/A", which reads as a missing value in a table that otherwise has one;
# on the photo path every row is now this, so it says what it means.
NO_LOCATION = "No location"
# Bump this whenever a change here alters what the report LOOKS like.
#
# The Report page caches the rendered HTML and PDF, and `st.cache_data`
# invalidates on the source of the function it decorates -- not on the source of
# anything that function calls. So editing this module changes the report and
# leaves the cache holding the old one, and the app keeps serving a PDF built by
# code that no longer exists. The version is part of the cache key precisely so
# that editing this file can say "the output moved".
#
# Adding a helper or fixing a comment does not need a bump. Changing a table, a
# caption, a colour, the layout or a figure does.
REPORT_FORMAT_VERSION = 1

SEVERITY_COLORS = {
    "low": "#00C853",
    "medium": "#FFD600",
    "high": "#FF1744",
}


def generate_chart_base64(summary: dict) -> str:
    """Create a severity distribution pie chart and return as base64 PNG."""
    values = [
        summary["by_severity"]["low"],
        summary["by_severity"]["medium"],
        summary["by_severity"]["high"],
    ]
    labels = ["Low", "Medium", "High"]
    colors = [
        SEVERITY_COLORS["low"],
        SEVERITY_COLORS["medium"],
        SEVERITY_COLORS["high"],
    ]

    # Filter out zero values
    filtered = [(l, v, c) for l, v, c in zip(labels, values, colors) if v > 0]

    if not filtered:
        return ""

    labels, values, colors = zip(*filtered)

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    ax.set_title("Severity Distribution", fontsize=12, fontweight="bold")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", transparent=True)
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode("utf-8")


def _generate_priority_chart_base64(by_priority: dict) -> str:
    """Create a safety priority distribution pie chart and return as base64 PNG."""
    priority_colors = {
        "critical": "#FF1744",
        "urgent": "#FF9100",
        "monitor": "#FFC400",
        "routine": "#00C853",
    }
    labels_map = {
        "critical": "Critical",
        "urgent": "Urgent",
        "monitor": "Monitor",
        "routine": "Routine",
    }

    filtered = [
        (labels_map[k], by_priority.get(k, 0), priority_colors[k])
        for k in ["critical", "urgent", "monitor", "routine"]
        if by_priority.get(k, 0) > 0
    ]

    if not filtered:
        return ""

    labels, values, colors = zip(*filtered)

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    ax.set_title("Safety Priority Distribution", fontsize=12, fontweight="bold")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", transparent=True)
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode("utf-8")


def _build_safety_assessment_html(
    summary: dict,
    pci_score: int | None,
    inspector_has_overrides: bool = False,
) -> str:
    """Build the safety assessment alert box at the top of the report.

    `pci_score` is None on the photo path, where there is no route to score and
    so no index to quote. The two branches that read it are skipped rather than
    given a substitute number (B-Phase 7).
    """
    by_priority = summary.get("by_priority", {})
    critical = by_priority.get("critical", 0)
    urgent = by_priority.get("urgent", 0)
    cluster_risk = summary.get("cluster_risk", False)

    if critical > 0 or cluster_risk:
        bg_color = "#FFEBEE"
        border_color = "#FF1744"
        icon = "&#9888;"
        title = "IMMEDIATE ACTION REQUIRED"
        details = []
        if critical > 0:
            details.append(
                f"<b>{critical} critical defect(s)</b> detected that pose direct "
                f"danger to road users. Inspect and, if confirmed, repair or "
                f"barricade first. The legislated deadline depends on the defect "
                f"type and the highway's class — see the repair-timeline table "
                f"below."
            )
        if cluster_risk:
            details.append(
                "<b>Systemic pavement failure detected.</b> High defect density "
                "indicates structural degradation across this section. "
                "Recommend full section assessment and possible rehabilitation "
                "rather than spot repairs."
            )
        body = "<br>".join(details)
    elif urgent > 0:
        bg_color = "#FFF3E0"
        border_color = "#FF9100"
        icon = "&#9888;"
        title = "PRIORITY MAINTENANCE NEEDED"
        body = (
            f"<b>{urgent} urgent defect(s)</b> are ranked ahead of the rest of "
            f"this route for inspection and repair. The legislated deadline "
            f"depends on the defect type and the highway's class — see the "
            f"repair-timeline table below."
        )
    elif pci_score is None:
        bg_color = "#F5F5F5"
        border_color = "#9E9E9E"
        icon = "&#10004;"
        title = "NO CRITICAL OR URGENT DEFECTS"
        body = (
            "Nothing in these images was classified critical or urgent. "
            "Condition is not scored here: a PCI covers a surveyed route, and "
            "individual images are not one."
        )
    elif pci_score < 55:
        bg_color = "#FFF8E1"
        border_color = "#FFC400"
        icon = "&#9888;"
        title = "PAVEMENT CONDITION BELOW ACCEPTABLE THRESHOLD"
        body = (
            f"PCI score of {pci_score} indicates fair to poor condition. "
            f"Scheduled maintenance recommended within the next maintenance cycle."
        )
    else:
        bg_color = "#E8F5E9"
        border_color = "#00C853"
        icon = "&#10004;"
        title = "PAVEMENT IN ACCEPTABLE CONDITION"
        body = (
            f"PCI score of {pci_score}. No critical or urgent defects detected. "
            f"Continue routine monitoring."
        )

    if inspector_has_overrides:
        attribution = (
            "<div style='font-size:10px; color:#555; font-style:italic; "
            "margin-top:8px;'>"
            "Severities reviewed and assigned by inspector."
            "</div>"
        )
    else:
        attribution = (
            "<div style='font-size:10px; color:#555; font-style:italic; "
            "margin-top:8px;'>"
            "Severities are AI suggestions — no inspector review applied."
            "</div>"
        )

    return f"""
    <div style="background:{bg_color}; border:2px solid {border_color};
                padding:15px 20px; margin:15px 0; page-break-inside:avoid;">
        <div style="font-size:14px; font-weight:bold; color:{border_color};
                    margin-bottom:8px;">
            {icon} {title}
        </div>
        <div style="font-size:11px; color:#333;">{body}</div>
        {attribution}
    </div>
    """


def _build_mms_timeline_html(all_detections: list[dict]) -> str:
    """The legislated repair timelines for the defect classes actually found.

    Cited once, as a table, rather than repeated under every priority group.
    Every row is transcribed from O. Reg. 239/02 by `src/reporting/mms.py`; a
    defect class the regulation sets no standard for gets a row saying exactly
    that instead of a borrowed number. See that module for why no highway class
    is assumed and why every timeline is conditional on a field measurement.
    """
    from src.reporting import mms

    found = sorted({d.get("class_name", "Unknown") for d in all_detections})
    if not found:
        return ""

    cell = "border:1px solid #CCCCCC; padding:4px 6px; text-align:left;"
    rows = []
    for class_name in found:
        standard = mms.lookup(class_name)
        if standard is None:
            rows.append(
                f'<tr><td style="{cell}">{esc(class_name)}</td>'
                f'<td style="{cell}" colspan="3">No standard &mdash; the regulation '
                "sets no repair timeline for this defect class.</td></tr>"
            )
            continue
        rows.append(
            f'<tr><td style="{cell}">{esc(class_name)}</td>'
            f'<td style="{cell}">{esc(standard.section)} ({esc(standard.heading)})</td>'
            f'<td style="{cell}">{esc(standard.condition)}</td>'
            f'<td style="{cell}">{esc(mms.days_by_class_text(standard))}</td></tr>'
        )

    not_detected = " ".join(
        f"{s.heading} ({s.section}): {s.condition}." for s in mms.UNDETECTED_STANDARDS
    )

    return f"""
    <div class="section" style="page-break-inside:avoid;">
        <h2>Repair timelines under {esc(mms.CITATION)}</h2>
        <table style="width:100%; border-collapse:collapse; font-size:10px;">
            <tr>
                <th style="{cell}">Defect type</th>
                <th style="{cell}">Provision</th>
                <th style="{cell}">Applies once a field measurement confirms</th>
                <th style="{cell}">Repair within, after becoming aware</th>
            </tr>
            {"".join(rows)}
        </table>
        <div class="notes" style="font-size:9px; margin-top:8px;">
            {esc(mms.NO_STANDARD_NOTE)}
        </div>
        <div class="notes" style="font-size:9px; margin-top:6px;">
            <b>Standards this scan cannot check:</b> {esc(not_detected)}
            Neither is detected by dashcam imagery, so their absence from this
            report is a limit of the survey, not a finding.
        </div>
        <div class="notes" style="font-size:9px; margin-top:6px;">
            {esc(mms.footnote())}
        </div>
    </div>
    """


def _build_maintenance_plan_html(all_detections: list[dict]) -> str:
    """Build the recommended maintenance plan grouped by priority.

    The plan orders the work; it does not date it. Repair deadlines are
    legislated per defect class and highway class, and they are printed by
    `_build_mms_timeline_html` with their section numbers.
    """
    from src.detection.model import SAFETY_PRIORITIES

    # Group detections by priority
    groups: dict[str, list[dict]] = {
        "critical": [],
        "urgent": [],
        "monitor": [],
        "routine": [],
    }
    for d in all_detections:
        priority = d.get("safety_priority", "routine")
        groups.setdefault(priority, [])
        groups[priority].append(d)

    sections = []

    for key in ["critical", "urgent", "monitor", "routine"]:
        dets = groups.get(key, [])
        if not dets:
            continue

        info = SAFETY_PRIORITIES[key]
        color = info["color_hex"]
        label = info["label"]
        action = info["action"]

        # Summarize defect types in this group
        type_counts: dict[str, int] = {}
        for d in dets:
            cn = d.get("class_name", "Unknown")
            type_counts[cn] = type_counts.get(cn, 0) + 1
        type_summary = ", ".join(
            f"{v}x {k}" for k, v in sorted(type_counts.items(), key=lambda x: -x[1])
        )

        sections.append(f"""
        <div style="border-left:4px solid {color}; padding:8px 12px; margin:8px 0;
                    background:#fafafa; page-break-inside:avoid;">
            <div style="font-weight:bold; color:{color}; font-size:12px;">
                {label}
            </div>
            <div style="font-size:11px; margin-top:4px;">
                <b>Action:</b> {action}<br>
                <b>Defects ({len(dets)}):</b> {type_summary}
            </div>
        </div>
        """)

    if not sections:
        return ""

    # The cost-escalation warning that used to close this section is gone
    # (B-Phase 7; commit history has its text). It put a multiplier on deferred
    # maintenance and dollar ranges on patching versus rehabilitation, sourced
    # to nothing: PaveScan has never seen a unit price, a tender, or the same
    # road twice. Deliberately not replaced -- a city knows its own patching
    # rates far better than this report ever could.
    return (
        '<div class="section"><h2>Recommended Maintenance Plan</h2>'
        + "".join(sections)
        + "</div>"
    )


def _build_methodology_html(density: bool = False) -> str:
    """Build the methodology section for professional credibility.

    ``density`` selects the wording for the scorer that actually produced this
    report's number. The two are genuinely different methods, not two phrasings
    of one, so a single fixed paragraph would misdescribe one of them.
    """
    if density:
        pci_para = (
            "<b>PCI Scoring:</b> Distress density per sample unit, converted to "
            "deduct values and a Corrected Deduct Value using curves digitised "
            "from the ASTM D6433 / TM 5-623 chain. The route is tiled into "
            "fixed sample units of about 224 m&sup2;, so the score does not "
            "change with the reporting segment length. Distress extent is "
            "estimated from detection geometry rather than measured on the "
            "ground, which is the main assumption in this number."
        )
    else:
        pci_para = (
            "<b>PCI Scoring:</b> Type-weighted deduct values with Corrected "
            "Deduct Value (CDV) diminishing returns, following the ASTM D6433 "
            "framework. Deducts are calibrated by defect type and severity "
            "level."
        )
    return f"""
    <div class="section" style="page-break-inside:avoid;">
        <h2>Methodology</h2>
        <div style="font-size:10px; color:#444; line-height:1.6;">
            <p>
                This report was generated using PaveScan AI, an automated pavement inspection system
                that combines deep learning-based defect detection with engineering assessment standards.
            </p>
            <p>
                <b>Detection:</b> YOLO-based object detection and instance segmentation models trained
                on pavement distress imagery. Ensemble inference with IoU-based deduplication is used
                for improved coverage. Optional SAHI tiled inference detects small defects in high-resolution
                photos.
            </p>
            <p>
                <b>Severity Assessment:</b> Multi-factor scoring informed by ASTM D6433 Standard Practice
                for Roads and Parking Lots Pavement Condition Index Surveys. Factors include defect area ratio,
                estimated crack width (from segmentation masks), defect type risk weight, detection confidence,
                and defect density. Structural failure types (potholes, alligator cracking) receive a minimum
                severity floor regardless of size.
            </p>
            <p>
                <b>Safety Priority:</b> Four-tier classification (Critical, Urgent, Monitor, Routine) based on
                defect type, severity score, and systemic failure indicators. Prioritization follows a
                safety-first approach: potholes lead the ladder because of their direct hazard to road users.
                A pothole confirmed by a trained pothole classifier is Critical. An unconfirmed one is
                reported as a suspected pothole at Urgent, for field verification within 48 hours, because
                detector confidence for this class is low and a transverse crack or a sealed seam can be
                mistaken for one. No pothole classifier is installed in this build, so in practice
                every pothole is reported as suspected. Detections the cover classifier flags as manhole or utility covers are
                graded on severity like any other defect and are excluded from scoring entirely.
            </p>
            <p>
                {pci_para}
            </p>
            <p style="color:#888; font-style:italic;">
                Note: This automated assessment supplements but does not replace professional engineering judgment.
                Critical findings should be verified by a qualified pavement engineer before major repair decisions.
            </p>
        </div>
    </div>
    """


def _build_pci_scale_html(ratings: list[tuple[int, str, str]]) -> str:
    """Render the PCI scale legend from the rating table actually in use.

    This used to be five hard-coded bands. The density scorer rates on the
    seven-band D6433 table, which adds Serious and Failed and starts Very Poor
    at 25 rather than 0 -- so a report could print a rating word that did not
    appear in the legend beneath it, and the "Very Poor (0-39)" label was wrong
    whenever D6433 was the scale. Deriving the legend from the table removes
    both failure modes by construction.
    """
    cells = []
    upper = 100
    for threshold, label, color in ratings:
        # Yellow needs dark text to stay readable in print.
        text = " color: #333333;" if color.upper() == "#FFD600" else ""
        cells.append(
            f'<td style="background-color: {color};{text}">'
            f"{label} ({threshold}-{upper})</td>"
        )
        upper = threshold - 1
    return "".join(cells)


def _build_segment_table_html(segments: list[dict]) -> str:
    """Per-segment PCI table (consultant road-needs-study style), video scans only."""
    cell = "border: 1px solid #CCCCCC; padding: 4px; text-align: center;"
    rows = []
    for s in segments:
        text_color = "#333333" if s["pci"] >= 55 else "#FFFFFF"
        rows.append(
            "<tr>"
            f'<td style="{cell}">{s["index"] + 1}</td>'
            f'<td style="{cell}">{s["start_m"]:.0f}&ndash;{s["end_m"]:.0f} m</td>'
            f'<td style="{cell} background-color: {s["color"]}; '
            f'color: {text_color}; font-weight: bold;">{s["pci"]}</td>'
            f'<td style="{cell}">{s["rating"]}</td>'
            f'<td style="{cell}">{s["n_defects"]}</td>'
            "</tr>"
        )
    return (
        '<h3 style="margin-top: 14px;">Segment PCI</h3>'
        '<table style="width: 100%; border-collapse: collapse; font-size: 10px;">'
        f'<tr><th style="{cell}">#</th><th style="{cell}">Chainage</th>'
        f'<th style="{cell}">PCI</th><th style="{cell}">Rating</th>'
        f'<th style="{cell}">Defects</th></tr>' + "".join(rows) + "</table>"
    )


def _build_street_table_html(street_segments: list[dict]) -> str:
    """Per-street PCI, the table a road-needs study is actually built from.

    The segment table above is cut every 100 m from wherever the drive started,
    which locates a repair but does not name it. This one is cut where the
    driven route changes street, so each row is something a city can put on a
    work order. Both are scored on the same sample-unit grid, so the network
    average is the same whichever way the route is cut.

    Worst first: a maintenance budget is spent from the bottom of the list up.
    """
    cell = "border: 1px solid #CCCCCC; padding: 4px; text-align: center;"
    rows = []
    for s in sorted(street_segments, key=lambda s: s["pci"]):
        text_color = "#333333" if s["pci"] >= 55 else "#FFFFFF"
        rows.append(
            "<tr>"
            f'<td style="{cell} text-align: left;">{esc(str(s["name"]))}</td>'
            f'<td style="{cell}">{s["start_m"]:.0f}&ndash;{s["end_m"]:.0f} m</td>'
            f'<td style="{cell}">{s["length_m"]:.0f} m</td>'
            f'<td style="{cell} background-color: {s["color"]}; '
            f'color: {text_color}; font-weight: bold;">{s["pci"]}</td>'
            f'<td style="{cell}">{s["rating"]}</td>'
            f'<td style="{cell}">{s["n_defects"]}</td>'
            "</tr>"
        )
    return (
        '<h3 style="margin-top: 14px;">Street PCI</h3>'
        '<table style="width: 100%; border-collapse: collapse; font-size: 10px;">'
        f'<tr><th style="{cell}">Street</th><th style="{cell}">Chainage</th>'
        f'<th style="{cell}">Length</th><th style="{cell}">PCI</th>'
        f'<th style="{cell}">Rating</th><th style="{cell}">Defects</th></tr>'
        + "".join(rows)
        + "</table>"
        + '<p style="font-size: 9px; color: #555555;">Rows are cut where the '
        "driven route changes street, and again at every recording break, so a "
        "row is one street in one place; a street driven in two clips gets one "
        "row per clip, each labelled with its own chainage. A stretch that "
        "matched no street is carried by the row next to it: the row before, or "
        "the row after where the stretch opens a clip. Rows therefore cover "
        "each clip a street was matched in, end to end. A clip where nothing "
        "matched contributes no row, so the row lengths need not sum to the "
        "whole driven route.</p>"
    )


def _build_evidence_appendix_html(rows: list[dict]) -> str:
    """The worst findings with the picture the model drew its box on.

    Everything above this point is a number about a road. This is the road. An
    engineer deciding whether to send a crew has to be able to check the claim,
    and the only thing that lets them check it from a desk is the frame the
    detection came from, cropped to the thing that was detected.

    One row per finding, worst first, in the same order as the inventory: the
    crop, what it was called, where it is, and what to do about it. Rows whose
    frame was never rendered still print -- the location and the action are the
    actionable part; the crop is the corroboration.

    Returns "" when there is nothing to show, which is the photo-upload path
    and any scan whose annotated frames were not kept.
    """
    if not rows:
        return ""

    cell = "border: 1px solid #CCCCCC; padding: 6px; vertical-align: top;"
    body = []
    for i, row in enumerate(rows):
        if row.get("crop"):
            # The alt says what the crop is and where it came from, then points
            # at the three cells beside it, which carry the same finding in
            # words. A screen reader that skips the picture loses nothing.
            alt = (
                f"Crop from {row.get('frame') or 'the annotated frame'} showing "
                f"the pavement around a detected "
                f"{str(row.get('class_name', 'defect')).replace('_', ' ').lower()}"
                "; the defect, its location and the recommended action are in "
                "the cells to the right of this image."
            )
            picture = (
                f'<img src="{row["crop"]}" width="150" alt="{esc(alt)}" '
                'style="border: 1px solid #999999;"/>'
            )
        else:
            picture = (
                '<span style="font-size: 9px; color: #777777;">no rendered frame</span>'
            )

        where = esc(str(row.get("street") or ""))
        lat, lon = row.get("lat"), row.get("lon")
        coords = (
            f"{lat:.6f}, {lon:.6f}"
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float))
            else "no GPS fix"
        )
        body.append(
            "<tr>"
            f'<td style="{cell} text-align: center;">{i + 1}</td>'
            f'<td style="{cell}">{picture}</td>'
            f'<td style="{cell}">'
            f"<b>{esc(str(row.get('class_name', 'Defect')))}</b><br/>"
            f'<span class="severity-badge" style="background-color: '
            f'{row.get("priority_color", "#888888")};">'
            f"{esc(str(row.get('priority_label', '')))}</span> "
            f'<span style="font-size: 9px;">{esc(str(row.get("severity", "")))}'
            "</span></td>"
            f'<td style="{cell} font-size: 10px;">'
            + (f"{where}<br/>" if where else "")
            + f'<span style="color: #555555;">{coords}</span><br/>'
            f'<span style="color: #777777; font-size: 9px;">'
            f"{esc(str(row.get('frame', '')))}</span></td>"
            f'<td style="{cell} font-size: 10px;">'
            f"{esc(str(row.get('action', '')))}</td>"
            "</tr>"
        )

    return f"""
    <div class="section">
        <h2>Evidence &mdash; the {len(rows)} highest-priority findings</h2>
        <table style="width: 100%; border-collapse: collapse;">
            <tr>
                <th style="{cell}">#</th>
                <th style="{cell}">What the model saw</th>
                <th style="{cell}">Defect</th>
                <th style="{cell}">Where</th>
                <th style="{cell}">Action</th>
            </tr>
            {"".join(body)}
        </table>
        <p style="font-size: 9px; color: #555555;">
            Each crop is cut from the annotated frame this defect was
            photographed on, around the box the detector drew, and is only ever
            shrunk &mdash; never enlarged. Ordering is safety priority, then
            suspected potholes, then severity, then confidence, which is the
            same order the defect inventory uses, so the two cannot disagree
            about which finding is worst. A crop is evidence of what the model
            flagged, not confirmation that the flag is right; that is what the
            field visit in the Action column is for.
        </p>
    </div>
    """


def _build_asset_summary_html(
    segments: list[dict],
    street_segments: list[dict] | None,
    pci_score: int,
    pci_rating: str,
    unscored_spans: list[dict] | None = None,
) -> str:
    """The section an asset management plan can quote, rather than read.

    The defect inventory below tells an inspector what to go and look at. A
    capital plan needs something else: how much road sits in what condition,
    which streets are worst, and one condition number for the network. Ontario
    municipalities have to report that last one annually under O. Reg. 588/17,
    so it is worth stating plainly and worth stating honestly -- this is an
    automated screen informed by D6433, not a certified field survey, and the
    section says so in as many words.

    Returns "" for the photo-upload path, which has no route to summarise.
    Nothing here is invented from thin data: bands no road landed in are left
    out rather than printed as 0%, and with no street matches there is simply
    no street list, because a chainage span is not a street name.
    """
    bands = condition_bands(segments)
    if not bands:
        return ""

    cell = "border: 1px solid #CCCCCC; padding: 4px; text-align: center;"

    # The length the segments below actually tile, and since B-Phase 5 the only
    # route length this app publishes anywhere. The ingest manifest records a
    # second figure -- 3,489 m against 3,571 m on the demo scan -- which is the
    # dashcam's speed-integrated odometer rather than a measurement of the
    # chainage axis these segments live on. The odometer is the better estimate
    # of metres driven; it is not the number a condition profile can be read
    # against. See app/pages/4_Report.py for the measurement and the 0.30-point
    # bound on what the disagreement is worth.
    scored_len_m = sum(float(s.get("length_m", 0.0)) for s in segments)
    tiles = [
        (f"{pci_score}", "Network PCI"),
        (esc(str(pci_rating)), "Condition"),
        (f"{scored_len_m:,.0f} m", "Scored length"),
        (f"{len(segments)}", "Segments scored"),
    ]
    tile_html = "".join(
        f'<td><div class="stat-value">{value}</div>'
        f'<div class="stat-label">{label}</div></td>'
        for value, label in tiles
    )

    band_rows = "".join(
        f'<tr><td style="{cell} text-align: left;">{b["rating"]}</td>'
        f'<td style="{cell}">{b["length_m"]:,.0f} m</td>'
        f'<td style="{cell}">{b["share_pct"]:.1f}%</td></tr>'
        for b in bands
    )
    band_html = (
        '<h3 style="margin-top: 14px;">Condition profile</h3>'
        '<table style="width: 100%; border-collapse: collapse; font-size: 10px;">'
        f'<tr><th style="{cell}">Condition</th>'
        f'<th style="{cell}">Length</th>'
        f'<th style="{cell}">Share of scored length</th></tr>' + band_rows + "</table>"
    )

    street_html = ""
    if street_segments:
        worst = sorted(street_segments, key=lambda s: s["pci"])[:10]
        # The chainage column is not decoration: a street driven in two clips
        # gets one row per clip, and without a range the two read as duplicates
        # of each other. On the demo scan Sheppard Avenue East is exactly that.
        rows = "".join(
            f'<tr><td style="{cell} text-align: left;">{esc(str(s["name"]))}</td>'
            f'<td style="{cell}">{s["start_m"]:,.0f}–{s["end_m"]:,.0f} m</td>'
            f'<td style="{cell}">{s["length_m"]:,.0f} m</td>'
            f'<td style="{cell}">{s["pci"]}</td>'
            f'<td style="{cell}">{s["rating"]}</td>'
            f'<td style="{cell}">{s["n_defects"]}</td></tr>'
            for s in worst
        )
        shown = (
            f" (worst {len(worst)} of {len(street_segments)})"
            if len(street_segments) > len(worst)
            else ""
        )
        street_html = (
            f'<h3 style="margin-top: 14px;">Worst streets{shown}</h3>'
            '<table style="width: 100%; border-collapse: collapse; font-size: 10px;">'
            f'<tr><th style="{cell}">Street</th>'
            f'<th style="{cell}">Chainage</th><th style="{cell}">Length</th>'
            f'<th style="{cell}">PCI</th><th style="{cell}">Rating</th>'
            f'<th style="{cell}">Defects</th></tr>' + rows + "</table>"
        )

    # Road that was driven but could not be scored. Saying nothing about it
    # would leave the scored length quietly short of the route, which is the
    # kind of gap a reader finds and stops trusting the rest of the document
    # over. ASTM sizes an asphalt sample unit at 2500 sq ft plus or minus 1000
    # (139-325 m2), and the deduct curves are drawn for densities measured over
    # an area in that band; a stretch below it has no sample unit, so it gets a
    # sentence rather than a number the standard cannot support.
    unscored_html = ""
    if unscored_spans:
        metres = sum(float(s.get("length_m", 0.0)) for s in unscored_spans)
        found = sum(int(s.get("n_defects", 0)) for s in unscored_spans)
        unscored_html = (
            '<p style="font-size: 9px; color: #555555; margin-top: 8px;">'
            f"A further {metres:,.0f} m of driven road, in "
            f"{len(unscored_spans)} "
            f"{'stretch' if len(unscored_spans) == 1 else 'stretches'}, is not "
            "included above: each is shorter than the smallest sample unit "
            "ASTM D6433 defines for asphalt (2,500 sq ft &plusmn; 1,000, about "
            "139&ndash;325 m&sup2;), so the density the score is computed from "
            "would be taken over an area the deduct curves were not drawn for. "
            f"The {found} defect(s) found there are listed in the inventory and "
            "shown on the map; they simply do not score a stretch of road."
            "</p>"
        )

    return f"""
    <div class="section">
        <h2>Asset Management Summary</h2>
        <table class="stats-table"><tr>{tile_html}</tr></table>
        {band_html}
        {street_html}
        {unscored_html}
        <div class="notes" style="margin-top: 12px;">
            Ontario Regulation 588/17 requires municipalities to publish a
            current level of service for their road assets, including surface
            condition. The network PCI above is that kind of measure, produced
            by a D6433-informed automated screen of dashcam imagery. It is not
            a certified condition survey and does not by itself discharge any
            reporting obligation; treat it as a screening layer that tells a
            qualified inspector where to look first.
        </div>
    </div>
    """


def generate_report_html(
    detection_results: list[dict],
    geo_results: list[dict] | None,
    project_info: dict,
    detections_override: list[dict] | None = None,
    pci_override: tuple[int, str, str] | None = None,
    segments: list[dict] | None = None,
    street_segments: list[dict] | None = None,
    route_len_m: float | None = None,
    evidence: list[dict] | None = None,
    unscored_spans: list[dict] | None = None,
) -> str:
    """Generate the full HTML report with safety-priority assessment.

    Args:
        detection_results: List of {"filename", "result"} from detection page.
        detections_override: Deduped defect list (video scans). When given, the
            summary, PCI, maintenance plan, and inventory use these instead of
            flattening detection_results; each defect carries its own lat/lon
            and best_frame.
        geo_results: List of {"filename", "result", "lat", "lon"} or None.
        project_info: Dict with keys: project_name, inspector_name, notes.
        pci_override: (score, rating, color) computed upstream (video scans use
            the length-weighted network PCI); None -> compute from detections.
        segments: Per-segment PCI rows from src.reporting.segments.segment_pci;
            when given, a Segment PCI table is added to the PCI section.
        street_segments: Street-bounded rows from
            src.mapping.streets.segments_by_street, as dicts. Empty or None
            whenever street data was unavailable, which is the documented
            fail-open state -- the report then carries chainage alone, exactly
            as it did before street matching existed.
        route_len_m: Scored length in metres -- the length the segments tile.
            Since B-Phase 5 the caller passes exactly that, so this and the
            asset summary's own sum are the same number by construction. It is
            accepted and deliberately not printed here: the asset summary
            derives it from the segments it is printing, so
            that its condition profile can be read against its own total.
            B-Phase 5 reconciles the two and decides which one survives.
        evidence: Rows from src.reporting.evidence.evidence_rows -- the worst
            findings with the crop the detector drew its box on. None or empty
            leaves the appendix out entirely, which is what the photo-upload
            path and any scan without annotated frames get.
        unscored_spans: Driven stretches too short to hold an ASTM sample unit,
            from src.reporting.segments.undersized_spans. They carry no PCI and
            no condition band, so the asset summary states their length rather
            than letting the scored length silently fall short of the route.
    """
    from src.detection.model import SAFETY_PRIORITIES, summarize_detections

    # Gather all detections (manhole suspects are infrastructure, not damage —
    # keep them out of the summary, PCI, plan, and inventory)
    if detections_override is not None:
        all_detections = exclude_manhole_suspects(detections_override)
    else:
        all_detections = exclude_manhole_suspects(
            [d for r in detection_results for d in r["result"]["detections"]]
        )
    summary = summarize_detections(all_detections)
    # No route, no PCI. `pci_override` arrives whenever the caller scored the
    # drive segment by segment; without it this used to fall back to
    # `compute_pci_score`, the network-wide deduct scorer, and print its answer
    # as the report's headline. That scorer saturates -- it is the source of the
    # dead "PCI 68" figure -- and on the photo path it was being handed a
    # handful of images and asked for a pavement condition index for a network
    # that was never surveyed. A PCI is a length-weighted property of a route;
    # a few photos are not one. So the section is omitted and says why
    # (B-Phase 7).
    if pci_override is not None:
        pci_score, pci_rating, pci_color = pci_override
    elif segments:
        # A route was scored, the caller just did not pass the total. Derive it
        # from the same segments the tables below print, never from the
        # network-wide scorer.
        pci_score, pci_rating, pci_color = network_pci(segments)
    else:
        pci_score = pci_rating = pci_color = None
    by_priority = summary.get("by_priority", {})

    # The legend has to describe the scale the printed rating came from.
    pci_ratings = PCI_RATINGS
    if segments:
        if any(s.get("method") == "density" for s in segments):
            pci_ratings = PCI_RATINGS_D6433
            pci_subtitle = (
                f"Network PCI &mdash; length-weighted average of {len(segments)} "
                "road segments, each scored from distress density over a fixed "
                "sample-unit grid (D6433-informed, not a certified survey)"
            )
        else:
            pci_subtitle = (
                f"Network PCI &mdash; length-weighted average of {len(segments)} "
                "road segments (type-weighted deducts per segment)"
            )
        segment_table_html = _build_segment_table_html(segments)
        if street_segments:
            segment_table_html += _build_street_table_html(street_segments)
    else:
        pci_subtitle = (
            "Based on ASTM D6433 type-weighted deduct values with CDV correction"
        )
        segment_table_html = ""
    pci_scale_html = _build_pci_scale_html(pci_ratings)

    if pci_score is None:
        pci_section_html = (
            '<div class="section"><h2>Pavement Condition Index (PCI)</h2>'
            '<div class="notes">Not scored. A PCI is a length-weighted score '
            "over a surveyed route, and this report covers individual images "
            "with no route behind them. The defects below are found, "
            "classified and prioritised; the condition index is not something "
            "they can be turned into. Scan a drive to get one.</div></div>"
        )
    else:
        pci_section_html = f"""
<div class="section">
    <h2>Pavement Condition Index (PCI)</h2>
    <div class="pci-box">
        <div class="pci-score">{pci_score}</div>
        <div class="pci-label">{pci_rating}</div>
        <div class="pci-subtitle">{pci_subtitle}</div>
    </div>
    <table class="pci-scale-table">
        <tr>{pci_scale_html}</tr>
    </table>
    {segment_table_html}
</div>"""

    # Generate charts
    chart_b64 = generate_chart_base64(summary)
    priority_chart_b64 = _generate_priority_chart_base64(by_priority)

    # Build safety assessment (with inspector-override attribution line)
    inspector_has_overrides = bool(project_info.get("inspector_has_overrides", False))
    safety_assessment_html = _build_safety_assessment_html(
        summary, pci_score, inspector_has_overrides=inspector_has_overrides
    )

    # Build maintenance plan
    maintenance_plan_html = _build_maintenance_plan_html(all_detections)
    mms_timeline_html = _build_mms_timeline_html(all_detections)

    # Say out loud what was left out, so the inventory's row count is explainable.
    manholes_excluded = int(project_info.get("manholes_excluded", 0) or 0)
    manhole_note_html = (
        "<div class='section'><h2>Excluded from scoring</h2><div class='notes'>"
        f"{manholes_excluded} detection(s) were judged to be manhole or utility "
        "covers. Covers are infrastructure, not pavement damage, so they are "
        "excluded from the PCI and from the defect inventory below. They remain "
        "visible for review on the Detection page.</div></div>"
        if manholes_excluded
        else ""
    )

    asset_summary_html = _build_asset_summary_html(
        segments or [], street_segments, pci_score, pci_rating, unscored_spans
    )
    evidence_html = _build_evidence_appendix_html(evidence or [])

    # Build methodology
    methodology_html = _build_methodology_html(
        density=bool(segments) and any(s.get("method") == "density" for s in segments)
    )

    # Build defect rows: (filename, lat, lon, det) per row
    # "No location" rather than a coordinate, wherever there is no fix. Since
    # B-Phase 7 the photo path reaches here with lat/lon of None on every row
    # instead of the invented campus coordinates it used to be given, and this
    # lookup formatted them unguarded -- a TypeError on the first GPS-less
    # photo report.
    if detections_override is not None:
        flat_dets = [
            (
                d.get("best_frame", "-"),
                f"{d['lat']:.6f}" if d.get("lat") is not None else NO_LOCATION,
                f"{d['lon']:.6f}" if d.get("lon") is not None else NO_LOCATION,
                d,
            )
            for d in exclude_manhole_suspects(detections_override)
        ]
    else:
        flat_dets = []
        for item in detection_results:
            filename = item["filename"]
            lat = lon = NO_LOCATION

            # Find matching geo result
            if geo_results:
                for g in geo_results:
                    if g["filename"] == filename:
                        if g.get("lat") is not None and g.get("lon") is not None:
                            lat = f"{g['lat']:.6f}"
                            lon = f"{g['lon']:.6f}"
                        break

            for det in exclude_manhole_suspects(item["result"]["detections"]):
                flat_dets.append((filename, lat, lon, det))

    defect_rows = []
    for filename, lat, lon, det in flat_dets:
        priority_key = det.get("safety_priority", "routine")
        priority_info = SAFETY_PRIORITIES.get(
            priority_key, SAFETY_PRIORITIES["routine"]
        )
        width_px = det.get("width_pixels", 0.0)

        defect_rows.append(
            {
                "filename": filename,
                "class_name": det["class_name"],
                "confidence": f"{det['confidence']:.1%}",
                "severity": det["severity"].upper(),
                "severity_color": SEVERITY_COLORS.get(det["severity"], "#888"),
                "severity_score": f"{det.get('severity_score', 0):.2f}",
                "priority_label": priority_info["label"],
                "priority_color": priority_info["color_hex"],
                "area_pixels": f"{det.get('area_pixels', 0):,}",
                "width_px": f"{width_px:.0f}" if width_px > 0 else "-",
                "action": det.get("recommended_action", ""),
                "lat": lat,
                "lon": lon,
            }
        )

    # Sort defect rows by priority (critical first), then severity score descending
    priority_order = {"CRITICAL": 0, "URGENT": 1, "MONITOR": 2, "ROUTINE": 3}
    defect_rows.sort(
        key=lambda r: (
            priority_order.get(r["priority_label"], 99),
            -float(r["severity_score"]),
        )
    )

    now = datetime.now().astimezone().strftime("%B %d, %Y at %I:%M %p")
    # Escaped: these three are free-text sidebar fields and the report HTML is
    # built with f-strings, then rendered via st.components.v1.html. Without
    # escaping, a project name of "</div><img src=x onerror=...>" executes in
    # the preview iframe.
    project_name = esc(str(project_info.get("project_name", "Pavement Inspection")))
    inspector_name = esc(str(project_info.get("inspector_name", "Inspector")))
    notes = esc(str(project_info.get("notes", "")))

    # Priority summary counts
    critical_count = by_priority.get("critical", 0)
    urgent_count = by_priority.get("urgent", 0)
    monitor_count = by_priority.get("monitor", 0)
    routine_count = by_priority.get("routine", 0)

    # Build priority summary row
    priority_summary_html = f"""
    <table class="stats-table">
        <tr>
            <td style="border-bottom:3px solid #FF1744;">
                <div class="stat-value" style="color:#FF1744;">{critical_count}</div>
                <div class="stat-label">Critical</div>
            </td>
            <td style="border-bottom:3px solid #FF9100;">
                <div class="stat-value" style="color:#FF9100;">{urgent_count}</div>
                <div class="stat-label">Urgent</div>
            </td>
            <td style="border-bottom:3px solid #FFC400;">
                <div class="stat-value" style="color:#B8860B;">{monitor_count}</div>
                <div class="stat-label">Monitor</div>
            </td>
            <td style="border-bottom:3px solid #00C853;">
                <div class="stat-value" style="color:#00C853;">{routine_count}</div>
                <div class="stat-label">Routine</div>
            </td>
        </tr>
    </table>
    """

    # Build defect inventory table
    if defect_rows:
        inventory_rows = "".join(
            f"<tr>"
            f"<td>{i + 1}</td>"
            f"<td>{esc(str(r['filename']))}</td>"
            f"<td>{r['class_name']}</td>"
            f"<td><span class='severity-badge' style='background-color:{r['priority_color']};'>"
            f"{r['priority_label']}</span></td>"
            f"<td>{r['confidence']}</td>"
            f"<td><span class='severity-badge' style='background-color:{r['severity_color']};'>"
            f"{r['severity']}</span> ({r['severity_score']})</td>"
            f"<td>{r['width_px']}</td>"
            f"<td>{r['area_pixels']}</td>"
            f"<td>{r['lat']}</td>"
            f"<td>{r['lon']}</td>"
            f"<td style='font-size:8px;'>{esc(str(r['action']))}</td>"
            f"</tr>"
            for i, r in enumerate(defect_rows[:MAX_INVENTORY_ROWS])
        )
        omitted = max(0, len(defect_rows) - MAX_INVENTORY_ROWS)
        shown_note = (
            f"<p style='font-size:10px;color:#555;'>Showing the "
            f"{min(len(defect_rows), MAX_INVENTORY_ROWS)} highest-priority of "
            f"{len(defect_rows)} defects; {omitted} lower-priority "
            f"{'row' if omitted == 1 else 'rows'} omitted. Ordered by safety "
            f"priority, then severity.</p>"
            if omitted
            else ""
        )
        inventory_html = (
            "<table>"
            "<tr><th>#</th><th>File</th><th>Defect Type</th><th>Priority</th>"
            "<th>Confidence</th><th>Severity</th><th>Width (px)</th>"
            "<th>Area (px)</th><th>Latitude</th><th>Longitude</th>"
            "<th>Action</th></tr>" + inventory_rows + "</table>" + shown_note
        )
    else:
        inventory_html = "<p>No defects detected in the analyzed images.</p>"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
    @page {{
        size: letter;
        margin: 1.5cm;
    }}
    body {{
        font-family: Helvetica, Arial, sans-serif;
        /* The document paints its own page. It always set dark ink and never a
           ground, which is invisible on paper -- a PDF page is white already --
           but the Report screen renders this same HTML in
           st.components.v1.html, and an iframe with no background shows the
           app's dark theme through it. #333333 body text on #1A1917 is what a
           visitor actually saw: headings, table rows, captions and the PCI
           subtitle all but unreadable, on the page whose hero IS the report.
           Stated here rather than fixed in the app, because a document that
           only reads correctly against one particular host page is the bug. */
        background-color: #FFFFFF;
        color: #333333;
        line-height: 1.5;
        font-size: 11px;
    }}
    .header {{
        background-color: #1a237e;
        color: white;
        padding: 25px 30px;
        margin-bottom: 20px;
    }}
    .header h1 {{
        margin: 0 0 5px 0;
        font-size: 24px;
        color: white;
    }}
    .header .subtitle {{
        font-size: 13px;
        color: #ccccdd;
    }}
    .header .meta {{
        margin-top: 10px;
        font-size: 11px;
        color: #bbbbcc;
    }}
    .section {{
        margin: 20px 0;
    }}
    .section h2 {{
        color: #1a237e;
        font-size: 16px;
        border-bottom: 2px solid #1a237e;
        padding-bottom: 5px;
        margin-bottom: 12px;
    }}
    .pci-box {{
        text-align: center;
        padding: 20px;
        border: 2px solid {pci_color};
        margin: 15px 0;
    }}
    .pci-score {{
        font-size: 48px;
        font-weight: bold;
        color: {pci_color};
    }}
    .pci-label {{
        font-size: 18px;
        color: {pci_color};
        font-weight: bold;
    }}
    .pci-subtitle {{
        font-size: 11px;
        color: #666666;
        margin-top: 5px;
    }}
    .stats-table {{
        width: 100%;
        margin: 15px 0;
    }}
    .stats-table td {{
        width: 25%;
        text-align: center;
        padding: 12px;
        background-color: #f5f5f5;
        border: none;
    }}
    .stat-value {{
        font-size: 24px;
        font-weight: bold;
        color: #1a237e;
    }}
    .stat-label {{
        font-size: 10px;
        color: #666666;
        text-transform: uppercase;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 10px;
        margin: 10px 0;
    }}
    th {{
        background-color: #1a237e;
        color: white;
        padding: 8px 6px;
        text-align: left;
        font-size: 10px;
    }}
    td {{
        padding: 6px;
        border-bottom: 1px solid #e0e0e0;
    }}
    .severity-badge {{
        padding: 2px 8px;
        color: white;
        font-weight: bold;
        font-size: 9px;
    }}
    .chart-container {{
        text-align: center;
        margin: 15px 0;
    }}
    .chart-container img {{
        width: 300px;
    }}
    .notes {{
        background-color: #f5f5f5;
        padding: 12px;
        border-left: 4px solid #1a237e;
        font-style: italic;
    }}
    .footer {{
        margin-top: 30px;
        text-align: center;
        color: #999999;
        font-size: 9px;
        border-top: 1px solid #e0e0e0;
        padding-top: 10px;
    }}
    .pci-scale-table {{
        width: 100%;
        margin: 10px 0;
        font-size: 9px;
    }}
    .pci-scale-table td {{
        width: 20%;
        text-align: center;
        padding: 4px 2px;
        color: white;
        font-weight: bold;
        border: none;
    }}
</style>
</head>
<body>

<div class="header">
    <h1>{project_name}</h1>
    <div class="subtitle">Automated Pavement Inspection Report</div>
    <div class="meta">
        Inspector: {inspector_name} &nbsp;|&nbsp;
        Date: {now} &nbsp;|&nbsp;
        Images Analyzed: {len(detection_results)}
    </div>
</div>

{safety_assessment_html}

{pci_section_html}
{asset_summary_html}
{evidence_html}
<div class="section">
    <h2>Safety Priority Summary</h2>
    {priority_summary_html}
</div>

<div class="section">
    <h2>Executive Summary</h2>
    <table class="stats-table">
        <tr>
            <td>
                <div class="stat-value">{summary["total_detections"]}</div>
                <div class="stat-label">Total Defects</div>
            </td>
            <td>
                <div class="stat-value" style="color: #FF1744;">{summary["by_severity"]["high"]}</div>
                <div class="stat-label">High Severity</div>
            </td>
            <td>
                <div class="stat-value" style="color: #FF9100;">{summary["by_severity"]["medium"]}</div>
                <div class="stat-label">Medium Severity</div>
            </td>
            <td>
                <div class="stat-value" style="color: #00C853;">{summary["by_severity"]["low"]}</div>
                <div class="stat-label">Low Severity</div>
            </td>
        </tr>
    </table>
    {"<p><b>Average Confidence:</b> " + f"{summary['avg_confidence']:.1%}</p>" if summary["total_detections"] > 0 else ""}
    <p><b>Images Analyzed:</b> {len(detection_results)}</p>
</div>

<div class="section">
    <h2>Distribution Analysis</h2>
    <table style="border:none;"><tr>
        <td style="width:50%; border:none; vertical-align:top;">
            {"<div class='chart-container'><img alt='Bar chart of defect counts by severity; the same counts are listed in the severity table above.' src='data:image/png;base64," + chart_b64 + "'/></div>" if chart_b64 else "<p>No severity data.</p>"}
        </td>
        <td style="width:50%; border:none; vertical-align:top;">
            {"<div class='chart-container'><img alt='Bar chart of defect counts by safety priority; the same counts are listed in the priority table above.' src='data:image/png;base64," + priority_chart_b64 + "'/></div>" if priority_chart_b64 else "<p>No priority data.</p>"}
        </td>
    </tr></table>
</div>

{maintenance_plan_html}
{mms_timeline_html}

<div class="section">
    <h2>Defect Inventory</h2>
    {inventory_html}
</div>

{manhole_note_html}
{f"<div class='section'><h2>Inspector Notes</h2><div class='notes'>{notes}</div></div>" if notes else ""}

{methodology_html}

<div class="footer">
    Generated by PaveScan AI &mdash; Automated Pavement Inspection System<br>
    Assessment methodology informed by ASTM D6433 Standard Practice for Pavement Condition Index Surveys<br>
    {now}
</div>

</body>
</html>"""

    return html


def html_to_pdf(html_string: str) -> bytes:
    """Convert an HTML string to PDF bytes using xhtml2pdf."""
    buf = io.BytesIO()
    pisa.CreatePDF(html_string, dest=buf)
    buf.seek(0)
    return buf.read()
