"""The car's own bonnet is not somebody's vehicle, and the banner is not scenery.

Two corrections to what the redactor publishes, both driven by one measurement.

YOLOX classifies the dashcam's own hood as a vehicle in 140 of the 332 exported
frames (42.2 %, measured 2026-09-04). Each of those boxes is huge, and with the
12 % padding it swallows the lower half of the picture: the first full corpus run
blurred 57.4 % of the average frame and left 78 frames over 90 % blurred, five of
them a featureless grey rectangle. That is a privacy control destroying the thing
it is protecting, and the drive destination shows a full frame on every dot click.

The pipeline already knows where the bonnet is. `detection.hood_calibration`
finds it from persistent horizontal edges, per clip, and the app's stage strip
uses it for the same reason (`app/stages.py`). This module reuses that estimate
instead of inventing a second hood heuristic:

  1. a vehicle box that is mostly inside the hood mask is the car itself, dropped;
  2. everything below the hood's first full-width row is bonnet by construction,
     so a strip there costs no scenery and takes the burned-in banner with it --
     DELLFY branding, date, time, lat/lon and speed, off every published frame.

Nothing here touches a face box or a plate-detector box. A dropped hood box can
only remove coverage of the bonnet, and any plate the detector actually found is
its own region and is still blurred.

Per clip matters and is not a style preference. Measured over the export: masks
estimated per stretch cover 18.8-34.0 % of the frame, while one mask estimated
over all 332 frames at once collapses to 10.9 % (IoU 0.32-0.58 against the
per-stretch masks) because the camera moved between stretches and only the
intersection stays persistent. That collapsed mask would suppress almost nothing.
"""

import numpy as np

from src.detection.hood_calibration import estimate_hood_mask

from .redact import Region

# A vehicle box with at least this much of its area inside the hood mask is the
# bonnet, not traffic. Planner's ruling, 2026-09-04, after this was measured over
# all 332 exported frames: the bonnet boxes cluster at 51.9-57.7 % overlap because
# YOLOX draws them up into the road, so a 60 % cut left 44 frames blurred to 100 %
# while 50 % leaves none. Below ~45 % the curve is flat, so this is not a knife edge.
HOOD_OVERLAP_DROP = 0.50

# A row counts as full width when the mask spans essentially all of it. Not 1.0:
# the mask is resized with INTER_NEAREST from the 480 px analysis width, which
# leaves single-column gaps on the edges of an otherwise solid row.
FULL_WIDTH_COVERAGE = 0.99

# Sources that describe a vehicle body. Face boxes and real plate detections are
# never dropped here, whatever the mask says.
VEHICLE_SOURCES = frozenset({"vehicle_fallback"})


def hood_mask(frames):
    """Hood mask for one clip, or None when there is no trustworthy hood line.

    Thin pass-through to the detection module so callers do not import a
    detection internal, and so "no hood" stays a single documented concept.
    Guards inside `estimate_hood_mask` (frame count, mixed shapes, static
    scenes, no wide persistent contour) already return None; this fails open the
    same way, and a None mask means nothing is dropped and no strip is drawn.
    """
    if not frames:
        return None
    shape = frames[0].shape[:2]
    if any(f.shape[:2] != shape for f in frames):
        return None
    return estimate_hood_mask(frames)


def strip_top(mask):
    """First row the hood spans edge to edge, or None.

    Everything from this row down is bonnet in every column, so a redaction
    strip there cannot remove road, sky or traffic -- which is what makes the
    banner cheap to remove. Measured from the mask rather than assumed: it lands
    at 74.4-82.7 % of frame height across the five exported stretches, and the
    banner sits below 93 % in all of them.
    """
    if mask is None:
        return None
    coverage = (mask > 0).mean(axis=1)
    full = np.flatnonzero(coverage >= FULL_WIDTH_COVERAGE)
    return int(full.min()) if full.size else None


def banner_region(mask, shape):
    """Full-width redaction strip over the bonnet, or None when there is no hood.

    Covers the burned-in banner without a magic number: the top edge is the row
    the hood first spans edge to edge, measured from the mask for this clip.
    """
    top = strip_top(mask)
    height, width = shape[:2]
    if top is None or top >= height:
        return None
    return Region("overlay", (0, top, width, height), 1.0, "banner_strip")


def hood_overlap(box, mask):
    """Fraction of `box` that lies inside the hood mask."""
    x1, y1, x2, y2 = box
    height, width = mask.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float((mask[y1:y2, x1:x2] > 0).mean())


def apply_hood_corrections(regions, mask, shape, threshold=HOOD_OVERLAP_DROP):
    """Both corrections for one frame: returns (regions_to_redact, dropped).

    Order matters only for reporting -- the strip is appended after the drop so
    a caller counting `dropped` sees bonnet boxes, never the strip it just added.
    """
    kept, dropped = drop_hood_vehicles(regions, mask, threshold)
    banner = banner_region(mask, shape)
    if banner is not None:
        kept.append(banner)
    return kept, dropped


def drop_hood_vehicles(regions, mask, threshold=HOOD_OVERLAP_DROP):
    """Drop vehicle boxes that are mostly the car's own bonnet.

    Returns the kept regions and the dropped ones, so the caller can report what
    was removed instead of the count quietly changing.
    """
    if mask is None:
        return list(regions), []
    kept, dropped = [], []
    for region in regions:
        if region.source in VEHICLE_SOURCES and (
            hood_overlap(region.bbox, mask) >= threshold
        ):
            dropped.append(region)
        else:
            kept.append(region)
    return kept, dropped
