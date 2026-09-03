"""The evidence behind the ten worst findings: a crop, a place, an action.

The report already tells a city HOW MUCH bad road it has and WHERE. What it
never did was show the road. An inspector reading a PDF that says "Pothole,
CRITICAL, 43.786, -79.219" has to take it entirely on trust, and the honest
answer to "should I believe this" is a picture of the thing.

So the appendix is ten rows, worst first, and each row carries the crop the
model drew its box on. Not a thumbnail of the whole frame -- a 2560 px dashcam
frame printed two inches wide shows a grey smear -- but the neighbourhood of
the detection, cut from the annotated render at its own resolution.

Two rules the crops obey, both deliberate:

* **Never upscale.** A crop is cut from the annotated frame as it ships and
  only ever shrunk. It is therefore at most as revealing as the frame the
  repository and the live app already publish, and usually far less, because it
  is a patch of road surface rather than a street scene. The bundled frames are
  published under a documented decision (`docs/data-provenance.md`); this
  appendix adds no new exposure to it.
* **Only frames that shipped.** The demo bundles twenty annotated renders, not
  all 693. A defect whose frame was never rendered simply gets no crop and the
  row still prints -- the place and the action are the useful part, the picture
  is the corroboration.
"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2

from src.detection.taxonomy import (
    SAFETY_PRIORITIES,
    defect_sort_key,
    scale_detections,
)

DEFAULT_EVIDENCE_ROWS = 10

# 320 px wide is about 2.2 inches on a letter page at the appendix's print
# size, which is enough to read a crack against the asphalt around it. The 4:3
# frame is what makes ten rows line up as a column instead of a ragged edge.
_CROP_WIDTH_PX = 320
_CROP_ASPECT = 4 / 3
_CROP_QUALITY = 80

# How much road to keep around the box. A crop cut exactly to the detection is
# a picture of a crack with nothing to judge it against; roughly half the box
# again on each side puts it back in its lane. Both bounds are fractions of the
# frame's own width so the framing survives a change of camera resolution.
_CROP_PAD = 0.6
_CROP_PAD_CAP = 0.07  # never pad by more than this much of the frame
_CROP_MIN_WIDTH = 0.27  # nor cut a window narrower than this much of it


def _crop_box(
    bbox: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """The padded, aspect-corrected, in-bounds rectangle to cut.

    Grown from the detection, squared off to ``_CROP_ASPECT`` about the box's
    own centre, then pushed back inside the frame -- shifted first and only
    shrunk if it still does not fit, so a detection against the frame edge
    keeps as much of its surroundings as the frame can give it.
    """
    x1, y1, x2, y2 = bbox
    centre_x, centre_y = (x1 + x2) / 2, (y1 + y2) / 2

    # Both the padding and the floor are fractions of the frame, so a crop
    # frames its defect the same way whether it came from a 1200 px demo frame
    # or a 2560 px scan.
    pad_cap = width * _CROP_PAD_CAP
    pad_x = min(max((x2 - x1) * _CROP_PAD, 24.0), pad_cap)
    pad_y = min(max((y2 - y1) * _CROP_PAD, 24.0), pad_cap)

    # Width first, then height from the aspect, then a floor. The floor is what
    # keeps the appendix readable: most detections are 30-80 px across on a
    # 1200 px frame, and a crop that tight is printed at 2.2 inches from 80
    # pixels of data -- a mush. Widening costs nothing (the pixels already
    # exist and are never invented) and puts the defect back in its lane, which
    # is what makes it judgeable. The cap on the padding is the other half of
    # that: a 309 px transverse crack padded by 60% each side reached most of
    # the frame, and a "crop" that is the whole photograph shows a storefront
    # and a car park instead of a road defect.
    box_w = max((x2 - x1) + 2 * pad_x, (y2 - y1) + 2 * pad_y, width * _CROP_MIN_WIDTH)
    box_w = min(box_w, float(width))
    box_h = min(box_w / _CROP_ASPECT, float(height))
    box_w = min(box_h * _CROP_ASPECT, float(width))

    left, top = centre_x - box_w / 2, centre_y - box_h / 2
    left = min(max(left, 0.0), width - box_w)
    top = min(max(top, 0.0), height - box_h)
    return int(left), int(top), int(left + box_w), int(top + box_h)


def crop_data_uri(image, bbox: tuple[float, float, float, float]) -> str | None:
    """A base64 JPEG of the defect's neighbourhood, or None if it cannot be cut."""
    height, width = image.shape[:2]
    left, top, right, bottom = _crop_box(bbox, width, height)
    if right - left < 8 or bottom - top < 8:
        return None

    crop = image[top:bottom, left:right]
    # Only ever down. An upscaled crop would be a sharper view of the frame
    # than the frame itself, which is exactly what the privacy rule forbids.
    if crop.shape[1] > _CROP_WIDTH_PX:
        scale = _CROP_WIDTH_PX / crop.shape[1]
        crop = cv2.resize(
            crop,
            (_CROP_WIDTH_PX, max(1, round(crop.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, _CROP_QUALITY])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def evidence_rows(
    defects: list[dict],
    *,
    scan_dir: str | Path | None,
    street_names: dict[str, str] | None = None,
    detection_frame_size: tuple[int, int] | None = None,
    limit: int = DEFAULT_EVIDENCE_ROWS,
) -> list[dict]:
    """The worst ``limit`` defects, each with its crop, its place and its action.

    Ordering is ``defect_sort_key`` -- the same worst-first rule the defect
    inventory and the bundled thumbnails already use, so the appendix, the
    inventory and the filmstrip cannot disagree about which finding is worst.
    It is a total order over the record's own fields, so the appendix is
    deterministic: the same scan always produces the same ten rows.
    """
    streets = street_names or {}
    annotated = Path(scan_dir) / "annotated" if scan_dir else None
    rows: list[dict] = []

    for defect in sorted(defects, key=defect_sort_key)[:limit]:
        frame = str(defect.get("best_frame") or "")
        priority = defect.get("safety_priority", "routine")
        info = SAFETY_PRIORITIES.get(priority, SAFETY_PRIORITIES["routine"])

        crop = None
        path = annotated / frame if annotated and frame else None
        if path is not None and path.exists():
            image = cv2.imread(str(path))
            if image is not None:
                # The box is in the detector's pixel space; the shipped frame
                # may be a downscale of it.
                scaled = scale_detections(
                    [defect], detection_frame_size, image.shape[1::-1]
                )
                crop = crop_data_uri(image, scaled[0]["bbox"])

        rows.append(
            {
                "frame": frame,
                "crop": crop,
                "class_name": str(defect.get("class_name", "Defect")),
                "severity": str(defect.get("severity", "")).upper(),
                "priority_label": info["label"],
                "priority_color": info["color_hex"],
                "street": streets.get(frame) or "",
                "lat": defect.get("lat"),
                "lon": defect.get("lon"),
                "action": str(defect.get("recommended_action", "")),
            }
        )
    return rows
