"""Pictures that are safe to publish.

Every picture goes through the plate, face and vehicle finders before it is
cropped, and any vehicle found is softened whole: the plate finder misses
Ontario plates too often to be trusted alone. The camera car's bonnet and the
date/GPS line burned into dashcam video are cropped away.

The finders are not perfect, so somebody still has to look at every picture
before a drive goes public. `scripts/publish_drive.py` prints a sheet for that.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.privacy.hood import apply_hood_corrections, strip_top
from src.privacy.redact import drop_oversize_plates, find_regions, padded_box

SHAPE = (3, 2)
# Share of the frame width a picture shows: the road, and enough street around
# it to know where you are.
WIDTH_SHARE = 0.45
# A plate character is about 1/40 of the width of the car it is on; blurring by
# twice that leaves the car and none of the plate.
# The plate finder calls clouds and treetops plates. Those boxes are huge, and
# the plate of the nearest car is still under half a percent of the picture.
MAX_PLATE_SHARE = 0.01
_VEHICLE_SIGMA = 0.05
_SMALL_SIGMA = 0.25


def hide_people_and_plates(image: np.ndarray, hood: np.ndarray | None) -> np.ndarray:
    """A copy with every vehicle, plate and head blurred beyond reading."""
    found, _ = drop_oversize_plates(find_regions(image), image.shape, MAX_PLATE_SHARE)
    if hood is not None:
        found = apply_hood_corrections(found, hood, image.shape)
        found = found[0] if isinstance(found, tuple) else found
    out = image.astype(np.float32)
    for region in found:
        if region.kind == "overlay":
            continue
        x1, y1, x2, y2 = padded_box(region, image.shape)
        size = max(x2 - x1, y2 - y1)
        share = _VEHICLE_SIGMA if region.source == "vehicle_fallback" else _SMALL_SIGMA
        sigma = max(7.0, size * share)
        margin = int(sigma * 3)
        ax, ay = max(0, x1 - margin), max(0, y1 - margin)
        bx = min(image.shape[1], x2 + margin)
        by = min(image.shape[0], y2 + margin)
        soft = cv2.GaussianBlur(out[ay:by, ax:bx], (0, 0), sigma)
        # Fade the edge outside the box, so the inside is always fully blurred.
        fade = np.zeros(soft.shape[:2], np.float32)
        fade[y1 - ay : y2 - ay, x1 - ax : x2 - ax] = 1.0
        rim = max(3, int(size * 0.03))
        grown = cv2.dilate(fade, np.ones((2 * rim + 1, 2 * rim + 1), np.uint8))
        fade = np.maximum(fade, cv2.GaussianBlur(grown, (0, 0), rim / 2))[..., None]
        out[ay:by, ax:bx] = soft * fade + out[ay:by, ax:bx] * (1 - fade)
    return np.clip(out, 0, 255).astype(np.uint8)


def crop_box(
    box: list[float], shape: tuple[int, ...], hood: np.ndarray | None
) -> tuple[int, int, int, int]:
    """x1, y1, x2, y2 of the published picture: ``box`` in view, no bonnet."""
    height, width = shape[:2]
    w = round(width * WIDTH_SHARE)
    x = int(np.clip((box[0] + box[2]) / 2 - w / 2, 0, width - w))
    floor = height
    if hood is not None:
        columns = hood[:, x : x + w] > 0
        rows = np.where(columns.any(axis=0), columns.argmax(axis=0), height)
        floor = int(np.median(rows))
        full = strip_top(hood)
        floor = min(floor, full) if full is not None else floor
    floor = int(np.clip(max(floor, box[3] + 12), 0, height))
    h = min(round(w * SHAPE[1] / SHAPE[0]), floor)
    return x, floor - h, x + w, floor
