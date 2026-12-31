"""Detect privacy regions and blur them without changing pixels outside their boxes."""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import cv2
import numpy as np

from .detectors import PlateDetector, VehicleDetector
from .models import model_path


@dataclass(frozen=True)
class Region:
    # "overlay" is not a detection: it is a fixed area we redact on purpose, the
    # burned-in dashcam banner. It is a separate kind so the report never counts
    # it as a face or a plate we claim to have found.
    kind: Literal["face", "plate", "overlay"]
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2; exclusive bottom/right
    score: float
    source: str = "manual"


@lru_cache(maxsize=1)
def _detectors():
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    face = cv2.FaceDetectorYN.create(model_path("face"), "", (320, 320), 0.5, 0.3)
    return face, PlateDetector(), VehicleDetector()


def _validate(image):
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("Expected a nonempty uint8 BGR image")


def _views(image):
    h, w = image.shape[:2]
    # Overview finds large objects; overlapping native-resolution tiles retain small plates.
    scale = min(1.0, 960 / max(h, w))
    if scale < 1:
        view = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
        yield view, (0, 0), (w / view.shape[1], h / view.shape[0])

    def starts(length):
        return sorted(set(range(0, max(1, length - 960), 720)) | {max(0, length - 960)})

    for y in starts(h):
        for x in starts(w):
            yield image[y : y + 960, x : x + 960], (x, y), (1.0, 1.0)


def find_regions(image_bgr) -> list[Region]:
    """Local inference only; missing/corrupt models abort rather than pass images through.

    Not thread-safe: OpenCV nets are cached for this sequential batch pipeline.
    Fallback sources are explicit, not claimed as direct plate/face detections.
    """
    _validate(image_bgr)
    face, plate, vehicle = _detectors()
    h, w = image_bgr.shape[:2]
    regions = []

    def add(kind, box, score, source, offset, scale):
        x1, y1, x2, y2 = box
        x1 = max(0, math.floor(x1 * scale[0] + offset[0]))
        y1 = max(0, math.floor(y1 * scale[1] + offset[1]))
        x2 = min(w, math.ceil(x2 * scale[0] + offset[0]))
        y2 = min(h, math.ceil(y2 * scale[1] + offset[1]))
        if x2 > x1 and y2 > y1:
            regions.append(Region(kind, (x1, y1, x2, y2), round(score, 6), source))

    for view, offset, scale in _views(image_bgr):
        vh, vw = view.shape[:2]
        # Small tensors (notably 96px-wide crops) produced unstable/NaN LPD
        # outputs in OpenCV 4.11. Keep both dimensions at its tested 320px floor.
        ph, pw = max(320, math.ceil(vh / 32) * 32), max(320, math.ceil(vw / 32) * 32)
        padded = cv2.copyMakeBorder(view, 0, ph - vh, 0, pw - vw, cv2.BORDER_REPLICATE)
        face.setInputSize((pw, ph))
        _, faces = face.detect(padded)
        for row in [] if faces is None else faces:
            x, y, bw, bh = row[:4]
            add("face", (x, y, x + bw, y + bh), float(row[-1]), "yunet", offset, scale)
        for box, score in plate.detect(padded):
            add("plate", box, score, "lpd_yunet", offset, scale)
        for box, score, category in vehicle.detect(view):
            if category == 0:
                x1, y1, x2, y2 = box
                box = (x1, y1, x2, y1 + 0.45 * (y2 - y1))
                add("face", box, score, "person_head_fallback", offset, scale)
            else:
                add("plate", box, score, "vehicle_fallback", offset, scale)
    # Merge overlapping same-source boxes by union, never shrink redaction coverage.
    merged = []
    for region in sorted(
        set(regions), key=lambda r: (r.kind, r.source, r.bbox, -r.score)
    ):
        box = region.bbox
        score = region.score
        changed = True
        while changed:
            changed = False
            for previous in list(merged):
                if (previous.kind, previous.source) != (region.kind, region.source):
                    continue
                a, b, c, d = previous.bbox
                x, y, z, t = box
                intersection = max(0, min(c, z) - max(a, x)) * max(
                    0, min(d, t) - max(b, y)
                )
                union = (c - a) * (d - b) + (z - x) * (t - y) - intersection
                if intersection / union > 0.4:
                    box = (min(a, x), min(b, y), max(c, z), max(d, t))
                    score = max(score, previous.score)
                    merged.remove(previous)
                    changed = True
        merged.append(Region(region.kind, box, score, region.source))
    return sorted(merged, key=lambda r: (r.kind, r.bbox, r.source, -r.score))


# A licence plate is a small object. Across the exported drive a true plate box
# is well under 1 % of a 1600x900 frame, so a cap here has orders of magnitude of
# headroom over any real detection. It exists because LPD-YuNet returns occasional
# enormous boxes -- 148 of them larger than a quarter of the frame, one covering
# the sky at 55.7 % -- which are not plates by any reading and which blurred the
# top half of the worst frames. Planner's ruling, 2026-09-04: cap at 10 %.
MAX_PLATE_FRAME_FRACTION = 0.10

# Only the real plate detector is capped. The vehicle fallback is deliberately
# allowed to be huge: a nearby car legitimately fills the frame, and it is the
# thing still covering every vehicle after a giant false "plate" is removed.
CAPPED_SOURCES = frozenset({"lpd_yunet"})


def drop_oversize_plates(regions, shape, max_fraction=MAX_PLATE_FRAME_FRACTION):
    """Drop plate-detector boxes too large to be a plate. Returns (kept, dropped).

    `max_fraction=None` disables the cap and keeps every region.
    """
    if max_fraction is None:
        return list(regions), []
    area = shape[0] * shape[1]
    kept, dropped = [], []
    for region in regions:
        x1, y1, x2, y2 = region.bbox
        too_big = (x2 - x1) * (y2 - y1) > max_fraction * area
        (dropped if region.source in CAPPED_SOURCES and too_big else kept).append(
            region
        )
    return kept, dropped


def padded_box(region, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = region.bbox
    if region.kind not in {"face", "plate", "overlay"} or x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid privacy region")
    if region.kind == "overlay":
        # The banner strip is already exactly the area we mean. Padding it would
        # push the top edge up into road the hood mask says is not bonnet.
        return max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    dx, dy = math.ceil((x2 - x1) * 0.12), math.ceil((y2 - y1) * 0.12)
    return max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy)


def redact(image_bgr, regions, mode="blur"):
    """Strong Gaussian blur with 12% per-side padding; return a new BGR array.

    Area reduction bounds CPU cost for full vehicles; Gaussian smoothing then removes
    remaining character/facial detail. Always sample the original, sort overlaps.
    Pixel identity outside padded boxes applies here, before lossy JPEG encoding.
    """
    _validate(image_bgr)
    if mode != "blur":
        raise ValueError("Only Gaussian blur mode is supported")
    result = image_bgr.copy()
    for box in sorted({padded_box(r, image_bgr.shape) for r in regions}):
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        patch = image_bgr[y1:y2, x1:x2]
        scale = min(1.0, 64 / max(patch.shape[:2]))
        reduced = cv2.resize(
            patch,
            (
                max(1, round(patch.shape[1] * scale)),
                max(1, round(patch.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        sigma = max(8.0, max(reduced.shape[:2]) / 3)
        blurred = cv2.GaussianBlur(
            reduced, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE
        )
        result[y1:y2, x1:x2] = cv2.resize(
            blurred, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR
        )
    return result
