"""Hood auto-calibration — find the hood/dash region from real frames.

The road model classifies the hood and dash area as "road" (bake-off finding,
2026-08-17), so road gating alone can't kill car-body and windshield false
positives. This module finds the hood line directly from the footage.

Method: persistent horizontal edges. The hood's upper contour is a fixed,
high-contrast, near-horizontal curve present at the same pixels in every frame,
while scenery edges move between frames. Plain temporal luma variance does NOT
work here — measured on the real M95 clips 2026-08-17: the glossy white hood
reflects moving sky/scenery (luma std 20+), yet its outline never moves.
Per-frame horizontal-edge maps are averaged into a persistence score; the
topmost persistent edge per column in the lower image is the hood line.

Locked decision (HANDOFF-dashcam.md section 2): the hood mask is AUTO-CALIBRATED
per clip, never fixed — Mohamad may nudge, move, or swap the camera (the real
clips show exactly that between Aug 15 and Aug 16). A "clip" here is any set of
same-resolution frames from one mounted camera: video-sampled frames or the
batch of images uploaded to the app. Guards below make wrong batches (parked
scenes, unrelated phone photos) yield "no hood" instead of a false mask.
"""

import cv2
import numpy as np

# Minimum frames for a meaningful persistence estimate.
MIN_FRAMES = 5

# Per-frame horizontal-edge detection: |Gy| above this percentile of the frame's
# |Gy| values AND dominating |Gx| — keeps near-horizontal contours only, so
# lane paint (steep in image space) can't masquerade as a hood line.
EDGE_PERCENTILE = 85
HORIZONTAL_DOMINANCE = 1.5

# A pixel is a persistent edge when it is an edge in this fraction of frames.
PERSISTENCE_THRESHOLD = 0.8

# The hood line is searched in the bottom half of the frame only.
SEARCH_TOP_FRACTION = 0.5

# The hood line must exist across most columns.
MIN_COLUMN_SUPPORT = 0.50

# Sanity cap: hood never eats more than this fraction of frame height.
MAX_HOOD_HEIGHT_FRACTION = 0.45

# Static-scene guard: in a driving clip almost nothing above the hood line is
# persistent (measured 0.002-0.005 on the 7 real clips); a parked scene is
# persistent everywhere. Above this fraction the batch is untrustworthy.
STATIC_SCENE_MAX_PERSISTENCE = 0.02

# The mask is raised slightly above the detected line to catch the reflection
# fringe that hugs the hood edge.
HOOD_MARGIN_FRACTION = 0.02

# Per-column outlier rejection: the hood contour is smooth, so a column whose
# detected top deviates from the median line by more than this fraction of
# frame height is an artifact (pole spike, washed-out reflection notch) and is
# re-interpolated from its neighbors. Measured on the real clips 2026-08-17.
MAX_LINE_DEVIATION_FRACTION = 0.10

# Analysis resolution (width); full-res edge maps add nothing but time.
_WORK_WIDTH = 480


def estimate_hood_mask(frames: list[np.ndarray]) -> np.ndarray | None:
    """Estimate the hood/dash mask from same-shape BGR (or gray) frames.

    Returns a binary uint8 mask (0/255) at frame resolution, or None when no
    trustworthy hood line exists (too few frames, static scene, no wide
    persistent contour in the lower image). Callers treat None as "no hood".
    """
    if len(frames) < MIN_FRAMES:
        return None
    shape = frames[0].shape[:2]
    if any(f.shape[:2] != shape for f in frames):
        return None

    h, w = shape
    scale = _WORK_WIDTH / w
    wh, ww = max(1, int(h * scale)), _WORK_WIDTH

    edge_maps = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        small = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
        gy = np.abs(cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3))
        gx = np.abs(cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3))
        threshold = np.percentile(gy, EDGE_PERCENTILE)
        edge_maps.append(
            ((gy > threshold) & (gy > HORIZONTAL_DOMINANCE * gx)).astype(np.float32)
        )

    persistence = np.mean(edge_maps, axis=0)
    persistent = persistence >= PERSISTENCE_THRESHOLD

    search_top = int(SEARCH_TOP_FRACTION * wh)
    region = persistent[search_top:, :]
    has_edge = region.any(axis=0)
    if has_edge.mean() < MIN_COLUMN_SUPPORT:
        return None

    tops = np.argmax(region, axis=0).astype(np.float32) + search_top
    columns = np.arange(ww)

    # Reject per-column outliers against the median line (spikes from poles or
    # wires, notches where a bright reflection washes out the hood contour),
    # then interpolate the gaps from surviving neighbors.
    median_top = float(np.median(tops[has_edge]))
    inlier = has_edge & (np.abs(tops - median_top) <= MAX_LINE_DEVIATION_FRACTION * wh)
    if inlier.mean() < MIN_COLUMN_SUPPORT:
        return None
    line = np.interp(columns, columns[inlier], tops[inlier]).astype(np.float32)
    line = cv2.medianBlur(line[None], 5)[0]

    # Sanity cap on hood height.
    line = np.maximum(line, (1.0 - MAX_HOOD_HEIGHT_FRACTION) * wh)

    # Static-scene guard: scenery above the hood must actually move.
    above_rows = int(line.min())
    if above_rows > 0 and float(persistent[:above_rows, :].mean()) > (
        STATIC_SCENE_MAX_PERSISTENCE
    ):
        return None

    line = np.maximum(line - HOOD_MARGIN_FRACTION * wh, 0)

    ys = np.arange(wh, dtype=np.float32)[:, None]
    small_mask = (ys >= line[None, :]).astype(np.uint8) * 255
    return cv2.resize(small_mask, (w, h), interpolation=cv2.INTER_NEAREST)


def sample_clip_frames(video_path: str, n_frames: int = 25) -> list[np.ndarray]:
    """Sample n frames evenly across a video clip for hood calibration.

    Returns fewer frames (possibly zero) when the clip is short or unreadable —
    estimate_hood_mask() then fails open via its MIN_FRAMES guard.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    try:
        if total > 0:
            indices = np.linspace(0, total - 1, n_frames).astype(int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok:
                    frames.append(frame)
        else:
            # Some containers report no frame count — read sequentially.
            while len(frames) < n_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
    finally:
        cap.release()
    return frames


def hood_mask_for_batch(images: list[np.ndarray]) -> np.ndarray | None:
    """Hood mask for a batch of uploaded images, or None.

    Only same-resolution batches can come from one mounted camera; anything
    else is not a clip and gets no hood mask.
    """
    if len(images) < MIN_FRAMES:
        return None
    shape = images[0].shape[:2]
    if any(img.shape[:2] != shape for img in images):
        return None
    return estimate_hood_mask(images)
