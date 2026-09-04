"""The four pipeline stages, rendered from a real frame of the bundled drive.

This is the answer to the only question both audiences actually ask — *did a
person do this or did the machine* — so it is rendered from the same functions
the detector runs, not from pictures baked at build time. The frame and its
detections come straight out of ``results.json``; nothing here re-runs YOLO.

One ONNX forward pass (the road segmenter) is the whole cost, and it is cached
per frame per process.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from app.ui import ACCENT, GROUND
from src.detection.clustering import cluster_detections
from src.detection.hood_calibration import estimate_hood_mask
from src.detection.model import _draw_clusters, _draw_detections
from src.detection.road_gating import compute_road_mask
from src.detection.taxonomy import scale_detections

# What each stage is called on screen, and the one line that says what it did.
# The labels avoid "before / after": everywhere else on the internet that pair
# means before and after *repair*, which would claim this software fixes roads.
STAGE_LABELS = [
    ("The frame", "One video frame, sampled every 5 m along the drive."),
    ("The road surface", "Pavement only — sky, verge and the car's own bonnet out."),
    ("What the model flagged", "Each candidate the ensemble found, on the road only."),
    ("Grouped into defects", "Overlapping sightings merged into one defect each."),
]

# The mask is drawn as the road kept in colour and everything else dimmed to
# the page ground, which reads as "this is the part we look at" without needing
# a legend. A flat binary mask would just look like a second photo.
_MASK_DIM = 0.18


def _hex_to_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def _mask_overlay(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Road kept, everything else dimmed toward the page ground."""
    if mask is None:
        return image.copy()

    binary = (mask > 0).astype(np.float32)
    if binary.shape[:2] != image.shape[:2]:
        binary = cv2.resize(
            binary, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    # The segmenter runs at 512 px and the frame is 2560 wide, so the upscaled
    # boundary is a five-pixel staircase. Blur-then-threshold straightens it for
    # the picture only -- `road_gating` keeps using the raw mask, so nothing
    # about which detections survive changes here.
    binary = (cv2.GaussianBlur(binary, (0, 0), sigmaX=6) > 0.5).astype(np.float32)

    ground = np.full_like(image, _hex_to_bgr(GROUND), dtype=np.uint8)
    dimmed = cv2.addWeighted(image, _MASK_DIM, ground, 1.0 - _MASK_DIM, 0.0)
    keep = binary[:, :, None]
    blended = image.astype(np.float32) * keep + dimmed.astype(np.float32) * (1 - keep)

    out = blended.astype(np.uint8)
    # A thin accent edge on the mask boundary so the reader can see where the
    # decision was made, not just that something got darker.
    edges = cv2.Canny((binary * 255).astype(np.uint8), 50, 150)
    out[edges > 0] = _hex_to_bgr(ACCENT)
    return out


@st.cache_data(show_spinner=False, max_entries=2)
def hood_mask_for(frame_paths: tuple[str, ...]) -> np.ndarray | None:
    """The static bonnet, estimated the way the video pipeline estimates it.

    `road_gating.gate_detections` subtracts this from the road mask *after*
    hole-filling, because the segmenter reliably calls the car's own bonnet
    pavement — it is grey, it is in every frame, and it is the right texture.
    Stage 2 has to subtract it too or the strip would show the bonnet lit up as
    road while claiming the opposite.

    `estimate_hood_mask` wants several same-shape frames to find what does not
    move. It is designed for one clip, and this passes the whole shipped set:
    the camera and the car do not change between clips of one drive, so the
    bonnet sits in the same place in all of them.
    """
    frames = [img for p in frame_paths if (img := cv2.imread(p)) is not None]
    if not frames:
        return None
    shape = frames[0].shape[:2]
    frames = [f for f in frames if f.shape[:2] == shape]
    return estimate_hood_mask(frames)


def shipped_road_mask(frame_path: str, shape: tuple[int, int]) -> np.ndarray | None:
    """The frame's road mask if it was pre-computed and committed, else None.

    The bundled demo ships one PNG per frame next to `frames/`, written by
    `scripts/precompute_demo_masks.py` and gated by its `--verify` mode, which
    re-segments every frame and compares sha256. So this is not an
    approximation of the segmenter's output — it IS the segmenter's output,
    read off disk.

    It exists for one reason: running the segmenter live made the six-page demo
    walk peak at 902 MB and pulled onnxruntime into a path that needs no model
    at all. Reading the mask instead keeps that path free of every ML runtime,
    which is what makes the app fit a small container. A scan the user made
    themselves has no committed masks, gets None, and is segmented live exactly
    as before.
    """
    p = Path(frame_path)
    candidate = p.parent.parent / "road_masks" / f"{p.stem}.png"
    if not candidate.is_file():
        return None
    mask = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape[:2] != shape:
        # A mask that does not fit the frame is worse than no mask — it would
        # dim the wrong half of the picture on the page that explains how the
        # road is found. Fall through to the live segmenter.
        return None
    return mask


@st.cache_data(show_spinner=False, max_entries=8)
def render_stages(
    frame_path: str, detections: tuple, hood: np.ndarray | None = None
) -> list[np.ndarray]:
    """The four stage images for one frame, in order.

    ``detections`` is passed as a tuple of JSON strings rather than a list of
    dicts because ``st.cache_data`` hashes its arguments and dicts are not
    hashable. The caller round-trips them; this keeps the cache key honest
    instead of silently returning a stale frame's boxes.
    """
    image = cv2.imread(frame_path)
    if image is None:
        raise FileNotFoundError(frame_path)

    # The bundled drive ships its frames re-encoded small enough to commit,
    # while results.json keeps the boxes in the resolution the detector ran at.
    # Unscaled, every demo box was drawn below the bottom edge and the two
    # detection stages came back pixel-identical to the raw frame.
    source_size = detection_frame_size(str(Path(frame_path).parent.parent))
    display_size = image.shape[1::-1]
    source_dets = [json.loads(d) for d in detections]
    dets = scale_detections(source_dets, source_size, display_size)

    # Grouped at detection resolution, then scaled -- not regrouped at display
    # resolution. `cluster_detections` joins on a threshold measured in pixels
    # (50 px between centroids), so shrinking the boxes first shrinks the gaps
    # between them and merges regions the detector kept apart. Measured on the
    # bundled drive: f00447 is two regions in the real run and came back as one.
    clusters = scale_detections(
        cluster_detections(source_dets), source_size, display_size
    )

    mask = shipped_road_mask(frame_path, image.shape[:2])
    if mask is None:
        try:
            mask = compute_road_mask(image)
        except (OSError, RuntimeError, ValueError):
            # The road segmenter is an optional ONNX weight. If it is missing the
            # strip still tells the story with three real stages rather than
            # failing the page; the caption says so.
            mask = None

    # Same order the detector uses: road mask first, bonnet subtracted after.
    if mask is not None and hood is not None and hood.shape[:2] == mask.shape[:2]:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(hood))

    return [
        image.copy(),
        _mask_overlay(image, mask),
        _draw_detections(image.copy(), dets),
        _draw_clusters(image.copy(), dets, clusters),
    ]


@st.cache_data(show_spinner=False, max_entries=4)
def detection_frame_size(active_scan: str) -> tuple[int, int] | None:
    """The pixel space this scan's boxes were measured in, or None.

    None means the scan's frames ARE at detection resolution, which is what the
    pipeline writes for every real scan; only the committed demo bundle carries
    downscaled frames and therefore has to record the difference.
    """
    results = Path(active_scan) / "results.json"
    if not results.exists():
        return None
    size = json.loads(results.read_text(encoding="utf-8")).get("detection_frame_size")
    return (int(size[0]), int(size[1])) if size else None


def frames_dir_for(active_scan: str) -> Path:
    return Path(active_scan) / "frames"


def annotated_dir_for(active_scan: str) -> Path:
    return Path(active_scan) / "annotated"


def shipped_frames(active_scan: str | None) -> set[str]:
    """Frames that exist as BOTH a raw frame and an annotated render.

    Only these can drive the four-stage strip, so only these are addressable by
    `?defect=N`. On the bundled drive that is 20 of the 693 sampled frames: the
    scan ships a picture for the top-priority finds and data for the rest.

    One definition, because two would drift. The Defects page uses it to decide
    what the filmstrip can show, and the Route map uses the same answer to
    decide which popups may offer a link at all -- a popup promising to open a
    defect whose frame was never rendered is a broken link with a friendly
    label on it.
    """
    if not active_scan:
        return set()
    frames = frames_dir_for(active_scan)
    annotated = annotated_dir_for(active_scan)
    if not frames.is_dir() or not annotated.is_dir():
        return set()
    return {p.name for p in annotated.glob("*.jpg")} & {
        p.name for p in frames.glob("*.jpg")
    }
