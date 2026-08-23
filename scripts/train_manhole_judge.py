"""Train the manhole-judge classifier (authorized escalation: the heuristic
blend was measured non-separating on real footage 2026-08-20 — a real crack
scored 0.88 while a confirmed manhole scored 0.80, so no threshold works).

Binary CNN on detection crops: "manhole/utility cover" vs "everything else"
(damage, shadows, plain asphalt). Same architecture and crop contract as the
shadow judge (src/detection/shadow_filter.crop_for_judge).

Data design (all from the real scan + synthetics rendered on its road):
- REAL POSITIVES: 10 visually-verified cover sightings in
  scan_20260815-072223_404a (2 held out — the hardest: a shade-darkened
  partial manhole and a distant grate). Heavily replicated with augmentation.
- SYNTHETIC POSITIVES: elliptical covers, ribbed grates, and diamond plates
  rendered onto crack-free road patches cut from the scan frames themselves
  (so camera style, windshield mesh, and JPEG artifacts come free).
- REAL NEGATIVES: every OTHER detection in the scan (cracks, potholes,
  shadows) — the ones the heuristic proposed (score >= 0.35) are replicated
  as hard negatives.
- SYNTHETIC NEGATIVES: ragged blobs / crack polylines / soft shadow bands
  rendered with the SAME pipeline on the same patches, so "rendered" is not a
  positive tell.

Validation printed at the end (decides MANHOLE_JUDGE_THRESHOLD):
- probabilities on the 2 held-out real covers (must flag)
- full-scan sweep: every non-cover detection's probability (flags must be ~0)

Run:  python scripts/train_manhole_judge.py \
          --scan data/scans/scan_20260815-072223_404a
"""

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.detection import manhole_filter
from src.detection.manhole_filter import score_manhole
from src.detection.shadow_filter import crop_for_judge

SEED = 42

# --- experiment levers (set from CLI in main; defaults reproduce the 2026-08-20
# recipe exactly so a plain run is unchanged) ------------------------------
AUG_STRONG = False  # wider photometric/geometric jitter (rust, shade, occlusion)
SYNTH_HARD = False  # grazing-angle, ribbed, mottled, edge-clipped synthetics
BALANCE = False  # cap synthetic positives, replicate every real negative
CROP_MODE = "square"  # "wide" = 160x64 manhole crop (see manhole_filter)


def _crop(image_bgr, bbox):
    """Judge input crop under the active --crop-mode."""
    if CROP_MODE == "wide":
        return manhole_filter.crop_for_manhole_judge(image_bgr, bbox)
    return crop_for_judge(image_bgr, bbox)


# Visually-verified cover sightings, keyed by (frame file, round(x1), round(y1)).
# Labeled 2026-08-20 from the full label pass (434 heuristic candidates viewed).
REAL_POSITIVES = {
    ("f00172.jpg", 616, 1023): "manhole",
    ("f00173.jpg", 2, 1150): "manhole-partial (shade)",
    ("f00342.jpg", 1406, 1060): "manhole-rim (grazing)",
    ("f00401.jpg", 997, 882): "grate",
    ("f00431.jpg", 354, 889): "grate-far",
    ("f00435.jpg", 541, 839): "grate-far",
    ("f00435.jpg", 1473, 1040): "manhole-rim (grazing)",
    ("f00438.jpg", 1098, 900): "grate-far",
    ("f00446.jpg", 1056, 856): "grate",
    ("f00447.jpg", 1097, 950): "grate",
    ("f00462.jpg", 322, 999): "manhole-rusty",
    ("f00466.jpg", 1530, 1039): "cover-hatched",
    ("f00479.jpg", 1344, 880): "grate-far",
    ("f00506.jpg", 1284, 933): "plate",
}
HOLDOUT_REAL = {("f00173.jpg", 2, 1150), ("f00479.jpg", 1344, 880)}
# Active holdout for this run; --folds rotates it so every sighting gets
# scored by a model that never saw it (see main).
HOLDOUT = set(HOLDOUT_REAL)
# One detection box contains BOTH a manhole and real cracking — excluded from
# training and tolerated either way in the sweep.
AMBIGUOUS = {("f00610.jpg", 775, 802)}


def _key(file: str, det: dict) -> tuple:
    return (file, round(float(det["bbox"][0])), round(float(det["bbox"][1])))


# ---------------------------------------------------------------------------
# Synthetic rendering on real road patches
# ---------------------------------------------------------------------------


def _noise_gray(shape, base, rng, spread=8):
    return np.clip(
        np.random.default_rng(rng.randrange(1 << 30)).normal(base, spread, shape),
        0,
        255,
    ).astype(np.uint8)


def _mottle(out, bbox, rng):
    """Blotchy interior texture: rust, worn tread, grit packed into a lid.

    All six sightings the 2026-08-20 judge missed have busy, mottled interiors,
    while the original renderer filled covers almost uniformly — so during
    training "busy interior" only ever appeared on negatives (cracks). This
    puts it on positives too.
    """
    x1, y1, x2, y2 = (int(v) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(out.shape[1], x2), min(out.shape[0], y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return out
    region = out[y1:y2, x1:x2].astype(np.float32)
    h, w = region.shape[:2]
    gen = np.random.default_rng(rng.randrange(1 << 30))
    blobs = gen.normal(0, 1, (max(2, h // 6), max(2, w // 6))).astype(np.float32)
    blobs = cv2.resize(blobs, (w, h), interpolation=cv2.INTER_CUBIC)
    speckle = gen.normal(0, 1, (h, w)).astype(np.float32)
    region += (blobs * rng.uniform(10, 26) + speckle * rng.uniform(3, 9))[..., None]
    if rng.random() < 0.5:  # rust: warm shift (BGR)
        region *= np.array(
            [rng.uniform(0.85, 0.95), 1.0, rng.uniform(1.05, 1.20)], np.float32
        )
    out[y1:y2, x1:x2] = region.clip(0, 255).astype(np.uint8)
    return out


def render_cover(patch: np.ndarray, rng: random.Random):
    """Render a utility cover onto a road patch; returns (image, tight bbox)."""
    out = patch.copy()
    h, w = out.shape[:2]
    bg_mean = float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean())
    dark = int(bg_mean * rng.uniform(0.45, 0.8))
    light = min(255, int(dark * rng.uniform(1.15, 1.45)))
    cx = int(rng.uniform(0.3, 0.7) * w)
    cy = int(rng.uniform(0.35, 0.7) * h)
    if SYNTH_HARD and rng.random() < 0.25:
        # Covers clipped by the frame edge (the missed f00173 sits at x=2).
        cx = int(rng.choice([rng.uniform(0.0, 0.12), rng.uniform(0.88, 1.0)]) * w)
    weights = [0.45, 0.3, 0.25] if SYNTH_HARD else [0.5, 0.35, 0.15]
    kind = rng.choices(["ellipse", "grate", "plate"], weights=weights)[0]

    if kind == "ellipse":
        ax = int(rng.uniform(0.12, 0.35) * w)
        # Grazing-angle covers reach 10:1 on this footage; the original 4:1
        # floor never showed the judge the shape family it misses.
        lo, hi = (0.10, 0.45) if SYNTH_HARD else (0.25, 0.75)
        ay = max(4, int(ax * rng.uniform(lo, hi)))  # perspective squash
        ang = rng.uniform(-10, 10)
        # Half the real sightings are grazing-angle covers: just an elliptical
        # RIM outline, interior nearly asphalt-colored. Render both variants.
        if rng.random() < 0.5:
            interior = int(bg_mean * rng.uniform(0.8, 0.97))
            cv2.ellipse(out, (cx, cy), (ax, ay), ang, 0, 360, (interior,) * 3, -1)
            cv2.ellipse(
                out,
                (cx, cy),
                (ax, ay),
                ang,
                0,
                360,
                (dark, dark, dark),
                rng.randint(1, 3),
            )
        else:
            cv2.ellipse(out, (cx, cy), (ax, ay), ang, 0, 360, (dark, dark, dark), -1)
            cv2.ellipse(
                out, (cx, cy), (ax, ay), ang, 0, 360, (max(0, dark - 18),) * 3, 2
            )
            if rng.random() < 0.8:
                cv2.ellipse(
                    out,
                    (cx, cy),
                    (max(3, ax - ax // 4), max(2, ay - ay // 4)),
                    ang,
                    0,
                    360,
                    (light, light, light),
                    1,
                )
            if rng.random() < 0.6:
                cv2.line(
                    out, (cx - ax + 4, cy), (cx + ax - 4, cy), (light, light, light), 1
                )
        bx1, by1, bx2, by2 = cx - ax, cy - ay, cx + ax, cy + ay
    elif kind == "grate":
        gw = int(rng.uniform(0.15, 0.4) * w)
        glo, ghi = (0.06, 0.30) if SYNTH_HARD else (0.12, 0.35)
        gh = max(4, int(gw * rng.uniform(glo, ghi)))  # wide thin bar
        x1, y1 = cx - gw // 2, cy - gh // 2
        cv2.rectangle(out, (x1, y1), (x1 + gw, y1 + gh), (dark, dark, dark), -1)
        # vertical ribs
        step = max(3, gw // rng.randint(8, 16))
        for x in range(x1 + step // 2, x1 + gw, step):
            cv2.line(out, (x, y1 + 1), (x, y1 + gh - 1), (light, light, light), 1)
        bx1, by1, bx2, by2 = x1, y1, x1 + gw, y1 + gh
    else:  # plate — diamond-textured slab
        pw_ = int(rng.uniform(0.15, 0.35) * w)
        plo, phi = (0.10, 0.40) if SYNTH_HARD else (0.2, 0.5)
        ph_ = max(4, int(pw_ * rng.uniform(plo, phi)))
        x1, y1 = cx - pw_ // 2, cy - ph_ // 2
        cv2.rectangle(out, (x1, y1), (x1 + pw_, y1 + ph_), (dark, dark, dark), -1)
        # Clamp: an edge-clipped plate (--synth-hard) runs past the patch.
        for x in range(max(0, x1 + 3), min(w, x1 + pw_ - 2), 5):
            for y in range(max(0, y1 + 2), min(h, y1 + ph_ - 1), 4):
                out[y, x] = (light, light, light)
        bx1, by1, bx2, by2 = x1, y1, x1 + pw_, y1 + ph_

    if SYNTH_HARD:
        out = _mottle(out, (bx1, by1, bx2, by2), rng)

    blur = rng.choice([3, 3, 5])
    out = cv2.GaussianBlur(out, (blur, blur), 0)
    # bbox jitter like a real detector firing
    jx = int((bx2 - bx1) * rng.uniform(0.0, 0.12))
    jy = int((by2 - by1) * rng.uniform(0.0, 0.12))
    bbox = [bx1 - jx, by1 - jy, bx2 + jx, by2 + jy]
    return out, bbox


def render_damage(patch: np.ndarray, rng: random.Random):
    """Render NOT-cover content with the same pipeline: ragged blob, crack
    polyline, or soft shadow band; returns (image, bbox)."""
    out = patch.copy()
    h, w = out.shape[:2]
    bg_mean = float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean())
    cx = int(rng.uniform(0.3, 0.7) * w)
    cy = int(rng.uniform(0.35, 0.7) * h)
    kinds = ["blob", "crack", "band"]
    weights = [0.4, 0.4, 0.2]
    if SYNTH_HARD:
        # A straight transverse seam is the negative that looks MOST like a
        # grazing-angle cover: same wide-thin dark footprint, no rib pattern.
        # Without it, "wide thin dark thing" alone reads as cover.
        kinds, weights = [*kinds, "seam"], [0.28, 0.28, 0.14, 0.30]
    kind = rng.choices(kinds, weights=weights)[0]

    if kind == "seam":
        dark = int(bg_mean * rng.uniform(0.3, 0.65))
        sw = int(rng.uniform(0.25, 0.6) * w)
        sh = max(2, int(sw * rng.uniform(0.04, 0.16)))
        x1, y1 = cx - sw // 2, cy - sh // 2
        pts = []
        for i in range(rng.randint(5, 9)):
            pts.append([x1 + int(i * sw / 6), y1 + sh // 2 + rng.randint(-sh, sh) // 2])
        cv2.polylines(
            out, [np.array(pts, np.int32)], False, (dark,) * 3, max(1, sh // 2)
        )
        bbox = [x1 - 4, y1 - 4, x1 + sw + 4, y1 + sh + 4]
        out = cv2.GaussianBlur(out, (3, 3), 0)
        return out, bbox

    if kind == "blob":
        dark = int(bg_mean * rng.uniform(0.3, 0.6))
        n = rng.randint(10, 16)
        r_out = rng.uniform(0.08, 0.2) * min(h, w)
        pts = []
        for i in range(n):
            a = i * 2 * np.pi / n
            r = r_out * (1.0 if i % 2 == 0 else rng.uniform(0.35, 0.6))
            pts.append([cx + int(r * np.cos(a)), cy + int(r * np.sin(a) * 0.6)])
        cv2.fillPoly(out, [np.array(pts, np.int32)], (dark, dark, dark))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        bbox = [min(xs), min(ys), max(xs), max(ys)]
    elif kind == "crack":
        dark = int(bg_mean * rng.uniform(0.25, 0.5))
        pts = [[cx, cy]]
        for _ in range(rng.randint(3, 6)):
            pts.append(
                [
                    pts[-1][0] + rng.randint(-30, 40),
                    pts[-1][1] + rng.randint(15, 45),
                ]
            )
        cv2.polylines(
            out, [np.array(pts, np.int32)], False, (dark, dark, dark), rng.randint(2, 4)
        )
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        bbox = [min(xs) - 8, min(ys) - 8, max(xs) + 8, max(ys) + 8]
    else:  # band — soft shadow
        mask = np.zeros((h, w), np.float32)
        ang = rng.uniform(0, np.pi)
        dx, dy = np.cos(ang), np.sin(ang)
        p1 = (int(cx - dx * 2 * w), int(cy - dy * 2 * h))
        p2 = (int(cx + dx * 2 * w), int(cy + dy * 2 * h))
        width = max(6, int(rng.uniform(0.1, 0.3) * min(h, w)))
        cv2.line(mask, p1, p2, 1.0, width)
        k = max(5, int(0.15 * min(h, w))) | 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        factor = rng.uniform(0.6, 0.85)
        out = (
            (out.astype(np.float32) * (1 - (1 - factor) * mask[..., None]))
            .clip(0, 255)
            .astype(np.uint8)
        )
        s = int(rng.uniform(0.25, 0.5) * min(h, w))
        bbox = [cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2]

    blur = rng.choice([3, 3, 5])
    out = cv2.GaussianBlur(out, (blur, blur), 0)
    return out, bbox


def _boxes_overlap(box, others, margin=20):
    x1, y1, x2, y2 = box
    for o in others:
        ox1, oy1, ox2, oy2 = o
        if (
            x1 < ox2 + margin
            and ox1 < x2 + margin
            and y1 < oy2 + margin
            and oy1 < y2 + margin
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Model (same tiny CNN as the shadow judge)
# ---------------------------------------------------------------------------


class ManholeJudge(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.head(self.features(x))


def _to_tensor(crops):
    arr = np.stack(crops).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2)


def _augment(crop, rng):
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.3:
        crop = crop[::-1, :]
    if AUG_STRONG:
        return _augment_strong(np.ascontiguousarray(crop), rng)
    if rng.random() < 0.7:
        crop = (
            (crop.astype(np.float32) * rng.uniform(0.8, 1.2))
            .clip(0, 255)
            .astype(np.uint8)
        )
    return np.ascontiguousarray(crop)


def _augment_strong(crop, rng):
    """Wider jitter aimed at the measured miss modes.

    The 2026-08-20 judge missed a rusty cover (0.64), a steel plate (0.38) and
    a shade-darkened partial (0.37). Brightness x0.8-1.2 cannot reach any of
    them, so this widens the photometric range well past shade, adds a colour
    cast (rust is warm, wet asphalt cool), an illumination ramp across the crop
    (partial shade), small rotation/scale, and cutout standing in for a cover
    clipped by the frame edge — the missed f00173 sighting sits at x=2.
    """
    h, w = crop.shape[:2]
    out = crop.astype(np.float32)
    out *= rng.uniform(0.45, 1.35)
    out *= np.array(
        [rng.uniform(0.85, 1.10), rng.uniform(0.90, 1.05), rng.uniform(0.90, 1.30)],
        np.float32,
    )  # BGR
    if rng.random() < 0.5:
        lo, hi = rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)
        if rng.random() < 0.5:
            ramp = np.linspace(lo, hi, w, dtype=np.float32)[None, :, None]
        else:
            ramp = np.linspace(lo, hi, h, dtype=np.float32)[:, None, None]
        out *= ramp
    out = out.clip(0, 255).astype(np.uint8)

    if rng.random() < 0.6:
        mat = cv2.getRotationMatrix2D(
            (w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(0.88, 1.12)
        )
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT)

    if rng.random() < 0.35:
        cw = max(2, int(w * rng.uniform(0.15, 0.35)))
        ch = max(2, int(h * rng.uniform(0.15, 0.35)))
        cx, cy = rng.randrange(max(1, w - cw)), rng.randrange(max(1, h - ch))
        patch = out[cy : cy + ch, cx : cx + cw]
        out[cy : cy + ch, cx : cx + cw] = patch.mean(axis=(0, 1)).astype(np.uint8)

    if rng.random() < 0.4:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
            0, rng.uniform(2, 7), out.shape
        )
        out = (out.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------------------


def load_scan(scan_dir: Path):
    frames = [
        json.loads(line)
        for line in (scan_dir / "detections.jsonl").open(encoding="utf-8")
    ]
    return frames


def build_dataset(scan_dir: Path, frames, rng):
    pos, neg = [], []
    frames_dir = scan_dir / "frames"

    # Hard-negative mining below calls score_manhole, which prefers an already
    # installed judge over the heuristic. That makes a retrain depend on the
    # model it is meant to replace: measured 2026-08-23, retraining with the
    # shipped judge in place picked a different negative set and produced 6
    # damage false positives. Force the heuristic proposer the docstring
    # describes, then restore whatever was cached.
    saved_cache = list(manhole_filter._judge_cache)
    manhole_filter._judge_cache[:] = [None]
    try:
        _build_real_and_synthetic(scan_dir, frames, rng, pos, neg, frames_dir)
    finally:
        manhole_filter._judge_cache[:] = saved_cache
    return pos, neg


def _build_real_and_synthetic(scan_dir, frames, rng, pos, neg, frames_dir):
    # --- real crops --------------------------------------------------------
    for fr in frames:
        if not fr["detections"]:
            continue
        img = cv2.imread(str(frames_dir / fr["file"]))
        if img is None:
            continue
        for det in fr["detections"]:
            k = _key(fr["file"], det)
            if k in AMBIGUOUS or k in HOLDOUT:
                continue
            crop = _crop(img, det["bbox"])
            if crop is None:
                continue
            if k in REAL_POSITIVES:
                for _ in range(40):
                    pos.append(_augment(crop, rng))
            else:
                neg.append(crop)
                # Real cracks are the class actually confused with a grazing
                # cover, so --balance replicates every one of them, not just
                # the heuristic-proposed subset.
                for _ in range(2 if BALANCE else 0):
                    neg.append(_augment(crop, rng))
                # hard negatives: the heuristic proposed them as cover-like
                if score_manhole(img, det)["score"] >= 0.35:
                    for _ in range(2):
                        neg.append(_augment(crop, rng))

    # --- road patches for synthetics ---------------------------------------
    patches = []
    for fr in frames[::7]:
        img = cv2.imread(str(frames_dir / fr["file"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        det_boxes = [d["bbox"] for d in fr["detections"]]
        for _ in range(3):
            s = rng.randint(180, 380)
            x = rng.randint(int(0.1 * w), int(0.9 * w) - s)
            y = rng.randint(int(0.42 * h), min(int(0.82 * h), h - s - 1))
            if not _boxes_overlap((x, y, x + s, y + s), det_boxes):
                patches.append(img[y : y + s, x : x + s].copy())
    print(f"road patches: {len(patches)}")

    # --- synthetics ---------------------------------------------------------
    n_syn_pos = 600 if BALANCE else max(600, len(neg))
    while len(pos) < 40 * 8 + n_syn_pos and patches:
        patch = rng.choice(patches)
        rendered, bbox = render_cover(patch, rng)
        crop = _crop(rendered, bbox)
        if crop is not None:
            pos.append(crop)
    n_syn_neg = n_syn_pos // 2
    added = 0
    while added < n_syn_neg and patches:
        patch = rng.choice(patches)
        rendered, bbox = render_damage(patch, rng)
        crop = _crop(rendered, bbox)
        if crop is not None:
            neg.append(crop)
            added += 1
    # plain-road negatives: a detector box on nothing at all
    added = 0
    while added < 200 and patches:
        patch = rng.choice(patches)
        h, w = patch.shape[:2]
        bw, bh = rng.uniform(0.3, 0.6) * w, rng.uniform(0.3, 0.6) * h
        x1, y1 = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
        crop = _crop(patch, [x1, y1, x1 + bw, y1 + bh])
        if crop is not None:
            neg.append(crop)
            added += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scan",
        type=Path,
        default=project_root / "data" / "scans" / "scan_20260815-072223_404a",
    )
    ap.add_argument(
        "--out", type=Path, default=project_root / "models" / "manhole_judge.pt"
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--aug-strong", action="store_true")
    ap.add_argument("--synth-hard", action="store_true")
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--crop-mode", choices=("square", "wide"), default="square")
    ap.add_argument("--folds", type=int, default=0, help="k-fold holdout rotation")
    ap.add_argument("--fold", type=int, default=0, help="which fold to hold out")
    args = ap.parse_args()

    global AUG_STRONG, SYNTH_HARD, BALANCE, CROP_MODE, HOLDOUT
    AUG_STRONG = args.aug_strong
    SYNTH_HARD = args.synth_hard
    BALANCE = args.balance
    CROP_MODE = args.crop_mode
    manhole_filter.MANHOLE_JUDGE_CROP = args.crop_mode
    if args.folds > 0:
        # Rotate the holdout so every sighting is eventually scored by a model
        # that never saw it — the only honest read on 12-of-14-in-training.
        keys = sorted(REAL_POSITIVES)
        HOLDOUT = {k for i, k in enumerate(keys) if i % args.folds == args.fold}
    print(
        f"levers: aug_strong={AUG_STRONG} synth_hard={SYNTH_HARD} "
        f"balance={BALANCE} crop={CROP_MODE} holdout={len(HOLDOUT)}"
    )

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    frames = load_scan(args.scan)
    pos, neg = build_dataset(args.scan, frames, rng)
    print(f"dataset: {len(pos)} positives, {len(neg)} negatives")

    crops = pos + neg
    labels = [1.0] * len(pos) + [0.0] * len(neg)
    idx = list(range(len(crops)))
    rng.shuffle(idx)
    n_val = max(1, len(idx) // 10)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    model = ManholeJudge()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.3)
    lossf = nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(tr_idx)
        losses = []
        for i in range(0, len(tr_idx), 64):
            batch = tr_idx[i : i + 64]
            xb = _to_tensor([_augment(crops[j], rng) for j in batch])
            yb = torch.tensor([labels[j] for j in batch]).unsqueeze(1)
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            xv = _to_tensor([crops[j] for j in val_idx])
            yv = np.array([labels[j] for j in val_idx])
            pv = torch.sigmoid(model(xv)).numpy().ravel()
        acc = float(((pv >= 0.5) == (yv >= 0.5)).mean())
        print(f"epoch {epoch + 1}: loss={np.mean(losses):.4f} val_acc={acc:.3f}")

    scripted = torch.jit.script(model)
    scripted.save(str(args.out))
    print(f"\nsaved {args.out}")

    # --- validation THROUGH THE DEPLOYED PATH (score_manhole: physical gates
    # + this CNN) — the number that decides MANHOLE_JUDGE_THRESHOLD ----------
    # Grade the judge we just saved, not whatever sits at the default path —
    # experiment runs write to --out and would otherwise validate the old model.
    manhole_filter.MANHOLE_JUDGE_PATH = args.out
    manhole_filter._judge_cache.clear()  # pick up the freshly saved judge
    frames_dir = args.scan / "frames"

    print("\nReal cover sightings via score_manhole (H = held out of training):")
    sweep_scores = []
    offenders = []
    for fr in frames:
        if not fr["detections"]:
            continue
        img = cv2.imread(str(frames_dir / fr["file"]))
        if img is None:
            continue
        for det in fr["detections"]:
            k = _key(fr["file"], det)
            r = manhole_filter.score_manhole(img, det)
            s = r["score"]
            gated = "flag_threshold" not in r  # a pre-gate zeroed it
            if k in REAL_POSITIVES:
                tag = "H" if k in HOLDOUT else " "
                note = f" [GATED: {r['signals'].get('reason', '')}]" if gated else ""
                print(f"  [{tag}] {k[0]} {REAL_POSITIVES[k]}: score={s:.3f}{note}")
            elif k in AMBIGUOUS:
                print(f"  [A] {k[0]} ambiguous (manhole+crack box): score={s:.3f}")
            else:
                sweep_scores.append(s if not gated else 0.0)
                if not gated and s >= 0.5:
                    offenders.append((s, k, det["class_name"]))

    sweep = np.array(sweep_scores)
    print(
        f"\nFull-scan sweep via score_manhole over non-cover detections, n={len(sweep)}:"
    )
    for thr in (0.5, 0.7, 0.9, 0.95):
        print(f"  score>={thr:.2f}: {int((sweep >= thr).sum())} would flag")
    if offenders:
        print("  offenders (score>=0.5):")
        for s, k, cls in sorted(offenders, reverse=True)[:15]:
            print(f"    score={s:.3f} {k} {cls}")


if __name__ == "__main__":
    main()
