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

from src.detection.manhole_filter import score_manhole
from src.detection.shadow_filter import crop_for_judge

SEED = 42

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


def render_cover(patch: np.ndarray, rng: random.Random):
    """Render a utility cover onto a road patch; returns (image, tight bbox)."""
    out = patch.copy()
    h, w = out.shape[:2]
    bg_mean = float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean())
    dark = int(bg_mean * rng.uniform(0.45, 0.8))
    light = min(255, int(dark * rng.uniform(1.15, 1.45)))
    cx = int(rng.uniform(0.3, 0.7) * w)
    cy = int(rng.uniform(0.35, 0.7) * h)
    kind = rng.choices(["ellipse", "grate", "plate"], weights=[0.5, 0.35, 0.15])[0]

    if kind == "ellipse":
        ax = int(rng.uniform(0.12, 0.35) * w)
        ay = max(6, int(ax * rng.uniform(0.25, 0.75)))  # perspective squash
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
        gh = max(5, int(gw * rng.uniform(0.12, 0.35)))  # wide thin bar
        x1, y1 = cx - gw // 2, cy - gh // 2
        cv2.rectangle(out, (x1, y1), (x1 + gw, y1 + gh), (dark, dark, dark), -1)
        # vertical ribs
        step = max(3, gw // rng.randint(8, 16))
        for x in range(x1 + step // 2, x1 + gw, step):
            cv2.line(out, (x, y1 + 1), (x, y1 + gh - 1), (light, light, light), 1)
        bx1, by1, bx2, by2 = x1, y1, x1 + gw, y1 + gh
    else:  # plate — diamond-textured slab
        pw_ = int(rng.uniform(0.15, 0.35) * w)
        ph_ = max(6, int(pw_ * rng.uniform(0.2, 0.5)))
        x1, y1 = cx - pw_ // 2, cy - ph_ // 2
        cv2.rectangle(out, (x1, y1), (x1 + pw_, y1 + ph_), (dark, dark, dark), -1)
        for x in range(x1 + 3, x1 + pw_ - 2, 5):
            for y in range(y1 + 2, y1 + ph_ - 1, 4):
                out[y, x] = (light, light, light)
        bx1, by1, bx2, by2 = x1, y1, x1 + pw_, y1 + ph_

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
    kind = rng.choices(["blob", "crack", "band"], weights=[0.4, 0.4, 0.2])[0]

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
    if rng.random() < 0.7:
        crop = (
            (crop.astype(np.float32) * rng.uniform(0.8, 1.2))
            .clip(0, 255)
            .astype(np.uint8)
        )
    return np.ascontiguousarray(crop)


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

    # --- real crops --------------------------------------------------------
    for fr in frames:
        if not fr["detections"]:
            continue
        img = cv2.imread(str(frames_dir / fr["file"]))
        if img is None:
            continue
        for det in fr["detections"]:
            k = _key(fr["file"], det)
            if k in AMBIGUOUS or k in HOLDOUT_REAL:
                continue
            crop = crop_for_judge(img, det["bbox"])
            if crop is None:
                continue
            if k in REAL_POSITIVES:
                for _ in range(40):
                    pos.append(_augment(crop, rng))
            else:
                neg.append(crop)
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
    n_syn_pos = max(600, len(neg))
    while len(pos) < 40 * 8 + n_syn_pos and patches:
        patch = rng.choice(patches)
        rendered, bbox = render_cover(patch, rng)
        crop = crop_for_judge(rendered, bbox)
        if crop is not None:
            pos.append(crop)
    n_syn_neg = n_syn_pos // 2
    added = 0
    while added < n_syn_neg and patches:
        patch = rng.choice(patches)
        rendered, bbox = render_damage(patch, rng)
        crop = crop_for_judge(rendered, bbox)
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
        crop = crop_for_judge(patch, [x1, y1, x1 + bw, y1 + bh])
        if crop is not None:
            neg.append(crop)
            added += 1

    return pos, neg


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
    args = ap.parse_args()

    rng = random.Random(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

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
    from src.detection import manhole_filter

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
                tag = "H" if k in HOLDOUT_REAL else " "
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
