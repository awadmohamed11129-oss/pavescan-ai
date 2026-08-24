"""Train the shadow-judge classifier (fallback authorized when heuristics
underperform — they did: no threshold hits >=70% GT recall with 0 eval flags).

Binary CNN on detection crops: "cast shadow" vs "real damage".

Data design (methodology matters — the zero-loss verification must stay pure):
- NEGATIVES: V3 detection crops from the crack-seg TRAIN split (cached by
  dump_shadow_eval_cache.py). The TEST split (= the old-vs-new eval set) is
  never trained on — it remains the zero-loss verification set.
- NEGATIVES (fear #2): crack detections with a synthetic shadow rendered OVER
  them, labeled NOT-shadow — damage inside a shadow must never be flagged.
- POSITIVES: the graded real shadow FPs (4 of 6; 2 held out) + synthetic cast
  shadows (soft bands / wire pairs / car-blob shapes) rendered over crack-free
  road patches from BOTH the dashcam frames and crack-seg train images, so the
  model learns shadow structure, not camera style.

Outputs models/shadow_judge.pt (TorchScript, ~100KB) + validation numbers:
held-out real positives, all-6 GT, and the untouched 659-det eval test cache.

Run:  python scripts/train_shadow_judge.py --train-cache TRAIN.json \
          --eval-cache EVAL.json --gt-dir dashcam-samples/shadow-fp-2026-08-17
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

from src.detection.judge_net import JudgeNet
from src.detection.shadow_filter import crop_for_judge

SEED = 42
HOLDOUT_REAL = {"A_37_5", "A_38_5"}  # hardest two (lowest heuristic scores)


# ---------------------------------------------------------------------------
# Synthetic shadow rendering
# ---------------------------------------------------------------------------


def render_shadow(patch: np.ndarray, rng: random.Random) -> np.ndarray:
    """Render a cast shadow onto a road patch: soft band, wire pair, or blob."""
    h, w = patch.shape[:2]
    mask = np.zeros((h, w), np.float32)
    kind = rng.choices(["band", "wires", "blob"], weights=[0.6, 0.2, 0.2])[0]

    if kind in ("band", "wires"):
        ang = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
        dx, dy = np.cos(ang), np.sin(ang)
        p1 = (int(cx - dx * 2 * w), int(cy - dy * 2 * h))
        p2 = (int(cx + dx * 2 * w), int(cy + dy * 2 * h))
        width = max(4, int(rng.uniform(0.10, 0.45) * min(h, w)))
        cv2.line(mask, p1, p2, 1.0, width)
        if kind == "wires":
            off = int(width * rng.uniform(1.5, 3.0))
            q1 = (p1[0] + int(-dy * off), p1[1] + int(dx * off))
            q2 = (p2[0] + int(-dy * off), p2[1] + int(dx * off))
            cv2.line(mask, q1, q2, 1.0, max(3, width // 2))
    else:  # blob — car/pole-head shadow
        ax = int(rng.uniform(0.2, 0.5) * w)
        ay = int(rng.uniform(0.15, 0.4) * h)
        cx, cy = int(rng.uniform(0.3, 0.7) * w), int(rng.uniform(0.3, 0.7) * h)
        cv2.ellipse(mask, (cx, cy), (ax, ay), rng.uniform(0, 180), 0, 360, 1.0, -1)

    blur = max(3, int(rng.uniform(0.05, 0.30) * min(h, w))) | 1
    mask = cv2.GaussianBlur(mask, (blur, blur), 0)
    factor = rng.uniform(0.55, 0.85)  # moderate dimming — shadows aren't voids
    scale = 1.0 - (1.0 - factor) * mask
    out = (patch.astype(np.float32) * scale[..., None]).clip(0, 255).astype(np.uint8)
    return out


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
# Model
# ---------------------------------------------------------------------------


class ShadowJudge(JudgeNet):
    """The shared judge CNN. Architecture lives in src/detection/judge_net.py.

    It used to be defined here, verbatim in both trainers. Now that the app
    loads a state_dict instead of a TorchScript archive, the keys this script
    saves must match what the app rebuilds — so there is exactly one
    definition and this is an alias for the name the script already used.
    """


def _to_tensor(crops):
    arr = np.stack(crops).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2)


def _augment(crop, rng):
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.5:
        crop = crop[::-1, :]
    if rng.random() < 0.7:
        crop = (
            (crop.astype(np.float32) * rng.uniform(0.8, 1.2))
            .clip(0, 255)
            .astype(np.uint8)
        )
    return np.ascontiguousarray(crop)


# ---------------------------------------------------------------------------


def build_dataset(train_cache, gt_dir, dashcam_frames, rng):
    pos, neg = [], []

    records = json.loads(Path(train_cache).read_text())["detections"]
    by_image = {}
    for r in records:
        by_image.setdefault(r["image"], []).append(r)

    # Negatives: real damage detection crops (train split only)
    for image_path, recs in by_image.items():
        img = cv2.imread(image_path)
        if img is None:
            continue
        for r in recs:
            crop = crop_for_judge(img, r["bbox"])
            if crop is not None:
                neg.append(crop)
                # Fear-#2 negatives: the same damage under a rendered shadow
                if rng.random() < 0.4:
                    h, w = img.shape[:2]
                    shadowed = render_shadow(img, rng)
                    c2 = crop_for_judge(shadowed, r["bbox"])
                    if c2 is not None:
                        neg.append(c2)

    # Positive backgrounds: crack-free patches (no cached det nearby) from the
    # train-split images + dashcam road regions.
    bgs = []
    for image_path, recs in list(by_image.items()):
        img = cv2.imread(image_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        det_boxes = [r["bbox"] for r in recs]
        for _ in range(4):
            s = rng.randint(140, min(300, min(h, w)))
            x = rng.randint(0, w - s)
            y = rng.randint(0, h - s)
            if not _boxes_overlap((x, y, x + s, y + s), det_boxes):
                bgs.append(img[y : y + s, x : x + s].copy())
    for fp in dashcam_frames:
        img = cv2.imread(str(fp))
        if img is None:
            continue
        h, w = img.shape[:2]
        for _ in range(10):
            s = rng.randint(160, 380)
            x = rng.randint(int(0.15 * w), int(0.85 * w) - s)
            y = rng.randint(int(0.48 * h), int(0.80 * h) - s)
            bgs.append(img[y : y + s, x : x + s].copy())

    # Synthetic positives: shadow rendered on a crack-free bg; the "detection"
    # box is a random central sub-box (like a detector firing on the band).
    n_target = len(neg)
    while len(pos) < n_target and bgs:
        bg = rng.choice(bgs)
        h, w = bg.shape[:2]
        shadowed = render_shadow(bg, rng)
        bw = rng.uniform(0.35, 0.8)
        bh = rng.uniform(0.35, 0.8)
        x1 = rng.uniform(0, 1 - bw) * w
        y1 = rng.uniform(0, 1 - bh) * h
        crop = crop_for_judge(shadowed, [x1, y1, x1 + bw * w, y1 + bh * h])
        if crop is not None:
            pos.append(crop)

    # Real positives (train share) — heavily replicated with augmentation
    manifest = json.loads((Path(gt_dir) / "groundtruth.json").read_text())
    for e in manifest["shadow_fps"]:
        if e["frame"] in HOLDOUT_REAL:
            continue
        img = cv2.imread(str(Path(gt_dir) / "frames" / f"{e['frame']}.png"))
        crop = crop_for_judge(img, e["bbox"])
        if crop is not None:
            for _ in range(40):
                pos.append(_augment(crop, rng))

    return pos, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", required=True)
    ap.add_argument("--eval-cache", required=True)
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument(
        "--out", type=Path, default=project_root / "models" / "shadow_judge.pt"
    )
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()

    rng = random.Random(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    dashcam_frames = sorted((args.gt_dir / "frames").glob("*.png"))
    pos, neg = build_dataset(args.train_cache, args.gt_dir, dashcam_frames, rng)
    print(f"dataset: {len(pos)} positives, {len(neg)} negatives")

    crops = pos + neg
    labels = [1.0] * len(pos) + [0.0] * len(neg)
    idx = list(range(len(crops)))
    rng.shuffle(idx)
    n_val = max(1, len(idx) // 10)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    model = ShadowJudge()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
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
            losses.append(float(loss))
        model.eval()
        with torch.no_grad():
            xv = _to_tensor([crops[j] for j in val_idx])
            yv = np.array([labels[j] for j in val_idx])
            pv = torch.sigmoid(model(xv)).numpy().ravel()
        acc = float(((pv >= 0.5) == (yv >= 0.5)).mean())
        print(f"epoch {epoch + 1}: loss={np.mean(losses):.4f} val_acc={acc:.3f}")

    # --- validation on the untouched sets ---
    model.eval()

    manifest = json.loads((args.gt_dir / "groundtruth.json").read_text())
    print("\nReal GT shadows (H = held out of training):")
    for e in manifest["shadow_fps"]:
        img = cv2.imread(str(args.gt_dir / "frames" / f"{e['frame']}.png"))
        crop = crop_for_judge(img, e["bbox"])
        with torch.no_grad():
            p = float(torch.sigmoid(model(_to_tensor([crop]))))
        tag = "H" if e["frame"] in HOLDOUT_REAL else " "
        print(f"  [{tag}] {e['frame']}: p={p:.3f}")

    records = json.loads(Path(args.eval_cache).read_text())["detections"]
    by_image = {}
    for r in records:
        by_image.setdefault(r["image"], []).append(r)
    probs = []
    for image_path, recs in by_image.items():
        img = cv2.imread(image_path)
        if img is None:
            continue
        batch = [crop_for_judge(img, r["bbox"]) for r in recs]
        batch = [c for c in batch if c is not None]
        if not batch:
            continue
        with torch.no_grad():
            p = torch.sigmoid(model(_to_tensor(batch))).numpy().ravel()
        probs.extend(p.tolist())
    probs = np.array(probs)
    print(f"\nEval TEST cache (never trained on), n={len(probs)}:")
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"  p>={thr:.1f}: {int((probs >= thr).sum())} flagged")

    # state_dict, not torch.jit.script: TorchScript is deprecated in torch
    # 2.11 and warns "may break" on Python 3.14+. src/detection/judge_net.py
    # holds the architecture the app rebuilds these weights into.
    torch.save(model.state_dict(), str(args.out))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
