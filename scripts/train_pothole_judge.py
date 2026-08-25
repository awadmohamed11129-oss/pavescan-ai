"""Train the pothole-judge classifier.

Binary CNN on detection crops: "pothole" vs "everything else" (cracks, seams,
utility covers, plain asphalt). Same architecture and crop contract as the
shadow and manhole judges -- src/detection/judge_net.JudgeNet, and crops cut by
shadow_filter.crop_for_judge.

WHY A JUDGE AT ALL. classify_safety_priority Rule 1 sends every Pothole-class
detection to CRITICAL with no gate, so the demo Report prints "Emergency repair:
pothole poses immediate danger" 18 times and not one of the 18 is a pothole.
T6 measured and withdrew both obvious gates: real potholes score conf
0.220-0.248 with box aspect 1.44-2.67, inside the false-positive band on both
axes. Nothing short of appearance separates them -- the same conclusion the
manhole judge reached before its CNN.

DATA. RDD2022 only, from the five street-level countries: D40 boxes are
positives, D00/D10/D20 boxes plus plain-road patches are negatives. Deliberately
NOT one crop from the demo scan, the built-in samples, or the 113 eval images:
those are the acceptance set, and keeping the whole scan unseen is what makes
the leakage check meaningful and the result readable as domain transfer.

The cost is stated up front rather than discovered later: RDD2022 is ~600x600
street-level imagery and the deployment domain is 2560x1440 forward dashcam. A
number measured here is an RDD-domain number.

SPLITS come from pothole_acceptance.rdd_split (hash of the crop filename, fixed
before the first run): 3/5 train, 1/5 val (picks the operating threshold), 1/5
holdout (reporting only).

Weights are saved as a state_dict, never torch.jit -- TorchScript is deprecated
in torch 2.11 and warns "may break" on Python 3.14+, and src/detection/judge_net.py
holds the architecture the app rebuilds them into.

Run:  python scripts/train_pothole_judge.py --seed 42 --out models/exp/pothole_seed42.pt
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.pothole_acceptance import rdd_split
from src.detection.judge_net import JudgeNet

DEFAULT_CROPS = Path(r"C:\Garage\civil-drone\datasets\rdd2022\crops")

POS_DIR = "pos_D40"
NEG_DIRS = ("neg_D00", "neg_D10", "neg_D20", "neg_road")

SEED = 42

# Negatives outrank positives roughly 6:1 in RDD2022. Cap the ratio rather than
# discarding the imbalance signal entirely: the judge has to stay calibrated
# against far more not-potholes than potholes, which is also true at inference.
MAX_NEG_PER_POS = 3.0


class PotholeJudge(JudgeNet):
    """The shared judge CNN. Architecture lives in src/detection/judge_net.py.

    Subclassed only so the trainer has a name for it, exactly as
    train_manhole_judge.ManholeJudge does. The saved state_dict keys must match
    what the app rebuilds, so there is one definition and this is an alias.
    """


def _to_tensor(crops):
    arr = np.stack(crops).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2)


def _augment(crop, rng):
    """Flips plus mild photometric jitter -- the manhole trainer's recipe.

    No rotation: a pothole seen from a vehicle has a consistent up-down light
    gradient (shadowed far wall, lit near wall) and rotating it teaches the
    judge that the gradient does not matter, when it is one of the few cues
    that separates a hole from a flat dark mark.
    """
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.7:
        crop = (
            (crop.astype(np.float32) * rng.uniform(0.75, 1.25))
            .clip(0, 255)
            .astype(np.uint8)
        )
    if rng.random() < 0.3:
        crop = (
            (
                crop.astype(np.float32)
                * np.array(
                    [
                        rng.uniform(0.92, 1.08),
                        rng.uniform(0.95, 1.05),
                        rng.uniform(0.92, 1.12),
                    ],
                    np.float32,
                )
            )
            .clip(0, 255)
            .astype(np.uint8)
        )
    return np.ascontiguousarray(crop)


def load_split(crops_root: Path, want: str, rng: random.Random):
    """Crops and labels for one split, as (crops, labels, names)."""
    crops, labels, names = [], [], []
    counts = Counter()

    for path in sorted((crops_root / POS_DIR).glob("*.png")):
        if rdd_split(path.name) != want:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        crops.append(img)
        labels.append(1.0)
        names.append(path.name)
        counts[POS_DIR] += 1

    negatives = []
    for d in NEG_DIRS:
        for path in sorted((crops_root / d).glob("*.png")):
            if rdd_split(path.name) != want:
                continue
            negatives.append((d, path))
    rng.shuffle(negatives)
    cap = int(len(crops) * MAX_NEG_PER_POS) if want == "train" else len(negatives)
    for d, path in negatives[:cap]:
        img = cv2.imread(str(path))
        if img is None:
            continue
        crops.append(img)
        labels.append(0.0)
        names.append(path.name)
        counts[d] += 1

    print(f"[data] {want}: {len(crops)} crops  {dict(counts)}")
    return crops, labels, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    ap.add_argument(
        "--out", type=Path, default=project_root / "models" / "pothole_judge.pt"
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    crops, labels, _ = load_split(args.crops, "train", rng)
    if not crops:
        sys.exit(
            f"FATAL: no training crops under {args.crops} -- run the fetcher first"
        )
    n_pos = int(sum(labels))
    print(f"[data] train: {n_pos} positives, {len(labels) - n_pos} negatives")

    # A slice of TRAIN is held back purely to watch the loss curve. The real
    # threshold-picking split is separate and never touched here.
    idx = list(range(len(crops)))
    rng.shuffle(idx)
    n_watch = max(1, len(idx) // 10)
    watch_idx, tr_idx = idx[:n_watch], idx[n_watch:]

    model = PotholeJudge()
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
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()

        model.eval()
        with torch.no_grad():
            probs = []
            for i in range(0, len(watch_idx), 256):
                xb = _to_tensor([crops[j] for j in watch_idx[i : i + 256]])
                probs.append(torch.sigmoid(model(xb)).numpy().ravel())
        pv = np.concatenate(probs)
        yv = np.array([labels[j] for j in watch_idx])
        acc = float(((pv >= 0.5) == (yv >= 0.5)).mean())
        print(f"epoch {epoch + 1}: loss={np.mean(losses):.4f} watch_acc={acc:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(args.out))
    print(f"\nsaved {args.out}")
    print(
        "Grade it with: python scripts/eval_pothole_judge.py --judge " + str(args.out)
    )


if __name__ == "__main__":
    main()
