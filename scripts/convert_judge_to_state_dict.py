"""One-time migration: TorchScript judge archives -> plain state_dict weights.

`torch.jit.load` is deprecated in torch 2.11 and on Python 3.14+ warns "not
supported ... and may break. Please switch to `torch.export`." Both judges
loaded through it. `torch.jit.save`, `.script` and `.trace` carry the same
warning, so re-exporting as TorchScript is not an escape — the weights have to
leave the format.

They can, losslessly: a TorchScript archive carries its `state_dict`, and both
judges are `src.detection.judge_net.JudgeNet`. This script moves the tensors
across and REFUSES TO WRITE unless the rebuilt module reproduces the original's
logits exactly on a seeded batch. Nothing is retrained and nothing is
re-thresholded; the calibrated 0.80 manhole bar and the 0.95 shadow bar keep
meaning what they meant.

This is the only place left in the repo that touches `torch.jit`, deliberately:
it is the provenance record for how the shipped weights were produced. It does
not run at inference time.

    python scripts/convert_judge_to_state_dict.py            # convert both, in place
    python scripts/convert_judge_to_state_dict.py --dry-run  # verify only, write nothing
"""

from __future__ import annotations

import argparse
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.judge_net import JudgeNet

JUDGES = ("manhole_judge", "shadow_judge")
ARCHIVE_DIR = REPO_ROOT / "models_archive"


def _probe_batch() -> torch.Tensor:
    """The same seeded input tests/test_judge_net.py pins its golden logits on."""
    return torch.from_numpy(
        np.random.default_rng(1234).random((8, 3, 64, 64), dtype=np.float32)
    )


def convert(path: Path, *, dry_run: bool) -> bool:
    if not path.exists():
        print(f"SKIP {path.name}: not present")
        return True

    with warnings.catch_warnings():
        # The deprecation is the whole reason this script exists; reading the
        # old format one last time is the intended use.
        warnings.simplefilter("ignore", DeprecationWarning)
        scripted = torch.jit.load(str(path), map_location="cpu")
    scripted.eval()

    state = scripted.state_dict()
    rebuilt = JudgeNet()
    missing, unexpected = rebuilt.load_state_dict(state, strict=True)
    rebuilt.eval()

    probe = _probe_batch()
    with torch.no_grad():
        before, after = scripted(probe), rebuilt(probe)

    identical = torch.equal(before, after)
    max_diff = (before - after).abs().max().item()
    print(
        f"{path.name}: tensors={len(state)} missing={list(missing)} "
        f"unexpected={list(unexpected)} max_abs_diff={max_diff:.3e} exact={identical}"
    )
    if not identical:
        print(f"REFUSING to write {path.name}: rebuilt module is not bit-identical")
        return False
    if dry_run:
        return True

    ARCHIVE_DIR.mkdir(exist_ok=True)
    archived = ARCHIVE_DIR / f"{path.stem}_torchscript{path.suffix}"
    shutil.copy2(path, archived)
    torch.save(state, path)
    print(f"  wrote state_dict -> {path}  (TorchScript original -> {archived})")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="verify the round-trip is exact, write nothing",
    )
    args = ap.parse_args()

    ok = all(
        convert(REPO_ROOT / "models" / f"{name}.pt", dry_run=args.dry_run)
        for name in JUDGES
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
