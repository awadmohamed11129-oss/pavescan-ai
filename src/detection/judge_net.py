"""The CNN both judge classifiers share.

The shadow judge and the manhole judge are the same network trained on
different data. It lived twice, copy-pasted, in `scripts/train_shadow_judge.py`
and `scripts/train_manhole_judge.py`; the two filters never needed it at all
because they loaded TorchScript archives, which carry their own code.

`torch.jit.load` is deprecated in torch 2.11 and warns "not supported in Python
3.14+ and may break", so the judges now load plain `state_dict` weights — which
requires the architecture to exist in the app, not only in the training scripts.
One definition, imported by both trainers and both filters.

This module imports torch at module scope. Import it lazily (inside the
function that loads a judge), the way the filters already defer their torch
import — `manhole_filter` and `shadow_filter` must stay importable without
paying for the ML stack.
"""

from __future__ import annotations

import torch
from torch import nn

# Judges see a 64x64 BGR crop scaled to 0-1. Both filters resize to this.
JUDGE_CROP_SIZE = 64


class JudgeNet(nn.Module):
    """Three conv blocks to a single logit. Callers apply the sigmoid."""

    def __init__(self) -> None:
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
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.head(self.features(x))


def load_judge_weights(path) -> JudgeNet:
    """Build a JudgeNet and load `path` into it, in eval mode.

    Always raises `RuntimeError` for an unreadable or wrong-shaped file, never
    a bare pickle error. That normalisation is load-bearing, not tidiness:
    `torch.jit.load` failed with `RuntimeError`/`OSError`/`ValueError`, which is
    what both filters catch to warn "present but unloadable" and fall back to
    heuristics. `torch.load` instead raises `_pickle.UnpicklingError` on
    garbage bytes and `EOFError` on an empty file — measured, not assumed —
    and either would sail straight through those handlers and crash a scan.
    That is a worse version of the silent fail-open this migration sits next to.
    """
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"could not read judge weights at {path}: {exc}") from exc

    model = JudgeNet()
    model.load_state_dict(state)  # RuntimeError on a key/shape mismatch
    model.eval()
    return model
