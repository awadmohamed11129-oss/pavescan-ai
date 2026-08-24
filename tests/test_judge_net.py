"""The two judge classifiers must load without a deprecated torch API.

`torch.jit.load` is deprecated in torch 2.11 on every Python version, and on
3.14+ its warning reads "not supported in Python 3.14+ and may break. Please
switch to `torch.export`." Both judges used to load through it. These tests pin
the replacement and, more importantly, pin that the replacement returns the
*same weights* — a load path that silently produced different numbers would
change every flagging decision with a green suite.
"""

import warnings

import numpy as np
import pytest
import torch

from src.detection import manhole_filter, shadow_filter
from src.detection.judge_net import JudgeNet

# Captured from the original TorchScript archives before the migration, on a
# seeded input. numpy's default_rng is stable across versions, so these stay
# reproducible. Regenerating them is only legitimate when a judge is RETRAINED —
# if they drift after a loader change, the loader is wrong.
GOLDEN = {
    "manhole": [
        -4.76666737,
        -4.85701418,
        -4.72304344,
        -4.27720451,
        -4.94557190,
        -4.33574533,
        -4.67208004,
        -4.81901836,
    ],
    "shadow": [
        17.12581444,
        17.03691101,
        17.89495277,
        16.67820549,
        16.91058540,
        16.74475479,
        17.26079369,
        15.77746296,
    ],
}


def _golden_input():
    return torch.from_numpy(
        np.random.default_rng(1234).random((8, 3, 64, 64), dtype=np.float32)
    )


JUDGES = (
    ("manhole", manhole_filter, "MANHOLE_JUDGE_PATH"),
    ("shadow", shadow_filter, "SHADOW_JUDGE_PATH"),
)


@pytest.mark.parametrize(("name", "module", "path_attr"), JUDGES)
def test_judge_loads_without_a_deprecation_warning(
    name, module, path_attr, monkeypatch
):
    """No DeprecationWarning may escape loading a judge.

    This is the gate that makes the migration real: it fails on `torch.jit.load`
    and passes only once the loader is off it.
    """
    if not getattr(module, path_attr).exists():
        pytest.skip(f"{name} judge weights not present in this checkout")
    monkeypatch.setattr(module, "_judge_cache", [])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert module._load_judge() is not None

    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not deprecations, (
        f"{name} judge load raised: {[str(w.message) for w in deprecations]}"
    )


@pytest.mark.parametrize(("name", "module", "path_attr"), JUDGES)
def test_judge_weights_reproduce_golden_logits(name, module, path_attr, monkeypatch):
    """The migrated loader must return bit-identical weights, not merely valid ones."""
    if not getattr(module, path_attr).exists():
        pytest.skip(f"{name} judge weights not present in this checkout")
    monkeypatch.setattr(module, "_judge_cache", [])

    model = module._load_judge()
    with torch.no_grad():
        out = model(_golden_input()).flatten().tolist()

    assert out == pytest.approx(GOLDEN[name], abs=1e-6)


def test_judge_net_shape_is_a_single_logit():
    """Both filters call sigmoid on the output; anything but one logit is a bug."""
    with torch.no_grad():
        out = JudgeNet().eval()(torch.zeros(3, 3, 64, 64))
    assert out.shape == (3, 1)
