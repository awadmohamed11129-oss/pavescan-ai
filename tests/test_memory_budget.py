"""The memory budget must be invisible unless a deployment asks for it.

Every environment that does not set PAVESCAN_MEMORY_BUDGET_MB — a laptop, the
Docker image, the Oracle box — has to behave exactly as it did before the budget
existed. A guard that quietly disabled live detection somewhere it was never
meant to would be a worse bug than the OOM it prevents.
"""

from __future__ import annotations

import pytest

from src.deploy import memory_budget as mb


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(mb.BUDGET_ENV, raising=False)


def test_no_budget_declared_means_unchanged_behaviour():
    assert mb.budget_mb() is None
    assert mb.live_inference_fits() is True
    assert mb.why_not() == ""


@pytest.mark.parametrize("junk", ["", "   ", "lots", "-1", "0", "690MB"])
def test_unreadable_or_nonpositive_budget_never_disables_inference(monkeypatch, junk):
    monkeypatch.setenv(mb.BUDGET_ENV, junk)
    assert mb.live_inference_fits() is True


def test_streamlit_cloud_floor_does_not_fit():
    """690 MB is the documented Community Cloud minimum; 1823 MB does not fit it."""
    with pytest.MonkeyPatch.context() as m:
        m.setenv(mb.BUDGET_ENV, "690")
        assert mb.live_inference_fits() is False
        why = mb.why_not()
        assert "690" in why and str(mb.MEASURED_INFERENCE_PEAK_MB) in why


def test_a_box_with_room_still_runs_inference(monkeypatch):
    monkeypatch.setenv(mb.BUDGET_ENV, str(mb.required_mb()))
    assert mb.live_inference_fits() is True
    monkeypatch.setenv(mb.BUDGET_ENV, str(mb.required_mb() - 1))
    assert mb.live_inference_fits() is False


def test_required_mb_carries_a_real_margin():
    assert mb.required_mb() > mb.MEASURED_INFERENCE_PEAK_MB
    assert mb.SAFETY_FACTOR >= 1.1


def test_community_cloud_assumes_its_floor_without_any_setting(monkeypatch):
    monkeypatch.setattr(mb, "on_community_cloud", lambda: True)
    assert mb.budget_mb() == mb.COMMUNITY_CLOUD_FLOOR_MB
    assert mb.live_inference_fits() is False
    monkeypatch.setenv(mb.BUDGET_ENV, str(mb.required_mb()))
    assert mb.live_inference_fits() is True
