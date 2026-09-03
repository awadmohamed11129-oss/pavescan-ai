"""Tests for the reusable PCI gauge SVG."""

import pytest

from app.components.gauge import pci_gauge


def test_gauge_contains_score_and_rating():
    svg = pci_gauge(85, "Good")

    assert svg.lstrip().startswith("<svg")
    assert ">85<" in svg
    assert ">Good<" in svg


@pytest.mark.parametrize(("score", "shown"), [(-5, 0), (140, 100)])
def test_gauge_clamps_score_to_pci_range(score, shown):
    svg = pci_gauge(score, "Fair")

    assert f">{shown}<" in svg
    assert f'aria-label="PCI {shown}, Fair"' in svg
