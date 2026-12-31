"""Import-cost guards and behaviour pins for src.detection.

Two kinds of test live here.

The *import guards* are architecture tests: they fail when someone re-adds a
module-scope heavy import to a module the Streamlit demo path depends on. They
must run in a subprocess — by the time pytest reaches this file, other tests
have already imported torch, so an in-process `"torch" in sys.modules` check
would be vacuous.

The *behaviour pins* exist because the demo scan's defect count and priority
breakdown are what the app shows a visitor, and nothing else in the suite
covers `summarize_detections`. They are what makes "zero behaviour change"
a gradable claim rather than an assertion.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DEMO_RESULTS = REPO / "data" / "demo" / "demo_scan" / "results.json"


def _probe(code: str) -> str:
    """Run a snippet in a clean interpreter and return its stdout."""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"probe failed:\n{proc.stderr[-3000:]}"
    return proc.stdout.strip()


# --------------------------------------------------------------------------
# Import guards
# --------------------------------------------------------------------------


def test_model_import_does_not_load_the_ml_stack():
    """`import src.detection.model` must not cost torch.

    app/pages/3_Map.py and 4_Report.py import SAFETY_PRIORITIES and
    summarize_detections from this module to render a precomputed scan. Before
    this guard existed that pulled ultralytics -> torch: +1.6 s and +250 MB of
    RSS to read a dict of colour codes.
    """
    out = _probe(
        "import sys, src.detection.model; "
        "print(sorted(m for m in ('torch', 'ultralytics', 'onnxruntime') "
        "if m in sys.modules))"
    )
    assert out == "[]", f"src.detection.model pulled the ML stack at import: {out}"


def test_model_uses_postponed_annotations():
    """Pins `from __future__ import annotations` in model.py.

    load_model is annotated `-> YOLO` while the ultralytics import is deferred
    into the function body. On Python 3.14 (this dev box) PEP 649 makes
    annotations lazy, so that works either way. On the Dockerfile's older
    interpreter annotations are evaluated at def time and it raises NameError
    at import. Asserting the annotation is a *string* is the only way to catch
    that regression from a 3.14 machine.
    """
    from src.detection import model

    assert model.load_model.__annotations__["return"] == "YOLO"


def test_yolo_is_only_imported_lazily():
    """Every ultralytics import in model.py is deferred or type-checking only."""
    src = (REPO / "src" / "detection" / "model.py").read_text(encoding="utf-8")
    assert "if TYPE_CHECKING:" in src
    for line in src.splitlines():
        if "from ultralytics import" in line:
            assert line.startswith("    "), f"module-scope ultralytics import: {line!r}"


def test_clustering_is_dependency_free():
    """clustering.py is imported by the Report page; it needs no ML stack."""
    out = _probe(
        "import sys, src.detection.clustering; "
        "print(sorted(m for m in ('torch', 'ultralytics', 'cv2', 'numpy') "
        "if m in sys.modules))"
    )
    assert out == "[]", f"clustering.py pulled heavy deps: {out}"


# --------------------------------------------------------------------------
# Behaviour pins — these must read identically before and after the refactor
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo_defects() -> list[dict]:
    if not DEMO_RESULTS.exists():
        pytest.skip("bundled demo scan not present")
    return json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))["defects"]


def test_demo_scan_summary_is_unchanged(demo_defects):
    """The numbers a visitor sees on the demo scan. Captured on 4d474f2.

    Re-pinned on the pothole-tiering change (Lane A, 2026-08-24). The priority
    column moved on purpose and only there: 18 pothole-class defects left
    CRITICAL, 13 of them to URGENT as suspected potholes and 5 down the normal
    ladder because the cover judge had already flagged them. The one CRITICAL
    left is a genuine high-severity Transverse_Crack. Totals and the severity
    column are untouched, which is the point - proof the change was confined
    to potholes rather than a claim that it was.

    Re-pinned again on the 2026-12-31 rescan: the shadow judge no longer
    downgrades real cracks and lane-sized boxes are dropped.
    """
    from src.detection.model import summarize_detections

    summary = summarize_detections(demo_defects)

    assert summary["total_detections"] == 361
    assert summary["by_priority"] == {
        "critical": 5,
        "urgent": 35,
        "monitor": 168,
        "routine": 153,
    }
    assert summary["suspected_potholes"] == 13
    assert summary["confirmed_potholes"] == 0
    assert summary["by_severity"] == {"low": 156, "medium": 192, "high": 13}


def test_demo_scan_manhole_exclusions_are_unchanged(demo_defects):
    """8 covers excluded from scoring, per the rebuilt demo assets on 4d474f2."""
    assert sum(1 for d in demo_defects if d.get("manhole_suspect")) == 8


def test_safety_priorities_shape_is_unchanged():
    """Colours and ordering drive the map markers and the report."""
    from src.detection.model import SAFETY_PRIORITIES

    assert list(SAFETY_PRIORITIES) == ["critical", "urgent", "monitor", "routine"]
    assert SAFETY_PRIORITIES["critical"]["color_bgr"] == (68, 23, 255)
    assert SAFETY_PRIORITIES["routine"]["order"] == 3
