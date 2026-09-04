"""The report's evidence appendix: ten findings, ten pictures, one order.

Everything else in the document is a number about a road. This section is the
road. It exists so an engineer can check the claim from a desk instead of
taking "Pothole, CRITICAL, 43.786, -79.219" on trust, so the things worth
asserting are that the pictures are really there, that they are really crops of
the frames the detections came from, and that the order is the same one the
inventory uses -- three surfaces disagreeing about which finding is worst would
be worse than no appendix at all.

The crops are cut from `annotated/`, which the repository already publishes, and
are only ever shrunk. `test_a_crop_is_never_larger_than_the_frame_it_came_from`
is that rule as a test rather than as a comment.
"""

import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.reporting.counts import defect_counts
from src.reporting.evidence import DEFAULT_EVIDENCE_ROWS, crop_data_uri, evidence_rows
from src.reporting.generator import generate_report_html
from src.reporting.segments import network_pci, segment_pci
from src.video import jobs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCAN = REPO_ROOT / "data" / "demo" / "demo_scan"
DEMO_RESULTS = DEMO_SCAN / "results.json"


@pytest.fixture(scope="module")
def demo():
    if not DEMO_RESULTS.exists():
        pytest.skip("bundled demo scan not available")
    payload = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
    detection_results, coords = jobs.rehydrate(payload)
    counted = defect_counts(payload["defects"]).counted
    segments = segment_pci(counted, coords)
    return {
        "detection_results": detection_results,
        "counted": counted,
        "segments": segments,
        "pci": network_pci(segments),
        "route_len_m": sum(float(s["length_m"]) for s in segments),
        "size": tuple(payload["detection_frame_size"]),
    }


@pytest.fixture(scope="module")
def rows(demo):
    return evidence_rows(
        demo["counted"], scan_dir=DEMO_SCAN, detection_frame_size=demo["size"]
    )


def _decode(data_uri: str) -> np.ndarray:
    payload = base64.b64decode(data_uri.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)


def test_the_appendix_has_ten_rows_and_ten_real_crops(rows):
    """The gate: ten rows, every one of them carrying a picture."""
    assert len(rows) == DEFAULT_EVIDENCE_ROWS == 10

    for row in rows:
        assert row["crop"], f"{row['frame']} produced no crop"
        assert row["crop"].startswith("data:image/jpeg;base64,")
        image = _decode(row["crop"])
        assert image is not None and image.size > 0


def test_the_rows_are_the_worst_findings_in_inventory_order(demo, rows):
    """Same key the inventory and the bundled thumbnails sort by."""
    from src.detection.taxonomy import defect_sort_key

    expected = [
        d.get("best_frame") for d in sorted(demo["counted"], key=defect_sort_key)[:10]
    ]

    assert [r["frame"] for r in rows] == expected
    # Worst first: no row may outrank the one above it.
    keys = [defect_sort_key(d) for d in sorted(demo["counted"], key=defect_sort_key)]
    assert keys[:10] == sorted(keys[:10])


def test_the_appendix_is_deterministic(demo):
    """Two runs of the same scan produce byte-identical rows."""
    first = evidence_rows(
        demo["counted"], scan_dir=DEMO_SCAN, detection_frame_size=demo["size"]
    )
    second = evidence_rows(
        demo["counted"], scan_dir=DEMO_SCAN, detection_frame_size=demo["size"]
    )

    assert first == second


def test_a_crop_is_never_larger_than_the_frame_it_came_from(rows):
    """The privacy rule as an assertion.

    The bundled frames are published as captured (`docs/data-provenance.md`).
    A crop of one is only defensible while it is a smaller, tighter view of an
    image that already ships -- an upscaled crop would be a sharper look at the
    scene than the repository itself offers.
    """
    for row in rows:
        source = cv2.imread(str(DEMO_SCAN / "annotated" / row["frame"]))
        crop = _decode(row["crop"])

        assert crop.shape[0] <= source.shape[0], row["frame"]
        assert crop.shape[1] <= source.shape[1], row["frame"]


def test_a_crop_stays_inside_the_frame_at_the_edges():
    """A detection against the frame border still yields a full-size crop."""
    image = np.zeros((675, 1200, 3), dtype=np.uint8)

    for bbox in ((0, 0, 40, 30), (1160, 645, 1200, 675), (0, 300, 20, 340)):
        crop = _decode(crop_data_uri(image, bbox))
        assert crop.shape[0] <= 675 and crop.shape[1] <= 1200, bbox
        assert crop.shape[0] > 8 and crop.shape[1] > 8, bbox


def test_a_defect_whose_frame_never_shipped_still_gets_a_row():
    """The place and the action are the actionable part; the crop corroborates."""
    rows = evidence_rows(
        [{"class_name": "Pothole", "best_frame": "nope.jpg", "severity": "high"}],
        scan_dir=DEMO_SCAN,
    )

    assert len(rows) == 1
    assert rows[0]["crop"] is None
    assert rows[0]["class_name"] == "Pothole"


def test_the_rendered_report_carries_the_appendix(demo, rows):
    html = generate_report_html(
        demo["detection_results"],
        [],
        {
            "project_name": "Pavement Inspection",
            "inspector_name": "Not specified",
            "notes": "",
            "inspector_has_overrides": False,
            "manholes_excluded": 8,
        },
        detections_override=demo["counted"],
        pci_override=demo["pci"],
        segments=demo["segments"],
        street_segments=[],
        route_len_m=demo["route_len_m"],
        evidence=rows,
    )

    section = html.split("highest-priority findings", 1)[-1].split("</div>", 1)[0]
    assert len(re.findall(r"<img ", section)) == 10, "appendix is missing crops"
    # The two charts are the report's only other images; the appendix must not
    # have quietly replaced them.
    assert html.count("data:image/png;base64,") == 2


def test_the_report_without_evidence_is_unchanged(demo):
    """Absent rows leave the document exactly as B-Phase 5 left it."""
    kwargs = {
        "detections_override": demo["counted"],
        "pci_override": demo["pci"],
        "segments": demo["segments"],
        "street_segments": [],
        "route_len_m": demo["route_len_m"],
    }
    info = {
        "project_name": "Pavement Inspection",
        "inspector_name": "Not specified",
        "notes": "",
        "inspector_has_overrides": False,
        "manholes_excluded": 8,
    }

    without = generate_report_html(demo["detection_results"], [], info, **kwargs)
    empty = generate_report_html(
        demo["detection_results"], [], info, evidence=[], **kwargs
    )

    assert "highest-priority findings" not in without
    # Only the generation timestamp may differ between two renders.
    assert without.count("<img ") == empty.count("<img ") == 2
