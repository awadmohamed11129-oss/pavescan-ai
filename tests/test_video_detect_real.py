"""Real-model integration: run_scan on 3 frames copied from the real scan.

Catches serialization regressions (numpy leaks) the monkeypatched tests
can't. The full 693-frame run stays a manual gate.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video import pipeline, scan_store

REPO = Path(__file__).resolve().parent.parent
REAL_SCAN = REPO / "data" / "scans" / "scan_20260815-072223_404a"
MODELS = REPO / "models"

pytestmark = pytest.mark.skipif(
    not (
        REAL_SCAN.is_dir()
        and (MODELS / "pavescan_crack_seg_v2.pt").exists()
        and (MODELS / "pavescan_rdd2022.pt").exists()
    ),
    reason="real scan or model weights not on this machine",
)


def test_run_scan_on_three_real_frames(tmp_path):
    manifest = json.loads((REAL_SCAN / "manifest.json").read_text(encoding="utf-8"))
    picked = manifest["frames"][:3]
    scan_dir = tmp_path / "scan_real_mini"
    (scan_dir / "frames").mkdir(parents=True)
    for f in picked:
        shutil.copy2(REAL_SCAN / "frames" / f["file"], scan_dir / "frames" / f["file"])
    # no clips/ dir -> hood estimation finds no frames -> fail-open path
    scan_store.write_manifest(
        scan_dir,
        {
            **manifest,
            "scan_id": scan_dir.name,
            "clips": manifest["clips"][:1],
            "frames": picked,
        },
    )

    results = pipeline.run_scan(scan_dir)

    on_disk = json.loads((scan_dir / "results.json").read_text(encoding="utf-8"))
    assert len(on_disk["frames"]) == 3
    raw = sum(len(f["detections"]) for f in on_disk["frames"])
    assert len(on_disk["defects"]) <= raw or raw == 0
    assert results["defects"] == on_disk["defects"]
    for d in on_disk["defects"]:
        assert (scan_dir / "frames" / d["best_frame"]).exists()
        assert (scan_dir / "annotated" / d["best_frame"]).exists()
    assert scan_store.read_progress(scan_dir)["status"] == "done"
