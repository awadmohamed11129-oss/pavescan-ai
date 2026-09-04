"""Bundled sample boxes have to say which pixel space they are in.

A bounding box only means something next to the frame it was measured on. The
demo scan taught this expensively: results.json kept boxes at 2560 x 1440 while
the committed frames were 1200 px wide, and the four-stage strip drew zero boxes
on all twenty of them with nothing raising and nothing looking obviously wrong.

The four bundled samples carry the identical mismatch, still latent because
"Try it yourself" reveals a pre-baked render instead of drawing. These tests
close it: every sample records the space its boxes live in, the boxes actually
fit that space, and the loader can move them into whatever a caller is drawing
on.
"""

import json
from pathlib import Path

import pytest

from src.demo.samples import SAMPLES_DIR, list_samples, load_sample_result

DETECTED = SAMPLES_DIR / "detected"

pytestmark = pytest.mark.skipif(
    not DETECTED.is_dir() or not any(DETECTED.glob("*.json")),
    reason="samples not bundled in this checkout",
)


def _payloads():
    return [
        (p, json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(DETECTED.glob("*.json"))
    ]


def _ids():
    return [p.name for p in sorted(DETECTED.glob("*.json"))]


@pytest.fixture(
    params=_payloads() if DETECTED.is_dir() else [],
    ids=_ids() if DETECTED.is_dir() else [],
)
def sample(request):
    return request.param


class TestTheSpaceIsRecorded:
    def test_every_sample_records_its_detection_frame_size(self, sample):
        _, payload = sample

        size = payload.get("detection_frame_size")
        assert size, "boxes with no recorded space cannot be drawn safely"
        assert len(size) == 2
        assert all(isinstance(v, int) and v > 0 for v in size)

    def test_the_recorded_size_is_the_source_photo(self, sample):
        """Not the render beside it. The render is downscaled for git."""
        cv2 = pytest.importorskip("cv2")
        _, payload = sample

        source = cv2.imread(str(SAMPLES_DIR / payload["sample"]))
        assert source is not None
        assert payload["detection_frame_size"] == [source.shape[1], source.shape[0]]


class TestTheBoxesFitTheSpace:
    def test_every_box_is_inside_the_recorded_frame(self, sample):
        path, payload = sample
        width, height = payload["detection_frame_size"]

        for i, detection in enumerate(payload.get("detections") or []):
            x1, y1, x2, y2 = detection["bbox"]
            assert 0 <= x1 <= width, f"{path.name} box {i} x1"
            assert 0 <= x2 <= width, f"{path.name} box {i} x2"
            assert 0 <= y1 <= height, f"{path.name} box {i} y1"
            assert 0 <= y2 <= height, f"{path.name} box {i} y2"
            assert x2 > x1 and y2 > y1, f"{path.name} box {i} is inside out"

    def test_the_boxes_would_NOT_all_fit_the_render(self):
        """The reason the key is needed, stated as a test rather than a comment.

        If this ever starts failing because every box happens to fit the render
        too, the mismatch has been fixed at the source and the scaling call is
        merely harmless rather than load-bearing.
        """
        cv2 = pytest.importorskip("cv2")
        overflowing = []
        for path, payload in _payloads():
            render = cv2.imread(str(DETECTED / f"{path.stem}.jpg"))
            if render is None:
                continue
            h, w = render.shape[:2]
            if any(
                d["bbox"][2] > w or d["bbox"][3] > h
                for d in payload.get("detections") or []
            ):
                overflowing.append(path.name)

        assert overflowing, (
            "no sample's boxes overflow its render any more -- if that is real, "
            "this test and the scaling it justifies should be revisited"
        )


class TestTheLoaderMovesThem:
    def test_without_a_display_size_the_record_is_untouched(self, sample):
        path, payload = sample

        assert load_sample_result(path.stem) == payload

    def test_scaling_to_the_render_brings_every_box_inside_it(self):
        cv2 = pytest.importorskip("cv2")
        for path, _ in _payloads():
            render = cv2.imread(str(DETECTED / f"{path.stem}.jpg"))
            if render is None:
                continue
            h, w = render.shape[:2]

            scaled = load_sample_result(path.stem, (w, h))

            for i, d in enumerate(scaled["detections"]):
                x1, y1, x2, y2 = d["bbox"]
                assert 0 <= x1 <= w and 0 <= x2 <= w, f"{path.name} box {i} x"
                assert 0 <= y1 <= h and 0 <= y2 <= h, f"{path.name} box {i} y"

    def test_scaling_to_the_same_size_changes_nothing(self, sample):
        path, payload = sample
        size = tuple(payload["detection_frame_size"])

        scaled = load_sample_result(path.stem, size)

        assert scaled["detections"] == (payload.get("detections") or [])

    def test_a_sample_with_no_result_file(self):
        assert load_sample_result("no_such_sample") is None

    def test_the_loader_does_not_mutate_the_stored_record(self):
        """The app reads these from disk repeatedly; a scaled-in-place box would
        corrupt every later read."""
        path, payload = _payloads()[0]
        before = json.dumps(payload, sort_keys=True)

        load_sample_result(path.stem, (10, 10))

        after = json.dumps(json.loads(path.read_text(encoding="utf-8")), sort_keys=True)
        assert after == before


def test_every_bundled_sample_has_a_result():
    """A sample in the manifest with no detections file is a broken chip."""
    missing = [
        entry["file"]
        for entry in list_samples()
        if not (DETECTED / f"{Path(entry['file']).stem}.json").exists()
    ]

    assert not missing, f"bundled samples with no pre-baked result: {missing}"
