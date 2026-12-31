"""What the public drive page is allowed to show, and in what order."""

import json

import cv2
import numpy as np
import pytest

from scripts import publish_drive
from src.privacy.redact import Region
from src.publish import photos
from src.publish.spots import find_spots
from src.reporting.segments import build_chainage


def _road(n: int, spacing_m: float = 5.0) -> dict:
    return {f"f{i:03d}.jpg": (43.0 + i * spacing_m / 111_195, -79.0) for i in range(n)}


def _finding(frame: str, priority: str = "monitor", conf: float = 0.5, **more) -> dict:
    return {
        "best_frame": frame,
        "safety_priority": priority,
        "confidence": conf,
        "class_name": "Longitudinal_Crack",
        "n_sightings": 1,
        "lat": 43.0,
        "lon": -79.0,
        **more,
    }


def test_nearby_findings_become_one_spot_and_none_are_lost():
    coords = _road(60)
    found = [_finding(f"f{i:03d}.jpg") for i in (0, 2, 3, 40, 41)]

    spots = find_spots(found, coords)

    assert len(spots) == 2
    assert sum(sum(s["kinds"].values()) for s in spots) == len(found)


def test_what_the_car_felt_moves_to_the_front():
    coords = _road(60)
    seen = _finding("f000.jpg", "monitor", 0.6)
    felt = _finding("f050.jpg", "monitor", 0.4, motion="felt")

    first, second = find_spots([seen, felt], coords)

    assert first["frame"] == "f050.jpg"
    assert first["motion"] == ["felt"]
    assert second["motion"] == []


def test_two_places_that_share_a_metre_mark_stay_apart():
    """The next clip starts at the metre mark where the last one ended."""
    coords = _road(10) | {"g000.jpg": (43.5, -79.5), "g001.jpg": (43.50004, -79.5)}

    spots = find_spots([_finding("f009.jpg"), _finding("g000.jpg")], coords)

    assert len(spots) == 2


def test_the_ends_of_a_drive_are_hidden():
    coords = _road(201)  # 1 km

    kept = publish_drive._trimmed(coords, 200.0)

    at = build_chainage(coords)
    assert min(at[f] for f in kept) >= 200.0
    assert max(at[f] for f in kept) <= at["f200.jpg"] - 200.0
    assert publish_drive.TRIM_M >= 200.0, "hiding the ends must be the default"


@pytest.mark.parametrize("source", ["vehicle_fallback", "lpd_yunet"])
def test_a_found_plate_cannot_be_read_afterwards(monkeypatch, source):
    image = np.full((600, 900, 3), 200, np.uint8)
    cv2.putText(image, "ABCD 123", (400, 330), 0, 0.5, (0, 0, 0), 1)
    box = (300, 200, 620, 400) if source == "vehicle_fallback" else (395, 310, 480, 340)
    monkeypatch.setattr(
        photos, "find_regions", lambda _: [Region("plate", box, 0.9, source)]
    )

    out = photos.hide_people_and_plates(image, None)

    plate = (slice(310, 340), slice(395, 480))
    sharp = cv2.Laplacian(image[plate], cv2.CV_64F).var()
    assert cv2.Laplacian(out[plate], cv2.CV_64F).var() < 0.01 * sharp
    assert np.array_equal(out[:100], image[:100]), (
        "the rest of the picture is untouched"
    )


def test_the_picture_keeps_the_finding_in_view():
    x1, y1, x2, y2 = photos.crop_box([2300, 1000, 2540, 1100], (1440, 2560, 3), None)

    assert x1 <= 2300 and x2 >= 2540 and y1 <= 1000 and y2 >= 1100
    assert (x2 - x1) / (y2 - y1) == pytest.approx(1.5, abs=0.01)


def test_unchecked_pictures_are_marked_unchecked(tmp_path):
    drive = {
        "id": "a",
        "title": "A",
        "length_m": 1,
        "condition": {},
        "spots": [],
    }
    publish_drive._list(tmp_path, drive, checked=False)

    assert '"checked": false' in (tmp_path / "index.json").read_text("utf-8")


def test_a_phone_drive_shows_what_it_felt_but_not_where_it_started(
    tmp_path, monkeypatch
):
    coords = _road(241)  # 1.2 km, one frame a second
    frames = [
        {"file": f, "clip": 0, "media_t": float(i), "lat": lat, "lon": lon}
        for i, (f, (lat, lon)) in enumerate(coords.items())
    ]
    scan = tmp_path / "scan"
    scan.mkdir()
    found = [
        _finding("f005.jpg", lat=coords["f005.jpg"][0]),
        _finding("f120.jpg", lat=coords["f120.jpg"][0], motion="felt"),
    ]
    (scan / "results.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "defects": found,
                "frames": [f | {"detections": []} for f in frames],
            }
        )
    )
    monkeypatch.setattr(
        publish_drive.scan_store, "read_manifest", lambda _: {"frames": frames}
    )
    monkeypatch.setattr(publish_drive, "_photos", lambda *_: [])
    monkeypatch.setattr(publish_drive, "segments_by_street", lambda _: [])
    empty = {"streets": {"features": []}}
    monkeypatch.setattr(publish_drive, "build_basemap", lambda _: empty)

    def bump(second):
        lat, lon = coords[f"f{second:03d}.jpg"]
        return {"kind": "bump", "video_s": float(second), "lat": lat, "lon": lon}

    out = publish_drive.publish(
        scan, "a", "A", events=[bump(3), bump(121)], defects=found, site=tmp_path
    )

    drive = json.loads((out / "drive.json").read_text("utf-8"))
    assert drive["sensors"] == {"bumps": 1, "swerves": 0}
    assert [s["motion"] for s in drive["spots"]] == [["felt"]]
    start = coords["f000.jpg"][0]
    shown = [p for r in drive["route"] for p in r["line"]]
    shown += [s["at"] for s in drive["spots"]] + [e["at"] for e in drive["events"]]
    assert min(lat for _, lat in shown) - start > 190 / 111_195
