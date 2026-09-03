"""The Route map opens on one stretch, and has to pick the right one.

The bundled drive is six stretches with one orphan frame between two of the
jumps, so the two easy mistakes are counting the orphan as a stretch and
reporting the wrong length for the one the map opens on. Both are pinned here,
against the real scan as well as against synthetic coordinates.
"""

import json
from pathlib import Path

import pytest

from app.route_focus import Stretch, _run_length_m, bounds_of, longest_stretch

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"

# One step of northward driving, comfortably inside the 50 m gap `split_runs`
# cuts on -- at 100 m per step every frame would land in a run of its own and
# the fixtures would be testing the splitter's failure mode instead of this.
_STEP = 0.0003
_STEP_M = 33.36


def _line(prefix: str, start_lat: float, lon: float, n: int) -> dict:
    return {f"{prefix}{i:03d}.jpg": (start_lat + i * _STEP, lon) for i in range(n)}


class TestLongestStretch:
    def test_a_drive_that_never_stopped_has_no_stretches(self):
        """One run is not "1 of 1"; it is just the drive."""
        assert longest_stretch(_line("a", 43.7, -79.2, 5)) is None

    def test_no_coords(self):
        assert longest_stretch({}) is None

    def test_picks_the_longer_of_two(self):
        coords = _line("a", 43.70, -79.20, 3) | _line("b", 43.90, -79.30, 8)
        stretch = longest_stretch(coords)

        assert stretch is not None
        assert stretch.total == 2
        assert stretch.frames == set(_line("b", 43.90, -79.30, 8))
        assert stretch.length_m == pytest.approx(7 * _STEP_M, rel=0.01)

    def test_the_longest_is_not_always_the_first(self):
        coords = _line("a", 43.70, -79.20, 9) | _line("b", 43.90, -79.30, 3)
        assert longest_stretch(coords).index == 0

        coords = _line("a", 43.70, -79.20, 3) | _line("b", 43.90, -79.30, 9)
        assert longest_stretch(coords).index == 1

    def test_an_orphan_frame_counts_as_a_stretch_but_never_wins(self):
        """A single frame has position and no extent, so it cannot be focused."""
        coords = (
            _line("a", 43.70, -79.20, 4)
            | {"orphan.jpg": (43.80, -79.25)}
            | _line("b", 43.90, -79.30, 2)
        )
        stretch = longest_stretch(coords)

        assert stretch.total == 3
        assert "orphan.jpg" not in stretch.frames
        assert stretch.index == 0

    def test_every_run_a_single_frame_gives_nothing_to_open_on(self):
        coords = {
            "a.jpg": (43.70, -79.20),
            "b.jpg": (43.80, -79.25),
            "c.jpg": (43.90, -79.30),
        }
        assert longest_stretch(coords) is None

    def test_frames_with_no_fix_are_ignored(self):
        coords = _line("a", 43.70, -79.20, 3) | {"nofix.jpg": (None, None)}
        coords |= _line("b", 43.90, -79.30, 6)

        stretch = longest_stretch(coords)
        assert "nofix.jpg" not in stretch.frames


class TestCaption:
    def test_says_one_of_n_and_the_length(self):
        s = Stretch(index=0, total=6, length_m=1440.2, frames=frozenset({"a"}))
        assert s.caption == "1 of 6 stretches, 1,440 m"

    def test_never_prints_the_index(self):
        """The reader is told they see one of six, not which one it is.

        Which stretch it happens to be is not a fact they can act on, and the
        page's rule is at most one number that a stranger has to hold.
        """
        s = Stretch(index=4, total=6, length_m=733.2, frames=frozenset({"a"}))
        assert s.caption.startswith("1 of 6")


class TestBounds:
    def test_two_distinct_points(self):
        coords = {"a.jpg": (43.70, -79.30), "b.jpg": (43.90, -79.20)}
        assert bounds_of(frozenset(coords), coords) == [
            [43.70, -79.30],
            [43.90, -79.20],
        ]

    def test_one_point_has_no_extent(self):
        coords = {"a.jpg": (43.70, -79.30)}
        assert bounds_of(frozenset(coords), coords) is None

    def test_identical_points_have_no_extent(self):
        coords = {"a.jpg": (43.7, -79.3), "b.jpg": (43.7, -79.3)}
        assert bounds_of(frozenset(coords), coords) is None

    def test_unknown_frames_are_skipped(self):
        coords = {"a.jpg": (43.70, -79.30), "b.jpg": (43.90, -79.20)}
        assert bounds_of(frozenset({"a.jpg", "ghost.jpg"}), coords) is None


@pytest.mark.skipif(not DEMO.exists(), reason="bundled demo scan not on disk")
class TestAgainstTheBundledDrive:
    @staticmethod
    def _coords():
        from src.video import jobs

        _, coords = jobs.rehydrate(json.loads(DEMO.read_text(encoding="utf-8")))
        return coords

    def test_six_stretches_and_the_longest_is_the_first(self):
        stretch = longest_stretch(self._coords())

        assert stretch.total == 6
        assert stretch.index == 0
        assert stretch.length_m == pytest.approx(1440.2, abs=0.5)
        assert stretch.caption == "1 of 6 stretches, 1,440 m"

    def test_the_stretches_sum_to_the_scored_route_length(self):
        """3,571 m is the canonical figure the report and the PDF both print.

        If splitting the drive into stretches did not add back up to it, one of
        the two definitions of "the drive" would be wrong.
        """
        from src.reporting.segments import split_runs

        coords = self._coords()
        total = sum(_run_length_m(run, coords) for run in split_runs(coords))

        assert total == pytest.approx(3571.4, abs=0.5)

    def test_the_focus_bounds_are_a_small_box_not_the_whole_drive(self):
        """The reason this feature exists: the opening view has to be legible."""
        coords = self._coords()
        stretch = longest_stretch(coords)
        (min_lat, min_lon), (max_lat, max_lon) = bounds_of(stretch.frames, coords)

        # The whole drive spans a ~12 x 7 km box; one stretch is far smaller.
        assert max_lat - min_lat < 0.02
        assert max_lon - min_lon < 0.02
