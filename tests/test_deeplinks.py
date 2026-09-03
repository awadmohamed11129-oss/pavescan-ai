"""`?defect=N` has to survive a stranger editing the URL.

The whole point of the parameter is that it gets pasted into a chat, so every
way it can arrive wrong is a real case, not a defensive-programming exercise:
truncated, off the end of the list, pointing at a defect whose frame was never
shipped, or typed by hand as `?defect=one`. None of those may raise, and none
may render a blank page.
"""

from app.deeplinks import (
    DEFECTS_PAGE,
    defect_href,
    defect_to_frame,
    frame_to_defect,
    page_slug,
)

# Three defects on two frames: the middle pair share f00002, which is the case
# that makes the frame alone useless as an identifier.
DEFECTS = [
    {"best_frame": "f00001.jpg", "class_name": "Pothole"},
    {"best_frame": "f00002.jpg", "class_name": "Alligator_Crack"},
    {"best_frame": "f00002.jpg", "class_name": "Longitudinal_Crack"},
    {"best_frame": "f00003.jpg", "class_name": "Transverse_Crack"},
]
SHIPPED = {"f00001.jpg", "f00002.jpg"}


class TestDefectToFrame:
    def test_n_is_one_based(self):
        assert defect_to_frame(DEFECTS, 1) == "f00001.jpg"
        assert defect_to_frame(DEFECTS, 2) == "f00002.jpg"

    def test_arrives_from_a_url_as_a_string(self):
        assert defect_to_frame(DEFECTS, "1") == "f00001.jpg"
        assert defect_to_frame(DEFECTS, " 2 ") == "f00002.jpg"

    def test_zero_is_not_a_defect(self):
        """1-based means there is no defect 0, and 0 must not mean the last."""
        assert defect_to_frame(DEFECTS, 0) is None

    def test_negative_does_not_index_from_the_end(self):
        assert defect_to_frame(DEFECTS, -1) is None

    def test_past_the_end(self):
        assert defect_to_frame(DEFECTS, 9999) is None

    def test_not_an_integer(self):
        for junk in ("one", "", "1.5", "1;drop", None, 2.0, [1]):
            assert defect_to_frame(DEFECTS, junk) is None, junk

    def test_true_is_not_defect_one(self):
        """`True == 1` in Python, and a URL should not be able to exploit it."""
        assert defect_to_frame(DEFECTS, True) is None

    def test_frame_that_was_never_shipped(self):
        """Valid N, real defect, no picture on disk -- still unaddressable."""
        assert defect_to_frame(DEFECTS, 4) == "f00003.jpg"
        assert defect_to_frame(DEFECTS, 4, SHIPPED) is None

    def test_shipped_none_skips_the_check(self):
        assert defect_to_frame(DEFECTS, 4, None) == "f00003.jpg"

    def test_empty_defect_list(self):
        assert defect_to_frame([], 1) is None

    def test_defect_with_no_frame_recorded(self):
        assert defect_to_frame([{"class_name": "Pothole"}], 1) is None
        assert defect_to_frame([{"best_frame": ""}], 1) is None


class TestFrameToDefect:
    def test_returns_the_first_defect_on_the_frame(self):
        """Several defects share a frame; the earliest row is the stable pick."""
        assert frame_to_defect(DEFECTS, "f00002.jpg") == 2

    def test_frame_with_nothing_on_it(self):
        assert frame_to_defect(DEFECTS, "f09999.jpg") is None

    def test_no_frame(self):
        assert frame_to_defect(DEFECTS, None) is None
        assert frame_to_defect(DEFECTS, "") is None

    def test_round_trip(self):
        """frame -> N -> frame lands back on the same frame, for every frame."""
        for frame in {d["best_frame"] for d in DEFECTS}:
            n = frame_to_defect(DEFECTS, frame)
            assert n is not None
            assert defect_to_frame(DEFECTS, n) == frame

    def test_round_trip_from_n_is_not_always_the_same_n(self):
        """N -> frame -> N collapses to the first defect sharing that frame.

        Defect 3 shares f00002.jpg with defect 2, so the link written back for
        it says 2. That is intended -- the strip addresses frames, not defects --
        and it is pinned here so nobody later reads it as a bug.
        """
        frame = defect_to_frame(DEFECTS, 3)
        assert frame == "f00002.jpg"
        assert frame_to_defect(DEFECTS, frame) == 2


class TestHref:
    def test_slug_drops_the_ordering_prefix_and_extension(self):
        assert page_slug("pages/2_Defects.py") == "Defects"
        assert page_slug("pages/10_Thing.py") == "Thing"
        assert page_slug("dashboard.py") == "dashboard"

    def test_slug_tracks_the_real_page(self):
        """If the page is renamed this constant has to move with it."""
        assert DEFECTS_PAGE == "pages/2_Defects.py"

    def test_href_is_root_relative(self):
        """Never a host: the same build serves localhost, a VPS and the cloud."""
        assert defect_href(7) == "/Defects?defect=7"
        assert "://" not in defect_href(7)

    def test_href_honours_a_base_url_path(self):
        assert defect_href(7, "/pavescan/") == "/pavescan/Defects?defect=7"
        assert defect_href(7, "pavescan") == "/pavescan/Defects?defect=7"


def test_the_page_file_the_link_points_at_exists():
    from pathlib import Path

    app = Path(__file__).resolve().parent.parent / "app"
    assert (app / DEFECTS_PAGE).exists()
