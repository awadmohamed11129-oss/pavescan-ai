"""The Defects page, driven through Streamlit, opened by URL.

`tests/test_deeplinks.py` proves the resolver. This proves the wiring: that the
parameter is read before the strip renders, that a bad one degrades to a caption
rather than an exception, and that a map popup only offers a link it can honour.

The page is reached with `switch_page` from the real entrypoint rather than
`AppTest.from_file` on the page itself. A page file run alone has no multipage
context, so the first `st.page_link` in `sidebar_nav` raises `KeyError:
'url_pathname'` before any of this code is reached -- which says nothing about
deep links.

These run the real page against the bundled drive, so they are slower than the
unit tests: one ONNX forward pass for the road mask, cached after the first.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTRYPOINT = REPO_ROOT / "app" / "dashboard.py"
DEFECTS_PAGE = "pages/2_Defects.py"
DEMO = REPO_ROOT / "data" / "demo" / "demo_scan"

STALE = "no frame in the shipped set"

pytestmark = pytest.mark.skipif(
    not (DEMO / "results.json").exists() or not (DEMO / "frames").is_dir(),
    reason="bundled demo scan not on disk",
)


def _shipped() -> set[str]:
    from app.stages import shipped_frames

    return shipped_frames(str(DEMO))


def _defects() -> list[dict]:
    return json.loads((DEMO / "results.json").read_text(encoding="utf-8"))["defects"]


@pytest.fixture(scope="module")
def addressable() -> tuple[int, str]:
    """An N whose frame shipped AND is not the frame the page opens on anyway.

    Both halves matter. Not 1, because the bundled drive ships 20 rendered
    frames out of 693 and the first twenty defects are all on frames that got
    none. And not the default frame either, or the test would pass just as
    happily if the parameter were ignored entirely.
    """
    from app.deeplinks import defect_to_frame

    shipped, defects = _shipped(), _defects()
    default = min(shipped)
    for n in range(1, len(defects) + 1):
        frame = defect_to_frame(defects, n, shipped)
        if frame and frame != default:
            return n, frame
    pytest.skip("every addressable defect is on the default frame")


def _open(defect: str | None = None) -> AppTest:
    at = AppTest.from_file(str(ENTRYPOINT), default_timeout=300)
    if defect is not None:
        at.query_params["defect"] = defect
    at.run()
    at.switch_page(DEFECTS_PAGE)
    at.run()
    return at


def _captions(at: AppTest) -> str:
    return " | ".join(c.value for c in at.caption)


class TestAGoodLinkOpensTheFrame:
    def test_the_parameter_chooses_the_frame(self, addressable):
        n, frame = addressable

        at = _open(str(n))

        assert not at.exception
        assert at.session_state["stage_frame"] == frame

    def test_and_says_nothing_about_stale_links(self, addressable):
        n, _ = addressable

        assert STALE not in _captions(_open(str(n)))

    def test_without_a_parameter_the_page_opens_on_the_first_frame(self):
        at = _open()

        assert not at.exception
        assert at.session_state["stage_frame"] == min(_shipped())


class TestBadLinksDegrade:
    @pytest.mark.parametrize("value", ["9999", "0", "one", "", "-1"])
    def test_never_raises_and_never_blanks(self, value):
        at = _open(value)

        assert not at.exception
        # Still showing a frame, just not the one that was asked for.
        assert at.session_state["stage_frame"] in _shipped()

    def test_out_of_range_says_so(self):
        assert STALE in _captions(_open("9999"))

    def test_a_real_defect_with_no_shipped_frame_is_treated_the_same(self):
        """N=1 is a genuine defect on the bundled drive and has no picture."""
        assert _defects()[0]["best_frame"] not in _shipped()

        at = _open("1")

        assert not at.exception
        assert STALE in _captions(at)


class TestPopupLinksAreHonoured:
    """A popup may only offer "Open this defect" for a frame that exists.

    385 defects sit on 693 frames, and 20 of those frames ship rendered. Linking
    every marker would send most readers to the stale-link caption, which is a
    broken link wearing a friendly label.
    """

    def test_link_offered_for_a_shipped_frame(self, addressable):
        from app.map_build import _popup_html

        n, frame = addressable
        html = _popup_html(
            {"filename": frame, "class_name": "Pothole", "_defect_n": n},
            None,
            None,
            {frame},
        )

        assert f"?defect={n}" in html
        # Without target="_top" the whole app loads inside the map's iframe.
        assert 'target="_top"' in html

    def test_no_link_when_the_frame_never_shipped(self):
        from app.map_build import _popup_html

        html = _popup_html(
            {"filename": "f00000.jpg", "class_name": "Pothole", "_defect_n": 1},
            None,
            None,
            set(),
        )

        assert "?defect=" not in html
        assert "Open this defect" not in html

    def test_no_link_on_the_photo_upload_path(self):
        """Uploaded photos are not a drive, so no defect has a position."""
        from app.map_build import _popup_html

        html = _popup_html(
            {"filename": "upload.jpg", "class_name": "Pothole"},
            None,
            None,
            {"upload.jpg"},
        )

        assert "Open this defect" not in html


def test_every_addressable_defect_really_resolves():
    """Whatever N the map hands out has to work when it is clicked.

    The popup and the page use the same two functions, so this is really a
    check that the shipped set they each ask for is the same set.
    """
    from app.deeplinks import defect_to_frame

    shipped, defects = _shipped(), _defects()
    addressable = [
        n for n in range(1, len(defects) + 1) if defect_to_frame(defects, n, shipped)
    ]

    assert addressable, "no defect on the bundled drive is addressable at all"
    assert all(defect_to_frame(defects, n, shipped) in shipped for n in addressable)
