"""The sidebar must not offer a page that is not there, or hide one that is.

`app/nav.py` defines the navigation by hand because Streamlit's built-in
`pages/` nav labels every entry from its filename. Hand-written means it can go
stale in two directions, and the round-8 redesign moved four pages at once:

  * a link to a page that has been archived renders and then 404s on click;
  * a page added to `app/pages/` without a nav entry is invisible, because
    `client.showSidebarNavigation = false` means nothing lists it automatically.

`tests/test_evidence_page.py` already pins Evidence to the last slot. This pins
the rest of the list to the filesystem.
"""

from pathlib import Path

from app.nav import _PAGES

REPO_ROOT = Path(__file__).resolve().parent.parent
APP = REPO_ROOT / "app"


def test_every_nav_entry_points_at_a_file_that_exists():
    missing = [path for path, _, _ in _PAGES if not (APP / path).exists()]

    assert not missing, f"the sidebar links to pages that do not exist: {missing}"


def test_every_page_in_the_pages_folder_is_in_the_nav():
    """An unlisted page is unreachable, not merely unlisted.

    Streamlit's own navigation is switched off, so `app/pages/` is not a source
    of links -- `_PAGES` is. A file dropped in there with no entry here can only
    be reached by typing its URL.
    """
    on_disk = {f"pages/{p.name}" for p in (APP / "pages").glob("*.py")}
    in_nav = {path for path, _, _ in _PAGES}

    assert on_disk <= in_nav, f"pages exist but are unreachable: {on_disk - in_nav}"


def test_the_entry_point_is_first_and_is_dashboard():
    """A PreToolUse hook enforces launching dashboard.py; the nav must agree."""
    assert _PAGES[0][0] == "dashboard.py"


def test_archived_pages_are_out_of_the_pages_folder():
    """A leading underscore does not hide a page from Streamlit.

    `script_runner._mpa_v1` filters only dot-prefixed files and `__init__.py`,
    so the only thing that actually hides an archived page is moving it out of
    `app/pages/`. This is the assertion that the round-8 archive move stuck.
    """
    archived = {p.name for p in (APP / "_archive").glob("*.py")}
    still_live = {p.name for p in (APP / "pages").glob("*.py")}

    assert not (archived & still_live), (
        f"archived and live copies of the same page exist: {archived & still_live}"
    )
    assert {"_1_Upload.py", "_2_Detection.py", "_3_Map.py", "_5_Scans.py"} <= archived


def test_no_nav_label_is_a_filename():
    """The whole reason nav.py exists is that filenames make bad labels."""
    for path, label, _ in _PAGES:
        assert label != Path(path).stem
        assert "_" not in label
