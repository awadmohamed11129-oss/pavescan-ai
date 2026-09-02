"""The bundled demo's OSM street graphs are committed, and stay committed.

A cold cache means the first Report render either waits about 94 seconds on
Overpass or falls open to chainage labels. On a fresh server the person paying
that cost is the first visitor, which for a recruiter link is the only visitor
that matters. The six graphs the demo drives through total 0.3 MB, so they ship
with the code.

`.gitignore` still excludes the directory's contents -- a real scan's cache can
run to hundreds of files -- and re-includes exactly these six by name. That
arrangement is fragile in one specific way: git cannot re-include a file whose
parent DIRECTORY is excluded, so `data/osm_cache/` with a trailing slash makes
every negation under it silently inert and `git add` quietly refuses. The
pattern has to stay `data/osm_cache/*`. These tests fail loudly if any of that
is undone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "osm_cache"
DEMO_SCAN = REPO_ROOT / "data" / "demo" / "demo_scan"

# The bboxes the demo scan's six contiguous runs resolve to.
DEMO_GRAPHS = (
    "28e14faafa6dcbff",
    "947f4f6c3fc4bdc2",
    "a0d0bf184353f28a",
    "b1dc4edbff3f4302",
    "de54500090f81285",
    "e3feb078757bb549",
)


def test_every_demo_graph_is_on_disk():
    missing = [n for n in DEMO_GRAPHS if not (CACHE_DIR / f"{n}.graphml").exists()]
    assert not missing, f"demo OSM cache is incomplete: {missing}"


def test_the_whole_demo_cache_is_small_enough_to_ship():
    """0.3 MB. If this ever grows a lot, the trade stops being obvious."""
    total = sum((CACHE_DIR / f"{n}.graphml").stat().st_size for n in DEMO_GRAPHS)
    assert total < 2_000_000, f"demo OSM cache is {total} bytes"


def test_gitignore_excludes_the_contents_not_the_directory():
    """`data/osm_cache/` would make every negation below it inert."""
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    patterns = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]

    assert "data/osm_cache/*" in patterns
    assert "data/osm_cache/" not in patterns
    for name in DEMO_GRAPHS:
        assert f"!data/osm_cache/{name}.graphml" in patterns


def test_the_demo_names_its_streets_with_the_network_switched_off():
    """The gate that actually matters: a fresh server never calls Overpass."""
    pytest.importorskip("osmnx")

    from src.mapping.streets import segments_by_street
    from src.video.jobs import rehydrate

    results = json.loads((DEMO_SCAN / "results.json").read_text(encoding="utf-8"))
    _, coords = rehydrate(results)

    segments = segments_by_street(
        {"defects": results["defects"], "coords": coords},
        cache_dir=CACHE_DIR,
        allow_network=False,
    )

    assert segments, "the committed cache did not cover the demo route"
    assert all(s.name for s in segments)
