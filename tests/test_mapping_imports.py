"""Import-cost guards for src.mapping.

osmnx is a real runtime dependency, but it is only ever needed by the one
function that talks to OpenStreetMap. If it drifts up to module scope, the
app's boot, the bundled demo and the photo-upload path all start paying for
osmnx -> geopandas -> pyogrio on every page load, to render a report that has
nothing to do with streets.

These must run in a subprocess. By the time pytest reaches this file other
tests have already imported half the world, so an in-process
`"osmnx" in sys.modules` check would be vacuous.

Modelled on tests/test_detection_imports.py, which guards the same property
for ultralytics/torch.
"""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STREETS = REPO / "src" / "mapping" / "streets.py"

# osmnx pulls geopandas and networkx with it, so all three are the tell.
HEAVY = ("osmnx", "networkx", "geopandas", "torch")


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


def _imports_heavy(module: str) -> str:
    return _probe(
        f"import sys, {module}; print(sorted(m for m in {HEAVY!r} if m in sys.modules))"
    )


def test_streets_import_does_not_load_osmnx():
    """`import src.mapping.streets` must cost nothing but stdlib and our own code."""
    out = _imports_heavy("src.mapping.streets")
    assert out == "[]", f"src.mapping.streets pulled a heavy dep at import: {out}"


def test_mapping_package_import_does_not_load_osmnx():
    """The package __init__ is on the app's boot path via the Map page."""
    out = _imports_heavy("src.mapping")
    assert out == "[]", f"src.mapping pulled a heavy dep at import: {out}"


def test_segments_import_stays_dependency_free():
    """4_Report.py imports this module to score a precomputed scan.

    streets.py depends on segments.py, never the other way round; this pins
    that direction.
    """
    out = _imports_heavy("src.reporting.segments")
    assert out == "[]", f"src.reporting.segments pulled a heavy dep at import: {out}"


def test_osmnx_is_only_imported_lazily():
    """Every osmnx/networkx/shapely import in streets.py is inside a function."""
    src = STREETS.read_text(encoding="utf-8")
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import osmnx", "from osmnx", "from shapely")):
            assert line.startswith("    "), f"module-scope import: {line!r}"
        if stripped.startswith(("import networkx", "from networkx")):
            # The only permitted networkx mention is the TYPE_CHECKING block,
            # which `from __future__ import annotations` keeps unevaluated.
            assert line.startswith("    "), f"module-scope import: {line!r}"


def test_streets_uses_postponed_annotations():
    """Functions are annotated `-> MultiDiGraph` while networkx stays deferred.

    Without `from __future__ import annotations` the TYPE_CHECKING import
    would leave those annotations unresolvable at def time on an interpreter
    that evaluates them eagerly.
    """
    src = STREETS.read_text(encoding="utf-8")
    assert "from __future__ import annotations" in src
    assert "if TYPE_CHECKING:" in src

    from src.mapping import streets

    assert streets._fetch_graph.__annotations__["return"] == "MultiDiGraph"
