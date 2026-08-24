"""Measure what the app pays at import time, per user-facing path.

Every scenario runs in a FRESH subprocess, so nothing is warm in the interpreter
and the numbers are comparable across runs. The OS file cache is still warm —
true cold-disk numbers aren't reproducible on Windows — so treat these as
"fresh process, warm disk" and compare them only against each other.

The import lists are not hand-copied. Each scenario names real source files and
the module-scope imports are extracted from them with `ast`, so when a page's
imports change the benchmark follows automatically.

Run from the repo root:
    .venv/Scripts/python.exe scripts/bench_startup.py
    .venv/Scripts/python.exe scripts/bench_startup.py --repeats 5 --out deploy/bench/baseline.json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

# Normally scripts/bench_startup.py -> repo root is one level up. PAVESCAN_REPO
# lets the harness be validated from outside the tree before it is committed.
REPO_ROOT = Path(
    os.environ.get("PAVESCAN_REPO", Path(__file__).resolve().parent.parent)
).resolve()

# Each scenario is the set of source files whose module-scope imports a user
# actually pays for on that path. The demo click lands on Map (dashboard.py's
# "See it in action" button does st.switch_page("pages/3_Map.py")), and Report
# is one sidebar click further on.
SCENARIOS: dict[str, dict] = {
    "boot": {
        "files": ["app/dashboard.py"],
        "what": "bare app boot — what dashboard.py imports at module scope",
    },
    # Streamlit executes only the page you navigate to, so the demo click itself
    # pays for dashboard + Map. Report is a separate, later click and is measured
    # separately rather than folded in.
    "demo_map": {
        "files": ["app/dashboard.py", "app/pages/3_Map.py"],
        "what": "the demo click — dashboard, then the Map page it lands on",
    },
    "demo_report": {
        "files": ["app/dashboard.py", "app/pages/3_Map.py", "app/pages/4_Report.py"],
        "what": "demo click, then on to the Report page",
    },
    "detect": {
        "files": [
            "app/dashboard.py",
            "app/pages/1_Upload.py",
            "app/pages/2_Detection.py",
        ],
        "what": "upload + detect — the real inference path",
        "extra": "from src.detection.model import load_model; load_model()",
    },
    "weights_hash": {
        "files": [],
        "what": "one list_missing_or_invalid() call (runs per Streamlit rerun)",
        "extra": (
            "from scripts.fetch_weights import list_missing_or_invalid; "
            "list_missing_or_invalid()"
        ),
    },
}

# Absence of these on a path is the whole point of the exercise.
ML_MODULES = ("torch", "ultralytics", "onnxruntime")


def module_scope_imports(path: Path) -> list[str]:
    """Return the module-scope import statements of a source file, as source.

    Only top-level nodes: an import inside a function or an `if` block is
    deferred by design and is not part of what the path costs up front.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = ", ".join(a.name for a in node.names)
            out.append(f"from {node.module} import {names}")
    return out


def build_probe(scenario: dict) -> str:
    """The program run in the child process: time the imports, report peak RSS."""
    statements: list[str] = []
    for rel in scenario["files"]:
        statements.extend(module_scope_imports(REPO_ROOT / rel))
    if scenario.get("extra"):
        statements.append(scenario["extra"])

    # Streamlit page files import streamlit and call st.set_page_config at module
    # scope; outside a script-run context that only emits a warning, but any
    # import that legitimately fails (a page importing a sibling app module by a
    # path we don't reproduce) is recorded rather than silently skipped.
    body = "\n".join(
        f"try:\n    {s}\nexcept Exception as exc:\n    failed.append({s!r} + ' -> ' + repr(exc))"
        for s in statements
    )

    return f"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, {str(REPO_ROOT)!r})
failed = []


def peak_rss_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        # peak_wset is Windows-only; elsewhere fall back to getrusage, which is
        # what the Linux container and the Oracle ARM box will use.
        peak = getattr(mi, "peak_wset", None)
        if peak is not None:
            return peak / 1048576
    except Exception:
        pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes, macOS bytes.
        return ru / 1024 if sys.platform != "darwin" else ru / 1048576
    except Exception:
        return -1.0


t0 = time.perf_counter()
{body}
elapsed = time.perf_counter() - t0

print("@@BENCH@@" + json.dumps({{
    "seconds": elapsed,
    "peak_rss_mb": peak_rss_mb(),
    "modules": len(sys.modules),
    "ml_loaded": sorted(m for m in {ML_MODULES!r} if m in sys.modules),
    "statements": {len(statements)},
    "failed": failed,
}}))
"""


def run_once(scenario: dict) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", build_probe(scenario)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("@@BENCH@@"):
            return json.loads(line[len("@@BENCH@@") :])
    raise RuntimeError(
        f"probe produced no result (exit {proc.returncode})\n"
        f"stdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
    )


def median(values: list[float]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, help="write JSON here")
    ap.add_argument("--only", help="run a single scenario by name")
    ap.add_argument(
        "--label", default="", help="tag for the run, e.g. 'baseline' or 'after'"
    )
    args = ap.parse_args()

    names = [args.only] if args.only else list(SCENARIOS)
    results = {}

    print(f"python {sys.version.split()[0]}  repo {REPO_ROOT}")
    print(
        f"{'scenario':<14}{'best s':>9}{'worst s':>9}"
        f"{'peak RSS':>12}{'modules':>9}  ML stack loaded"
    )
    print("-" * 78)

    for name in names:
        scenario = SCENARIOS[name]
        runs = [run_once(scenario) for _ in range(args.repeats)]
        times = [r["seconds"] for r in runs]
        # Report the minimum as the headline. Other work on the machine can only
        # ever ADD wall-clock time, so under contention the fastest run is the
        # least contaminated estimate of the real cost. median/max are kept so
        # the spread stays visible rather than hidden behind a single number.
        rec = {
            "what": scenario["what"],
            "seconds": round(min(times), 3),
            "seconds_median": round(median(times), 3),
            "seconds_max": round(max(times), 3),
            "peak_rss_mb": round(median([r["peak_rss_mb"] for r in runs]), 1),
            "modules": runs[-1]["modules"],
            "ml_loaded": runs[-1]["ml_loaded"],
            "failed": runs[-1]["failed"],
            "repeats": args.repeats,
        }
        results[name] = rec
        print(
            f"{name:<14}{rec['seconds']:>9.2f}{rec['seconds_max']:>9.2f}"
            f"{rec['peak_rss_mb']:>10.0f} MB"
            f"{rec['modules']:>9}  {', '.join(rec['ml_loaded']) or 'none'}"
        )
        for f in rec["failed"]:
            print(f"    ! {f}")

    payload = {
        "label": args.label,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "results": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
