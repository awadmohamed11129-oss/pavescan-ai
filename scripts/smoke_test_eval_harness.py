"""Smoke test — eval harness self-comparison (old vs the SAME old detector).

Runs scripts/eval_old_vs_new.py with --new pointing at the old detector on a
few held-out images. A correct harness must report perfect agreement:
identical per-class counts, zero unmatched boxes, zero verdict changes.

Run: python scripts/smoke_test_eval_harness.py   (exit 0 = pass; ~1-2 min CPU)
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
OLD_DET = project_root / "models" / "pavescan_rdd2022.pt"
IMAGE_DIRS = [
    str(project_root / "data" / "raw" / "user_phase_a"),
    str(project_root.parent / "datasets" / "crack-seg" / "images" / "test"),
]

failures = []


def check(condition: bool, message: str) -> None:
    status = "ok " if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        failures.append(message)


with tempfile.TemporaryDirectory() as tmp:
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "eval_old_vs_new.py"),
        "--old",
        str(OLD_DET),
        "--new",
        str(OLD_DET),
        "--images",
        *IMAGE_DIRS,
        "--limit",
        "3",
        "--imgsz",
        "640",
        "--out",
        tmp,
    ]
    print("== running harness in self-comparison mode ==")
    proc = subprocess.run(
        cmd, capture_output=True, text=True, cwd=project_root, check=False
    )
    print(proc.stdout[-1500:])
    check(
        proc.returncode == 0,
        f"harness exited 0 (got {proc.returncode}; {proc.stderr[-400:]})",
    )

    out_dirs = list(Path(tmp).glob("eval_old_vs_new_*"))
    check(len(out_dirs) == 1, f"exactly one output dir written ({len(out_dirs)})")
    if not out_dirs:
        sys.exit(1)
    results = json.loads((out_dirs[0] / "results.json").read_text())
    report = (out_dirs[0] / "report.md").read_text(encoding="utf-8")

    print("== self-comparison must be perfect agreement ==")
    l1, l2 = results["level1"], results["level2"]
    check(results["settings"]["images_evaluated"] == 3, "3 images evaluated")
    check(l1["per_class"]["old"] == l1["per_class"]["new"], "per-class stats identical")
    check(
        l1["matching"]["matched_diff_class"] == 0
        and l1["matching"]["old_only"] == 0
        and l1["matching"]["new_only"] == 0,
        f"all boxes matched same-class ({l1['matching']})",
    )
    check(l2["verdict_changed_count"] == 0, "zero verdict changes")
    check(
        l2["priority_totals"]["old"] == l2["priority_totals"]["new"],
        "priority totals identical",
    )
    check(
        "Level 2" in report and "Honesty note" in report,
        "report.md has both levels + honesty note",
    )
    sidebysides = list(out_dirs[0].glob("changed_*.jpg"))
    check(len(sidebysides) == 0, "no side-by-sides written when nothing changed")

print()
if failures:
    print(f"SMOKE TEST FAILED — {len(failures)} failure(s)")
    sys.exit(1)
print("SMOKE TEST PASSED — eval harness reports perfect self-agreement")
