"""Train one manhole-judge configuration across several seeds and print the
median result, so an experiment is judged on its recipe rather than on one
lucky draw.

Measured 2026-08-23: the same recipe swings 10-12 flagged covers and 7-11
damage false positives across seeds 42/43/44. Single-run comparisons between
configurations are therefore noise, and every row in the ledger comes from
this driver.

Run:
  python scripts/sweep_manhole_experiment.py --label E2-synth-hard \
      --scan data/scans/baseline_404a -- --synth-hard --balance
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
PY = sys.executable


def _run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--scan", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument(
        "--keep", type=Path, default=None, help="save the median model here"
    )
    ap.add_argument("train_args", nargs="*", help="flags passed to the trainer")
    args = ap.parse_args()

    crop = (
        "wide"
        if "--crop-mode" in args.train_args and "wide" in args.train_args
        else "square"
    )
    out_dir = project_root / "models" / "exp"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        model = out_dir / f"{args.label}_s{seed}.pt"
        _run(
            [
                PY,
                str(project_root / "scripts" / "train_manhole_judge.py"),
                "--scan",
                str(args.scan),
                "--out",
                str(model),
                "--seed",
                str(seed),
                *args.train_args,
            ]
        )
        summary = (
            _run(
                [
                    PY,
                    str(project_root / "scripts" / "eval_manhole_judge.py"),
                    "--scan",
                    str(args.scan),
                    "--judge",
                    str(model),
                    "--crop-mode",
                    crop,
                    "--label",
                    f"{args.label}-s{seed}",
                    "--json",
                ]
            )
            .strip()
            .splitlines()[-1]
        )
        row = json.loads(summary)
        row["model"] = str(model)
        rows.append(row)
        print(
            f"  seed {seed}: covers {row['covers_flagged']}/{row['covers_total']}"
            f"  holdout {row['holdout_flagged']}/{row['holdout_total']}"
            f"  damage_FP {row['damage_flagged']}  max_damage {row['max_damage']}"
        )

    med = {
        "label": args.label,
        "seeds": args.seeds,
        "covers_med": statistics.median(r["covers_flagged"] for r in rows),
        "covers_range": [
            min(r["covers_flagged"] for r in rows),
            max(r["covers_flagged"] for r in rows),
        ],
        "holdout_med": statistics.median(r["holdout_flagged"] for r in rows),
        "damage_fp_med": statistics.median(r["damage_flagged"] for r in rows),
        "damage_fp_range": [
            min(r["damage_flagged"] for r in rows),
            max(r["damage_flagged"] for r in rows),
        ],
        "max_damage_med": statistics.median(r["max_damage"] for r in rows),
        "clean_runs": sum(1 for r in rows if r["damage_flagged"] == 0),
    }
    print(json.dumps(med))


if __name__ == "__main__":
    main()
