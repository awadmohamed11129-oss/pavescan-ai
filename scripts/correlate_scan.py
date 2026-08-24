"""Run the correlation test: PaveScan segment PCI vs the City's capital plan.

Reads a completed scan, cuts it into per-segment PCI, labels each segment with
what the City of Toronto was doing to that block around the drive date, and
reports whether PaveScan ranks the road the way the capital plan does.

    python scripts/correlate_scan.py path/to/scan_20260815-072223_404a

Segmentation is owned by src.reporting.segments -- this script never reimplements
it. The drive date comes from the dashcam's own clip filenames unless overridden.
"""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reporting.segments import build_chainage, segment_pci, unplaceable_defects
from src.validation.ground_truth import load_projects
from src.validation.matching import (
    DEFAULT_BUFFER_M,
    driven_length_m,
    frames_to_points,
    label_segments,
    match_projects_to_route,
    route_geometry,
)
from src.validation.stats import (
    PERMUTATION_ROUNDS,
    PROTOCOL_SEGMENT_LEN_M,
    RENEWED,
    SCHEDULED,
    aggregate_to_projects,
    correlation_report,
    permutation_auc,
)
from src.validation.synthetic import MODE_TARGET_AUC, synthetic_projects

# Which PCI scorer produced the numbers is part of the result, not trivia: the
# app's default scorer changes, and an AUC filed without naming its scorer cannot
# be reproduced later. Detected rather than assumed so this script keeps working
# either side of that change.
_PCI_PARAMS = inspect.signature(segment_pci).parameters
PCI_METHOD_SUPPORTED = "method" in _PCI_PARAMS
APP_DEFAULT_PCI_METHOD = (
    _PCI_PARAMS["method"].default if PCI_METHOD_SUPPORTED else "legacy"
)

BANNER = (
    "*** SYNTHETIC GROUND TRUTH - harness self-test, NOT a result about any road ***"
)

# "CH1-20260815-072223.TS" -> the dashcam's recording stamp.
_CLIP_STAMP_RE = re.compile(r"(\d{8})-\d{6}")


def drive_date_from_manifest(manifest_path: Path) -> dt.date | None:
    """Recording date, read from the first clip's filename.

    NOT manifest['created_at'] -- that is when the scan was processed, which on
    the Scarborough scan is three days after the drive. Three days is enough to
    move a block across a construction boundary and flip its label, so the only
    trustworthy date in a scan is the one the dashcam stamped into the clip name.
    """
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for clip in manifest.get("clips", []):
        match = _CLIP_STAMP_RE.search(str(clip.get("name", "")))
        if match:
            try:
                # Basic ISO form: fromisoformat parses YYYYMMDD and rejects an
                # impossible date, which strptime would too -- but without
                # dragging a naive datetime through a date-only question.
                return dt.date.fromisoformat(match.group(1))
            except ValueError:
                continue
    return None


def load_scan(results_path: Path) -> tuple[dict, list[dict]]:
    """results.json -> (ordered {frame_file: (lat, lon)}, defects)."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    coords = {f["file"]: (f.get("lat"), f.get("lon")) for f in data["frames"]}
    return coords, data.get("defects", [])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scan_dir",
        nargs="?",
        help="a scan directory (holding results.json and manifest.json)",
    )
    parser.add_argument(
        "--results", help="path to results.json, if not using a scan directory"
    )
    parser.add_argument(
        "--drive-date",
        help="date the footage was recorded (YYYY-MM-DD); "
        "defaults to the stamp in the scan's clip filenames",
    )
    parser.add_argument(
        "--segment-len-m",
        type=float,
        default=PROTOCOL_SEGMENT_LEN_M,
        help=f"pre-registered at {PROTOCOL_SEGMENT_LEN_M:.0f} m; "
        "changing it after seeing the ground truth invalidates the test",
    )
    parser.add_argument("--buffer-m", type=float, default=DEFAULT_BUFFER_M)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--level", choices=["project", "segment"], default="project")
    parser.add_argument("--out", default=None, help="write labelled segments to CSV")
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="also sweep segment length and report how the verdict moves",
    )
    parser.add_argument(
        "--dry-run",
        choices=sorted(MODE_TARGET_AUC),
        default=None,
        help="replace the City's data with ground truth we planted, to prove "
        "the harness reports what it is given. Produces NO evidence about any "
        "road: 'agree' derives its labels from the very PCI it then scores",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="dry-run nuisance seed (street names, project ids, row order); "
        "it must never move the planted result",
    )
    parser.add_argument(
        "--permutation",
        type=int,
        default=0,
        metavar="N",
        help=f"negative control: reshuffle the labels N times (try "
        f"{PERMUTATION_ROUNDS}) and report what chance alone scores",
    )
    parser.add_argument(
        "--pci-method",
        choices=["density", "legacy"],
        default=None,
        help="scorer to run; defaults to whatever the app ships. The other one "
        "is a labelled robustness check, never an alternative headline",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not args.scan_dir and not args.results:
        parser.error("give a scan directory, or --results")
    scan_dir = Path(args.scan_dir) if args.scan_dir else None
    results_path = Path(args.results) if args.results else scan_dir / "results.json"
    if not results_path.exists():
        parser.error(f"no results.json at {results_path}")

    if args.drive_date:
        drive_date = dt.date.fromisoformat(args.drive_date)
        date_source = "--drive-date"
    else:
        manifest = (scan_dir or results_path.parent) / "manifest.json"
        drive_date = drive_date_from_manifest(manifest)
        if drive_date is None:
            parser.error(
                f"could not read a recording date from {manifest}; "
                "pass --drive-date YYYY-MM-DD"
            )
        date_source = "clip filename"

    if args.pci_method and not PCI_METHOD_SUPPORTED:
        parser.error(
            f"--pci-method needs a segment_pci that takes method=; this commit "
            f"only has {APP_DEFAULT_PCI_METHOD!r}"
        )
    pci_method = args.pci_method or APP_DEFAULT_PCI_METHOD
    method_kwargs = {"method": pci_method} if PCI_METHOD_SUPPORTED else {}

    coords, defects = load_scan(results_path)
    chainage = build_chainage(coords)
    unplaceable = unplaceable_defects(defects, coords)

    points = frames_to_points(coords)
    route = route_geometry(points)

    # A dry run substitutes ground truth we planted, so it must not also reach
    # for the City's -- the fetch would be both pointless and misleading about
    # what the numbers below came from.
    on_route = None
    if not args.dry_run:
        projects = load_projects(as_of=drive_date)
        on_route = match_projects_to_route(projects, route, args.buffer_m)

    def score_at(segment_len_m: float):
        """Full label-and-score pass at one segment length."""
        segments = segment_pci(
            defects, coords, segment_len_m=segment_len_m, **method_kwargs
        )
        if args.dry_run:
            projects_here, planted = synthetic_projects(
                segments, chainage, coords, mode=args.dry_run, seed=args.seed
            )
        else:
            projects_here, planted = on_route, None
        labelled = label_segments(
            segments,
            chainage,
            coords,
            projects_here,
            buffer_m=args.buffer_m,
            min_coverage=args.min_coverage,
        )
        return (
            segments,
            labelled,
            correlation_report(labelled, level=args.level),
            projects_here,
            planted,
        )

    segments, labelled, report, on_route_here, planted = score_at(args.segment_len_m)
    if args.dry_run:
        on_route = on_route_here

    print("=" * 68)
    if args.dry_run:
        print(BANNER)
        print("=" * 68)
    print("PaveScan correlation test - City of Toronto capital plan")
    print("=" * 68)
    print(f"scan              : {results_path.parent.name}")
    print(f"drive date        : {drive_date} (from {date_source})")
    print(f"frames located    : {len(points)} of {len(coords)}")
    print(
        f"driven length     : {driven_length_m(route) / 1000:.2f} km "
        f"({len(route.geoms)} contiguous runs)"
    )
    if unplaceable:
        print(f"defects unplaced  : {unplaceable} (no fix; excluded from PCI)")
    print(f"segments          : {len(segments)}")
    if args.dry_run:
        print(
            f"ground truth      : SYNTHETIC, mode {args.dry_run!r} "
            f"(planted AUC {planted:.3f}, seed {args.seed})"
        )
        print(f"projects planted  : {len(on_route)}")
    else:
        print(f"projects on route : {len(on_route)} (buffer {args.buffer_m:.0f} m)")
    print(
        f"pci method        : {pci_method}"
        + ("" if args.pci_method is None else "  (overridden)")
        + ("" if PCI_METHOD_SUPPORTED else "  (this commit has no other scorer)")
    )
    print(f"analysis level    : {report.level}")
    print(
        f"segment length    : {args.segment_len_m:.0f} m"
        + (
            " (pre-registered)"
            if args.segment_len_m == PROTOCOL_SEGMENT_LEN_M
            else f"  *** OFF-PROTOCOL: pre-registered value is "
            f"{PROTOCOL_SEGMENT_LEN_M:.0f} m ***"
        )
    )
    print(f"class counts      : {report.counts}")
    print("-" * 68)
    primary = report.primary
    print(f"usable pairs      : {primary.n_pairs} (RENEWED x SCHEDULED)")
    if primary.auc is not None:
        print(
            f"AUC               : {primary.auc:.3f}  95% CI "
            f"[{primary.ci[0]:.3f}, {primary.ci[1]:.3f}]"
        )
        print(f"Mann-Whitney p    : {primary.p_value:.4f} (one-sided)")
        print(
            f"Spearman rho      : {primary.spearman_rho:+.3f} "
            f"(p {primary.spearman_p:.4f}; restates AUC on a binary label)"
        )
    print(
        f"median PCI        : RENEWED {primary.median_pos}  "
        f"SCHEDULED {primary.median_neg}"
    )
    # Spelled out, because a bare "True" beside a NO AGREEMENT verdict is a
    # sentence someone could quote on its own. It only ever means "did RENEWED
    # outscore SCHEDULED at all"; whether that margin is worth anything is the
    # verdict's job, and on a coin flip this can read True at AUC 0.505.
    print(
        f"positive control  : {report.positive_control_passed}"
        "  (RENEWED outscores SCHEDULED, i.e. AUC > 0.5 -- strength is the verdict)"
    )
    print("-" * 68)
    print(f"VERDICT: {report.verdict}")
    print()
    for caveat in report.caveats:
        print(f"  caveat: {caveat}")

    if args.permutation:
        # The claim "AUC 0.82" means nothing until the same data has been asked
        # what chance scores. Same PCI values, same class sizes, labels
        # destroyed -- if the observed AUC sits inside that spread, there is no
        # result here however comfortably it lands in a verdict band.
        data = (
            aggregate_to_projects(labelled) if report.level == "project" else labelled
        )
        renewed = data.loc[data.gt_class == RENEWED, "pci"].to_numpy(dtype=float)
        scheduled = data.loc[data.gt_class == SCHEDULED, "pci"].to_numpy(dtype=float)
        if len(renewed) == 0 or len(scheduled) == 0:
            print()
            print("NEGATIVE CONTROL: skipped - a class is empty, nothing to shuffle")
        else:
            null = permutation_auc(renewed, scheduled, rounds=args.permutation)
            print()
            print("-" * 68)
            print("NEGATIVE CONTROL - what chance alone scores on this same data")
            print("-" * 68)
            print(f"rounds            : {null.rounds} label shuffles")
            print(
                f"shuffled-label AUC: mean {null.null_mean:.3f}  "
                f"sd {null.null_sd:.3f}  "
                f"95% range [{null.null_ci[0]:.3f}, {null.null_ci[1]:.3f}]"
            )
            print(f"observed AUC      : {null.observed_auc:.3f}")
            print(
                f"permutation p     : {null.p_value:.4f} "
                "(share of shuffles scoring at least as high)"
            )
            inside = null.null_ci[0] <= null.observed_auc <= null.null_ci[1]
            print(
                "reading           : "
                + (
                    "observed AUC is INSIDE the chance range - not evidence"
                    if inside
                    else "observed AUC is outside the chance range"
                )
            )

    if args.sensitivity:
        # The legacy scorer's absolute PCI moved with segment length (52 points
        # over 25-300 m on the demo scan). The density scorer, now the default,
        # takes that to 0 -- but "should be steady" is not evidence, so print
        # the sweep anyway and let a reader see whether this particular result
        # depends on the knob. The pre-registered row is the one that counts;
        # the rest are a robustness check, not a menu.
        print()
        print("-" * 68)
        print("SENSITIVITY - the pre-registered row is the result; others are a check")
        print("-" * 68)
        print(f"{'seg len':>9}  {'pairs':>6}  {'AUC':>6}  verdict")
        for length in (25.0, 50.0, 100.0, 150.0, 200.0, 300.0):
            mark = " <-" if length == PROTOCOL_SEGMENT_LEN_M else "   "
            try:
                _, _, alt, _, _ = score_at(length)
            except ValueError as exc:
                # Say what was dropped and why. A row silently missing from a
                # robustness table reads as "checked and fine".
                print(f"{length:>7.0f} m{mark} {'-':>6}  {'-':>6}  skipped: {exc}")
                continue
            shown = f"{alt.primary.auc:.3f}" if alt.primary.auc is not None else "  -  "
            print(
                f"{length:>7.0f} m{mark} {alt.primary.n_pairs:>6}  {shown:>6}  "
                f"{alt.verdict.split(' -')[0]}"
            )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Carry the provenance in the file, not just on the terminal. The two
        # scorers give the same segments different PCI, so a bare pci column is
        # not reproducible six months from now -- and a CSV outlives a scrollback.
        labelled.insert(0, "pci_method", pci_method)
        labelled.insert(1, "segment_len_m", args.segment_len_m)
        labelled.insert(
            2,
            "ground_truth",
            f"synthetic:{args.dry_run}" if args.dry_run else "toronto_capital_plan",
        )
        labelled.insert(3, "planted_auc", planted if args.dry_run else "")
        labelled.to_csv(out, index=False)
        print(f"\nlabelled segments -> {out}")
        if args.dry_run:
            print(
                "  (rows carry ground_truth=synthetic:* - not evidence about any road)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
