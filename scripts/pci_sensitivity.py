"""Show how a scan's PCI moves with the knobs, old scorer against new.

The legacy scorer sums an unnormalised per-defect deduct, so its score falls
as the reporting segment gets longer -- 52 points across 25 to 300 m on the
reference scan, on identical data. The density scorer works on a fixed grid of
ASTM-sized sample units instead, so the segment length cancels.

This prints that comparison, plus the assumptions the density score does still
depend on, because those belong next to the number rather than in a footnote.

Usage:
    python scripts/pci_sensitivity.py <scan_dir>
    python scripts/pci_sensitivity.py --results path/to/results.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.reporting.pci import exclude_manhole_suspects
from src.reporting.segments import (
    network_pci,
    score_sample_units,
    segment_pci,
)

LENGTHS = (25.0, 50.0, 100.0, 150.0, 200.0, 300.0)
GATE_POINTS = 5

# Printed at the end of every run and carried into --json, so the page and the
# terminal cannot end up saying different things about what the score is not.
NOT_A_SURVEY = (
    "The density score is NOT an ASTM D6433 survey result. It applies the"
    " TM 5-623 calculation to estimated quantities: pothole counts are exact,"
    " crack and alligator quantities are detection counts times an assumed"
    " extent, and only 3 of the 19 asphalt distress families are detected at"
    " all. The undetected ones can only push a true PCI down, so treat this"
    " as an upper bound."
)


def load(scan_dir: Path | None, results: Path | None):
    path = results or (scan_dir / "results.json" if scan_dir else None)
    if path is None or not path.exists():
        raise SystemExit(f"no results.json at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    coords = {
        f["file"]: (f["lat"], f["lon"])
        for f in data.get("frames", [])
        if f.get("lat") is not None and f.get("lon") is not None
    }
    return data, coords, path


def sweep(defects, coords, **kw) -> list[int]:
    return [
        network_pci(segment_pci(defects, coords, length, **kw))[0] for length in LENGTHS
    ]


def write_json(
    dest: Path,
    *,
    scan: str,
    detected: int,
    excluded: int,
    scored: int,
    frames: int,
    spacing: float,
    density: list[int],
    d_spread: int,
    units: list[dict],
    extent: list[dict],
    unit_lengths: list[dict],
    widths: list[dict],
) -> None:
    """Serialise the sweep this run just printed.

    Every field is a value the run already computed. Nothing is recomputed here,
    so the file and the terminal output are the same numbers by construction --
    which is the whole reason the Evidence page reads a file instead of calling
    ``segment_pci`` at render time.
    """
    pcis = sorted(u["pci"] for u in units)
    counts = [u["n_defects"] for u in units]
    scores = [p["pci"] for p in extent]
    reported = next(p["pci"] for p in extent if p["as_reported"])

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            {
                "schema": "pavescan.pci_sensitivity/2",
                "generated_by": "scripts/pci_sensitivity.py --json",
                "reproduce": (
                    "python scripts/pci_sensitivity.py"
                    " --results data/demo/demo_scan/results.json --json <path>"
                ),
                "scan": scan,
                "what_this_is": (
                    "How far the reported network PCI moves when the assumptions"
                    " under it move. Measured on the bundled demo drive."
                ),
                "defects": {
                    "detected": detected,
                    "excluded_as_utility_covers": excluded,
                    "scored": scored,
                },
                "frames": {"with_gps_fix": frames, "sample_spacing_m": spacing},
                "reported_pci": reported,
                "segment_length_invariance": {
                    "note": (
                        "The reporting segment length is a display control, not a"
                        " property of the road. Under the density scorer the score"
                        " does not move with it."
                    ),
                    "lengths_m": list(LENGTHS),
                    "pci": density,
                    "spread": d_spread,
                    "gate_points": GATE_POINTS,
                    "verdict": "PASS" if d_spread <= GATE_POINTS else "FAIL",
                },
                "sample_units": {
                    "count": len(units),
                    "note": (
                        "The grid is tiled inside each driven run, not across"
                        " the concatenated chainage axis, so no unit spans a"
                        " recording break. Units are equal within a run and"
                        " differ between runs, which is why these are ranges."
                    ),
                    "length_m": [
                        min(u["length_m"] for u in units),
                        max(u["length_m"] for u in units),
                    ]
                    if units
                    else None,
                    "area_m2": [
                        min(u["area_m2"] for u in units),
                        max(u["area_m2"] for u in units),
                    ]
                    if units
                    else None,
                    "astm_asphalt_area_band_m2": [139, 325],
                    "pci_min": pcis[0] if pcis else None,
                    "pci_median": statistics.median(pcis) if pcis else None,
                    "pci_max": pcis[-1] if pcis else None,
                    "defects_min": min(counts) if counts else None,
                    "defects_median": statistics.median(counts) if counts else None,
                    "defects_max": max(counts) if counts else None,
                    "units_with_no_defects": sum(1 for c in counts if c == 0),
                },
                "assumptions": {
                    "note": "All three measured at a 100 m reporting segment.",
                    "distress_extent_per_detection": {
                        "label": "Assumed distress extent per detection",
                        "why_it_matters": (
                            "The detector returns a count, not a quantity. Crack and"
                            " alligator areas are that count times an assumed extent,"
                            " so this knob moves the score more than any other."
                        ),
                        "band_pci": [min(scores), max(scores)],
                        "points": extent,
                    },
                    "sample_unit_length": {
                        "label": "Sample unit length, across the band ASTM allows",
                        "band_pci": [
                            min(p["pci"] for p in unit_lengths),
                            max(p["pci"] for p in unit_lengths),
                        ],
                        "points": unit_lengths,
                    },
                    "lane_width": {
                        "label": "Assumed lane width",
                        "band_pci": [
                            min(p["pci"] for p in widths),
                            max(p["pci"] for p in widths),
                        ],
                        "points": widths,
                    },
                },
                "headline_band": {
                    "low": min(scores),
                    "high": max(scores),
                    "as_reported": reported,
                    "driver": "assumed distress extent per detection",
                },
                "not_an_astm_survey": NOT_A_SURVEY,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="PCI sensitivity sweep.")
    ap.add_argument("scan_dir", nargs="?", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument(
        "--json",
        type=Path,
        metavar="PATH",
        help=(
            "also write the sweep as JSON. The file is filled from the same run"
            " that prints the table above it, so the two cannot drift; the"
            " Evidence page renders that file and never recomputes a score."
        ),
    )
    args = ap.parse_args()

    data, coords, path = load(args.scan_dir, args.results)
    all_defects = data.get("defects", [])
    defects = exclude_manhole_suspects(all_defects)
    excluded = len(all_defects) - len(defects)
    spacing = float(data.get("settings", {}).get("frame_spacing_m", 5.0))

    print(f"scan     {path.parent.name}")
    print(
        f"defects  {len(all_defects)} detected, {excluded} excluded as utility"
        f" covers, {len(defects)} scored"
    )
    print(f"frames   {len(coords)} with a GPS fix, sampled every {spacing:g} m")

    legacy = sweep(defects, coords)
    density = sweep(defects, coords, method="density", frame_spacing_m=spacing)

    print("\nNetwork PCI against the reporting segment length")
    print("  segment |  legacy  |  density")
    for length, a, b in zip(LENGTHS, legacy, density):
        print(f"  {length:6.0f} m | {a:6d}   | {b:6d}")
    l_spread, d_spread = max(legacy) - min(legacy), max(density) - min(density)
    verdict = "PASS" if d_spread <= GATE_POINTS else "FAIL"
    print(
        f"\n  spread    {l_spread:6d}   | {d_spread:6d}   <- gate <= {GATE_POINTS}: {verdict}"
    )
    if l_spread:
        print(
            "  The legacy spread is the defect: same road, same defects, only the"
            "\n  display control moved. The density spread is what is left of it."
        )

    units = score_sample_units(defects, coords, frame_spacing_m=spacing)
    if units:
        pcis = sorted(u["pci"] for u in units)
        counts = [u["n_defects"] for u in units]
        lengths = sorted(u["length_m"] for u in units)
        areas = sorted(u["area_m2"] for u in units)
        # One tiling per driven run, so the units are equal within a run and
        # differ between runs. A range is the only honest single line.
        span = (
            f"{lengths[0]:.1f} m"
            if lengths[0] == lengths[-1]
            else f"{lengths[0]:.1f}-{lengths[-1]:.1f} m"
        )
        area_span = (
            f"{areas[0]:.0f} m2"
            if areas[0] == areas[-1]
            else f"{areas[0]:.0f}-{areas[-1]:.0f} m2"
        )
        print(
            f"\nSample units  {len(units)} tiling each driven run: {span}"
            f" = {area_span}"
            " (the standard allows 139-325 m2 for asphalt)"
        )
        print(
            f"  unit PCI     min {pcis[0]:.0f}   median {statistics.median(pcis):.0f}"
            f"   max {pcis[-1]:.0f}"
        )
        print(
            f"  defects/unit min {min(counts)}   median"
            f" {statistics.median(counts):.0f}   max {max(counts)}"
        )
        print(f"  units with no defects: {sum(1 for c in counts if c == 0)}")

    print("\nWhat the density score still depends on, measured at 100 m")
    print("  assumed distress extent per detection (the big one):")
    extent: list[dict] = []
    for scale in (0.5, 1.0, 2.0):
        score, rating, _ = network_pci(
            segment_pci(
                defects,
                coords,
                100.0,
                method="density",
                frame_spacing_m=spacing,
                extent_scale=scale,
            )
        )
        mark = "  <- as reported" if scale == 1.0 else ""
        print(f"    x{scale:<4} -> {score:3d} {rating}{mark}")
        extent.append(
            {
                "scale": scale,
                "pci": score,
                "rating": rating,
                "as_reported": scale == 1.0,
            }
        )
    print("  sample unit length, across the whole band the standard allows:")
    unit_lengths: list[dict] = []
    for unit_m in (43.0, 64.0, 90.0):
        score, _, _ = network_pci(
            segment_pci(
                defects,
                coords,
                100.0,
                method="density",
                frame_spacing_m=spacing,
                sample_unit_m=unit_m,
            )
        )
        print(f"    {unit_m:4.0f} m -> {score:3d}")
        unit_lengths.append({"sample_unit_m": unit_m, "pci": score})
    print("  assumed lane width:")
    widths: list[dict] = []
    for width in (3.0, 3.5, 4.0):
        score, _, _ = network_pci(
            segment_pci(
                defects,
                coords,
                100.0,
                method="density",
                frame_spacing_m=spacing,
                lane_width_m=width,
            )
        )
        print(f"    {width:.1f} m -> {score:3d}")
        widths.append({"lane_width_m": width, "pci": score})

    if args.json:
        write_json(
            args.json,
            scan=path.parent.name,
            detected=len(all_defects),
            excluded=excluded,
            scored=len(defects),
            frames=len(coords),
            spacing=spacing,
            density=density,
            d_spread=d_spread,
            units=units,
            extent=extent,
            unit_lengths=unit_lengths,
            widths=widths,
        )
        print(f"\nwrote {args.json}")

    print("\n" + textwrap.fill(NOT_A_SURVEY, width=72))
    return 0 if d_spread <= GATE_POINTS else 1


if __name__ == "__main__":
    raise SystemExit(main())
