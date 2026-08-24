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


def main() -> int:
    ap = argparse.ArgumentParser(description="PCI sensitivity sweep.")
    ap.add_argument("scan_dir", nargs="?", type=Path)
    ap.add_argument("--results", type=Path)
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
        print(
            f"\nSample units  {len(units)} x {units[0]['length_m']:.1f} m"
            f" = {units[0]['area_m2']:.0f} m2 each"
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
    print("  sample unit length, across the whole band the standard allows:")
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
    print("  assumed lane width:")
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

    print(
        "\nThe density score is NOT an ASTM D6433 survey result. It applies the"
        "\nTM 5-623 calculation to estimated quantities: pothole counts are exact,"
        "\ncrack and alligator quantities are detection counts times an assumed"
        "\nextent, and only 3 of the 19 asphalt distress families are detected at"
        "\nall. The undetected ones can only push a true PCI down, so treat this"
        "\nas an upper bound."
    )
    return 0 if d_spread <= GATE_POINTS else 1


if __name__ == "__main__":
    raise SystemExit(main())
