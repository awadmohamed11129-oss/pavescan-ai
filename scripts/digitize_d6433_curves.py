"""Digitise the PAVER / TM 5-623 Appendix C deduct-value curves.

Reads the four figures out of the public-domain US Army technical manual
TM 5-623 (Appendix C, "Deduct Value Curves"), traces each printed curve, and
emits ``src/reporting/pci_curves.py`` as plain data.

Why trace instead of transcribe: the figures are 1-bit line art at ~2100 px,
so the curves can be followed programmatically and the result checked against
the readings the manual itself publishes in section C-3, rather than against
anyone's recollection of what the curves look like.

  figure C-1   p.2   alligator cracking            density 0.1 .. 100 %
  figure C-10  p.11  longitudinal and transverse   density 0.1 .. 100 %
  figure C-13  p.14  potholes                      density 0.01 .. 10 %
  figure C-20  p.21  corrected deduct value (CDV)  TDV 0 .. 200, q = 1..7

Method
  Deduct figures: the printed curves are ~10-16 px thick while the grid rules
  are 3-4 px, so a 6x6 binary erosion deletes the grid and leaves exactly the
  three severity curves in 95 % of columns. Columns yielding exactly three
  survivors are kept, ordered top-to-bottom as high, medium, low (the curves
  never cross). Axes come from the bounding box of the ruled grid.

  CDV figure: finer strokes over a stippled ground, so a 3x3 closing precedes
  a 5x5 erosion. The q=1 curve is by definition the identity CDV = TDV, so it
  calibrates the value axis instead of trusting a gridline read, and every
  column is then self-checked against it: where the topmost curve does not
  read back as TDV, the column is discarded rather than guessed at.

Validation, using the numbers the manual publishes in section C-3:
  alligator low at density 0.24 %     -> deduct 4
  alligator medium at density 0.64 %  -> deduct 17
  TDV 45 at q = 2                     -> CDV 33
The script refuses to write the module if any of them misses by more than the
tolerance set below.

Usage:  python scripts/digitize_d6433_curves.py <figures_dir> [-o OUT]
        figures_dir holds C01_alligator.png, C10_lt_cracking.png,
        C13_pothole.png and C20_cdv.png, extracted from the manual.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SEVERITIES = ("high", "medium", "low")  # top-to-bottom on every deduct figure

DEDUCT_FIGURES = {
    # key: (filename, log10 density at left edge, log10 density at right edge)
    "alligator": ("C01_alligator.png", -1.0, 2.0),
    "lt_cracking": ("C10_lt_cracking.png", -1.0, 2.0),
    "pothole": ("C13_pothole.png", -2.0, 1.0),
}
CDV_FIGURE = "C20_cdv.png"

# (distress, severity, density %, published deduct) from TM 5-623 section C-3
DEDUCT_ANCHORS = [
    ("alligator", "low", 0.24, 4.0),
    ("alligator", "medium", 0.64, 17.0),
]
CDV_ANCHOR = (45.0, 2, 33.0)  # TDV, q, published CDV
DEDUCT_TOL = 1.5  # deduct points
CDV_TOL = 2.5  # CDV points


def load(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) < 128


def runs(column: np.ndarray, gap: int = 1) -> list[tuple[int, int]]:
    ys = np.where(column)[0]
    if len(ys) == 0:
        return []
    out, start, prev = [], ys[0], ys[0]
    for y in ys[1:]:
        if y - prev <= gap:
            prev = y
        else:
            out.append((start, prev))
            start = prev = y
    out.append((start, prev))
    return out


def plot_box(bw: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box of the ruled grid, as (x0, x1, y0, y1)."""
    h = bw.shape[0]
    cols = np.where(bw.sum(0) / h > 0.20)[0]
    x0, x1 = int(cols.min()), int(cols.max())
    profile = bw[:, x0 : x1 + 1].sum(1) / (x1 - x0 + 1)
    above = profile > 0.15
    best, start = (0, 0, -1), None
    for i, v in enumerate(above):
        if v and start is None:
            start = i
        if (not v or i == h - 1) and start is not None:
            if i - start > best[2]:
                best = (start, i, i - start)
            start = None
    return x0, x1, best[0], best[1]


def monotone(points, drop=3.0, window=9):
    """Despike, cut the right-edge artifact, then force monotonicity.

    Order matters here, and getting it wrong is silent. A running maximum on
    its own is worse than useless: a single spurious column anywhere near the
    low-density end pins every later value to its height, which turned the
    pothole low curve into the constant 71.2 across four decades. So the
    sequence is despike first, then cut, then enforce.

    despike  rolling median over ``window`` columns. The trace is sampled far
             more finely than the curve bends, so a median cannot round off
             real structure but does remove isolated wrong readings.
    cut      within ~25 px of the right edge the frame border survives the
             erosion and the reading collapses -- on C-1 from 91.5 straight to
             62.1. That is one large step down, so the curve ends there.
    enforce  running maximum, which by this point only absorbs sub-point
             jitter, since the real outliers are already gone.
    """
    if not points:
        return []
    points = sorted(points)
    values = [v for _, v in points]
    half = max(1, window // 2)
    smoothed = []
    for i in range(len(values)):
        chunk = sorted(values[max(0, i - half) : i + half + 1])
        smoothed.append(chunk[len(chunk) // 2])
    points = [(d, v) for (d, _), v in zip(points, smoothed)]

    cut = len(points)
    guard = max(3, len(points) // 20)
    for i in range(guard, len(points)):
        if points[i][1] < points[i - 1][1] - drop:
            cut = i
            break
    points = points[:cut]

    out, peak = [], -1e9
    for d, v in points:
        peak = max(peak, v)
        out.append((d, peak))
    return out


def trace_deduct(path: Path, dlo: float, dhi: float):
    """Trace the three severity curves.

    Only columns resolving exactly three curves are used. The curves never
    cross, so in such a column top-to-bottom is unambiguously high, medium,
    low, and no tracking or seeding is required. Columns resolving fewer are
    places where two curves have merged (near the deduct-0 axis on C-10) or
    one has left through the top (C-13 above ~0.7 %); columns resolving more
    hold a label or a band edge. Both are skipped.

    Earlier versions tried to follow curves through those columns to widen the
    published span. Every variant made things worse -- tracking latched onto
    the wrong feature and lost the high pothole curve across most of its range
    -- so the span is simply reported for what it is and pci.py handles the
    outside explicitly.
    """
    bw = load(path)
    x0, x1, y0, y1 = plot_box(bw)
    eroded = ndi.binary_erosion(bw, np.ones((6, 6), bool))

    found = {}
    for x in range(x0 + 3, x1 - 2):
        found[x] = sorted(
            (s + e) / 2.0 for (s, e) in runs(eroded[:, x]) if y0 <= s and e <= y1
        )
    xs = sorted(found)
    triples = [x for x in xs if len(found[x]) == 3]
    if not triples:
        raise SystemExit(f"{path.name}: no column resolves all three curves")

    density = lambda x: dlo + (x - x0) / (x1 - x0) * (dhi - dlo)
    deduct = lambda y: 100.0 * (y1 - y) / (y1 - y0)

    # Primary pass: every column that resolves exactly three curves is taken at
    # face value. They cannot cross, so top-to-bottom IS high, medium, low, and
    # no tracking is needed or wanted -- on C-13 that alone covers 0.01 to 0.55
    # and reads within a point of the figure throughout. Columns showing MORE
    # than three are noise (a label, a band edge) and are skipped rather than
    # matched into: an earlier version tracked through them, latched onto the
    # wrong feature, and lost the high pothole curve over most of its range.
    series = {s: [] for s in SEVERITIES}
    for x in triples:
        for sev, ymid in zip(SEVERITIES, found[x]):
            series[sev].append((density(x), deduct(ymid)))

    # Deliberately no extrapolation here. Each curve is published only over the
    # span where the figure actually resolves it: on C-10 the three curves lie
    # on top of one another near the deduct-0 axis at low density, and on C-13
    # the high curve leaves through the top at about 0.7 %. Guessing values
    # outside the traced span -- by reading the merged bundle at the plot edge,
    # or by assuming a curve that stopped short must have hit 100 -- produced
    # visibly wrong numbers (pothole high read 75 at 0.01 % where the figure
    # shows about 21). The span is recorded instead, and pci.py handles outside
    # it explicitly: ramp linearly to zero below, hold the last value above.
    return {s: monotone(v) for s, v in series.items()}


def resample(points, per_decade=20):
    if not points:
        return ()
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    n = max(2, round((xs[-1] - xs[0]) * per_decade) + 1)
    grid = np.linspace(xs[0], xs[-1], n)
    return tuple(
        (round(float(g), 4), round(float(np.interp(g, xs, ys)), 2)) for g in grid
    )


def trace_cdv(path: Path):
    bw = load(path)
    eroded = ndi.binary_erosion(
        ndi.binary_closing(bw, np.ones((3, 3), bool)), np.ones((5, 5), bool)
    )
    x_at_0, x_at_200, y_top, y_bot = 186.0, 2083.0, 120, 1370
    span = x_at_200 - x_at_0

    def col(tdv: float) -> int:
        return round(x_at_0 + tdv / 200.0 * span)

    def at(x: int) -> list[float]:
        return sorted(
            (s + e) / 2.0
            for (s, e) in runs(eroded[:, x], gap=2)
            if y_top <= s and e <= y_bot
        )

    # Calibrate the value axis on q=1, which is the identity CDV = TDV.
    tops = [(x, min(at(x))) for x in range(col(10), col(95)) if at(x)]
    xs = np.array([p[0] for p in tops], float)
    ys = np.array([p[1] for p in tops], float)
    keep = np.ones(len(xs), bool)
    slope = intercept = 0.0
    for _ in range(4):  # robust: fit, drop outliers, refit
        slope, intercept = np.polyfit(xs[keep], ys[keep], 1)
        resid = np.abs(ys - (slope * xs + intercept))
        keep = resid < max(3.0, 2.0 * resid[keep].std())
    lo_y = slope * col(20) + intercept
    hi_y = slope * col(80) + intercept
    alpha = 60.0 / (hi_y - lo_y)
    beta = 20.0 - alpha * lo_y

    def to_cdv(y: float) -> float:
        return alpha * y + beta

    curves = {q: [] for q in range(1, 8)}
    for tdv in np.arange(10.0, 100.5, 1.0):
        vals = [to_cdv(v) for v in at(col(tdv))]
        if not vals or abs(vals[0] - tdv) > 3.0:
            continue  # q=1 self-check failed: this column is unreliable
        for q, v in enumerate(vals, start=1):
            if q <= 7:
                curves[q].append((float(tdv), float(v)))
    # Past TDV 100 the q=1 curve has ended; follow the rest by continuity.
    last = {q: (curves[q][-1][1] if curves[q] else None) for q in range(1, 8)}
    for tdv in np.arange(101.0, 200.5, 1.0):
        vals = [to_cdv(v) for v in at(col(tdv))]
        for q in range(2, 8):
            if last[q] is None or not vals:
                continue
            pick = min(vals, key=lambda v: abs(v - last[q]))
            if abs(pick - last[q]) <= 3.0:
                curves[q].append((float(tdv), pick))
                last[q] = pick
                vals.remove(pick)

    out = {}
    for q in range(1, 8):
        pts = monotone(curves[q], drop=8.0)
        if q == 1:
            pts = [(0.0, 0.0), (100.0, 100.0)]  # exact by definition
        elif pts:
            pts = [(0.0, 0.0)] + pts
        out[q] = tuple(
            (round(float(d), 1), round(min(float(v), 100.0), 2)) for d, v in pts
        )
    return out


def interp(points, x):
    return float(np.interp(x, [p[0] for p in points], [p[1] for p in points]))


def render(deduct, cdv) -> str:
    head = [
        '"""Digitised PAVER / TM 5-623 deduct-value and CDV-correction curves.',
        "",
        "GENERATED FILE - do not hand-edit. Regenerate with:",
        "    python scripts/digitize_d6433_curves.py <figures_dir>",
        "",
        "Source: US Army TM 5-623, Appendix C, figures C-1 (alligator cracking),",
        "C-10 (longitudinal and transverse cracking), C-13 (potholes) and C-20",
        "(corrected deduct value, asphalt). TM 5-623 is a work of the US Government",
        "and is in the public domain. These are NOT the ASTM D6433 figures, which",
        "are copyrighted; D6433 derives from the same Corps of Engineers PAVER work.",
        "",
        "DEDUCT_CURVES maps (distress, severity) to ((log10 density %, deduct), ...)",
        "ascending in density. CDV_CURVES maps q to ((total deduct, corrected), ...).",
        "Read both with piecewise-linear interpolation: the traced points ARE the",
        "curve, so interpolation error is bounded by the point spacing (20 per",
        "decade, under ~0.5 deduct points). The real uncertainty is the trace.",
        "",
        "Accuracy against the readings the manual publishes in section C-3:",
    ]
    for distress, sev, density, expected in DEDUCT_ANCHORS:
        got = interp(deduct[(distress, sev)], np.log10(density))
        head.append(
            f"    {distress} {sev} at {density} % density: manual {expected:.0f},"
            f" here {got:.2f}"
        )
    tdv, q, expected = CDV_ANCHOR
    head.append(
        f"    CDV at TDV {tdv:.0f}, q={q}: manual {expected:.0f},"
        f" here {interp(cdv[q], tdv):.2f}"
    )
    head += [
        "",
        "Each curve is published only over the density span the figure actually",
        "resolves it across. Where two curves run within a few pixels of each other,",
        "or cross one of the dark vertical bands where the ruling is dense enough to",
        "survive the erosion, they cannot be separated and no value is invented:",
        "",
    ]
    for key in sorted(deduct):
        pts = deduct[key]
        head.append(
            f"    {key[0]:12s} {key[1]:7s} {10 ** pts[0][0]:8.4f} .."
            f" {10 ** pts[-1][0]:7.2f} %   deduct {pts[0][1]:5.1f} .. {pts[-1][1]:5.1f}"
        )
    head += [
        "",
        "Two of the nine are noticeably short. The high curve for longitudinal and",
        "transverse cracking is unresolved below about 2.5 % density, and the high",
        "curve for potholes below about 0.3 %. Outside a span, pci.py ramps linearly",
        "to zero below it (deduct must vanish as distress does) and holds the last",
        "value above it. Both are conservative: they under-report rather than invent.",
        '"""',
        "",
        "CURVE_SOURCE = (",
        '    "US Army TM 5-623 Appendix C (public domain), figures C-1, C-10, C-13, "',
        '    "C-20; traced programmatically and validated against the readings "',
        '    "published in section C-3 of the same manual"',
        ")",
        "",
        # These are traced data tables, four points to a line. ruff format would
        # put one tuple per line and take the file from ~350 lines to ~1060,
        # which makes a lookup table markedly harder to read and diff for no
        # benefit. Markers are emitted here, not hand-added, so regenerating
        # this file does not silently drop them.
        "# fmt: off",
        "DEDUCT_CURVES: dict[tuple[str, str], tuple[tuple[float, float], ...]] = {",
    ]
    for key in sorted(deduct):
        head.append(f"    {key!r}: (")
        pts = deduct[key]
        for i in range(0, len(pts), 4):
            head.append(
                "        " + ", ".join(f"({d}, {v})" for d, v in pts[i : i + 4]) + ","
            )
        head.append("    ),")
    head += ["}", "", "CDV_CURVES: dict[int, tuple[tuple[float, float], ...]] = {"]
    for q in sorted(cdv):
        head.append(f"    {q}: (")
        pts = cdv[q]
        for i in range(0, len(pts), 4):
            head.append(
                "        " + ", ".join(f"({d}, {v})" for d, v in pts[i : i + 4]) + ","
            )
        head.append("    ),")
    head += ["}", "# fmt: on", ""]
    return "\n".join(head)


def main() -> int:
    ap = argparse.ArgumentParser(description="Digitise TM 5-623 deduct curves.")
    ap.add_argument("figures", type=Path, help="directory holding the four PNGs")
    ap.add_argument(
        "-o", "--out", type=Path, default=Path("src/reporting/pci_curves.py")
    )
    args = ap.parse_args()

    deduct = {}
    for distress, (fname, dlo, dhi) in DEDUCT_FIGURES.items():
        traced = trace_deduct(args.figures / fname, dlo, dhi)
        for sev, pts in traced.items():
            deduct[(distress, sev)] = resample(pts)
        low = traced["low"]
        print(
            f"  {distress:12s} traced, density"
            f" {10 ** low[0][0]:.3g}..{10 ** low[-1][0]:.3g} %"
        )
    cdv = trace_cdv(args.figures / CDV_FIGURE)
    print(f"  cdv          traced, q=1..7, {sum(len(v) for v in cdv.values())} points")

    print("\nValidation against TM 5-623 section C-3:")
    failures = []
    for distress, sev, density, expected in DEDUCT_ANCHORS:
        got = interp(deduct[(distress, sev)], float(np.log10(density)))
        err = got - expected
        ok = abs(err) <= DEDUCT_TOL
        print(
            f"  [{'OK ' if ok else 'FAIL'}] {distress} {sev} at {density} % ->"
            f" {got:.2f} (manual {expected:.0f}, err {err:+.2f})"
        )
        if not ok:
            failures.append((distress, sev))
    tdv, q, expected = CDV_ANCHOR
    got = interp(cdv[q], tdv)
    err = got - expected
    ok = abs(err) <= CDV_TOL
    print(
        f"  [{'OK ' if ok else 'FAIL'}] CDV at TDV {tdv:.0f} q={q} ->"
        f" {got:.2f} (manual {expected:.0f}, err {err:+.2f})"
    )
    if not ok:
        failures.append(("cdv", q))

    if failures:
        print(
            f"\nREFUSING TO WRITE: {len(failures)} validation failure(s).",
            file=sys.stderr,
        )
        return 1
    args.out.write_text(render(deduct, cdv), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
