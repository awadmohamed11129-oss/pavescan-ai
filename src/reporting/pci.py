"""PCI scoring — dependency-free.

Split out of ``generator.py`` so anything that only needs a PCI number does not
pay for the report renderer: ``generator.py`` imports ``matplotlib.pyplot`` and
``xhtml2pdf.pisa`` at module scope, which costs ~0.68 s and ~56 MB RSS. This
module imports nothing outside the standard library.

Scoring here is ASTM D6433-*informed*, not D6433-compliant. See
``compute_pci_score`` for what that means.
"""

PCI_RATINGS = [
    (85, "Good", "#00C853"),
    (70, "Satisfactory", "#66BB6A"),
    (55, "Fair", "#FFD600"),
    (40, "Poor", "#FF9100"),
    (0, "Very Poor", "#FF1744"),
]

# ASTM D6433-informed deduct values by (defect_type_category, severity).
# These reflect the actual impact each defect type has on pavement serviceability.
# Values calibrated to ASTM D6433 deduct value curves for asphalt pavements.
PCI_DEDUCT_VALUES = {
    # Potholes — most damaging to vehicles and pedestrians
    ("Pothole", "high"): 25,
    ("Pothole", "medium"): 18,
    ("Pothole", "low"): 12,
    # Alligator/fatigue cracking — structural failure indicator
    ("Alligator_Crack", "high"): 20,
    ("Alligator_Crack", "medium"): 14,
    ("Alligator_Crack", "low"): 8,
    # Longitudinal cracking — water infiltration risk
    ("Longitudinal_Crack", "high"): 12,
    ("Longitudinal_Crack", "medium"): 7,
    ("Longitudinal_Crack", "low"): 3,
    # Transverse cracking — ride quality, water entry
    ("Transverse_Crack", "high"): 10,
    ("Transverse_Crack", "medium"): 5,
    ("Transverse_Crack", "low"): 2,
    # Generic crack — moderate
    ("crack", "high"): 8,
    ("crack", "medium"): 4,
    ("crack", "low"): 2,
}

# Default deducts for unknown defect types
DEFAULT_DEDUCTS = {"high": 10, "medium": 5, "low": 2}

# Mapping from detection model class names to PCI deduct categories
_CLASS_TO_CATEGORY = {
    "D40": "Pothole",
    "Pothole": "Pothole",
    "D20": "Alligator_Crack",
    "Alligator_Crack": "Alligator_Crack",
    "D00": "Longitudinal_Crack",
    "Longitudinal_Crack": "Longitudinal_Crack",
    "D10": "Transverse_Crack",
    "Transverse_Crack": "Transverse_Crack",
    "crack": "crack",
}


def rating_for(
    score: int, bands: list[tuple[int, str, str]] = PCI_RATINGS
) -> tuple[str, str]:
    """Map a PCI score to its (label, color) band.

    One implementation for what used to be three copies of the same loop —
    two in generator.py, one in segments.py.
    """
    for threshold, label, color in bands:
        if score >= threshold:
            return label, color
    return bands[-1][1], bands[-1][2]


def compute_pci_score(detections: list[dict]) -> tuple[int, str, str]:
    """Compute Pavement Condition Index with ASTM D6433-informed deduct values.

    Uses type-weighted deduct values (potholes penalize more than hairline cracks)
    with Corrected Deduct Value (CDV) diminishing returns — the 10th defect hurts
    less than the 1st, matching real pavement engineering practice.

    Returns:
        (score, rating_label, color)
    """
    if not detections:
        return 100, *rating_for(100)

    # Compute individual deduct values
    deducts = []
    for d in detections:
        class_name = d.get("class_name", "")
        severity = d.get("severity", "low")
        category = _CLASS_TO_CATEGORY.get(class_name, "")

        deduct = PCI_DEDUCT_VALUES.get(
            (category, severity),
            DEFAULT_DEDUCTS.get(severity, 2),
        )
        deducts.append(deduct)

    # Sort descending — largest deducts first
    deducts.sort(reverse=True)

    # CDV correction: diminishing returns for multiple deducts.
    # First defect takes full hit; each subsequent one is discounted.
    # This models the real ASTM D6433 corrected deduct value approach.
    total_deduct = 0.0
    for i, dv in enumerate(deducts):
        # Discount factor: 1.0 for first, decaying for subsequent
        # Factor = max(1.0 - 0.08*i, 0.2) ensures minimum 20% contribution
        factor = max(1.0 - 0.08 * i, 0.20)
        total_deduct += dv * factor

    score = max(0, min(100, round(100 - total_deduct)))

    return score, *rating_for(score)


def exclude_manhole_suspects(detections: list[dict]) -> list[dict]:
    """Drop detections judged to be manhole/utility covers.

    Flagged upstream by src/detection/manhole_filter.py — covers are
    infrastructure, not damage, so reports must not score or list them.
    (They stay visible on the Detection page as dashed "possible manhole"
    boxes for review.)
    """
    return [d for d in detections if not d.get("manhole_suspect")]


# ---------------------------------------------------------------------------
# Density-based scoring (PAVER / TM 5-623 procedure). Opt-in: see PCI_METHODS.
# ---------------------------------------------------------------------------

# The seven-band scale the standard actually uses. The five-band PCI_RATINGS
# above stops at "Very Poor" and stretches it down to 0, so it can never say
# "Serious" or "Failed". Only the density method uses this one; the legacy
# scorer keeps its own bands so its output does not move.
PCI_RATINGS_D6433 = [
    (85, "Good", "#00C853"),
    (70, "Satisfactory", "#66BB6A"),
    (55, "Fair", "#FFD600"),
    (40, "Poor", "#FF9100"),
    (25, "Very Poor", "#FF6D00"),
    (10, "Serious", "#FF1744"),
    (0, "Failed", "#B71C1C"),
]

# Detector class -> distress family with a published deduct curve.
#
# Longitudinal and transverse cracking are ONE distress type in the standard
# (a single figure, C-10, covers both), so they share a family and their
# quantities pool before density is taken. Scoring them as two types would
# inflate both the deduct count and q.
ASTM_DISTRESS = {
    "D00": "lt_cracking",
    "Longitudinal_Crack": "lt_cracking",
    "D10": "lt_cracking",
    "Transverse_Crack": "lt_cracking",
    "crack": "lt_cracking",
    "D20": "alligator",
    "Alligator_Crack": "alligator",
    "D40": "pothole",
    "Pothole": "pothole",
}

DISTRESS_UNITS = {"alligator": "m2", "lt_cracking": "m", "pothole": "count"}

# Density has to be computed in the units the curves were drawn in, and those
# are imperial: the manual sizes a sample unit at 2500 square feet.
#
# This is not pedantry, it decides the answer. Density is quantity over area,
# so it is only dimensionless when the quantity is itself an area -- alligator
# cracking, where square metres over square metres gives the same number as
# square feet over square feet (the manual's own example, 6 sq ft in 2500,
# reads 0.24 either way). For the other two it is not:
#
#   linear cracking  metres over square metres is 3.28x the value that feet
#                    over square feet gives, so it reads 3.28x too far along
#                    the density axis
#   potholes         a count over square metres is 10.76x a count over square
#                    feet
#
# Left uncorrected, one medium pothole in a 224 m2 unit scored PCI 32 instead
# of about 81. Quantities are therefore converted to imperial before the
# density is taken, and the area with them.
SQFT_PER_M2 = 10.763910416709722
FT_PER_M = 3.280839895013123
QUANTITY_TO_IMPERIAL = {
    "alligator": SQFT_PER_M2,  # m2 -> sq ft
    "lt_cracking": FT_PER_M,  # m  -> ft
    "pothole": 1.0,  # a count is unitless
}

# ASTM sizes an asphalt sample unit at 2500 sq ft (232 m2) plus or minus
# 1000 sq ft. A 64 m stretch of a 3.5 m lane is 224 m2, near the middle of it.
TARGET_SAMPLE_UNIT_M = 64.0
DEFAULT_LANE_WIDTH_M = 3.5
ASTM_SAMPLE_UNIT_BAND_M2 = (139.0, 325.0)

DEFAULT_FRAME_SPACING_M = 5.0

PCI_METHODS = ("legacy", "density")
DEFAULT_PCI_METHOD = "density"


def effective_route_len(route_len_m: float, frame_spacing_m: float) -> float:
    """Route length for area-based scoring, floored at one frame of road.

    A scan with a single located frame measures a route length of zero, and so
    does one where only a single frame ever got a full GPS fix. Density scoring
    divides distress by area, so a zero-length route has no area and no score.

    A frame is not a point: it images the stretch of road between it and the
    next sample, which is what ``frame_spacing_m`` measures. Treating the
    degenerate case as one frame's worth of road keeps the density path
    answering for exactly the scans the legacy path answers for -- and legacy
    does emit one segment here, so without this the two methods disagree about
    whether a one-frame scan is scoreable at all.

    Real routes are hundreds of metres long and never reach this floor.
    """
    return route_len_m if route_len_m > 0 else frame_spacing_m


def nominal_extent(
    class_name: str,
    *,
    frame_spacing_m: float = DEFAULT_FRAME_SPACING_M,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
) -> float:
    """How much distress one detection is taken to represent.

    THIS IS AN ASSUMPTION, NOT A MEASUREMENT, and it is the largest single
    source of uncertainty in the density score. PaveScan has no pixel-to-metre
    calibration: a detection carries a pixel bounding box and nothing that
    fixes its size on the ground. The standard wants square metres of
    alligator cracking, linear metres of longitudinal and transverse cracking,
    and a count of potholes.

    Potholes are exact. A count is a count, which is the unit the standard
    itself uses for them, so no assumption enters. The other two are estimated
    from the geometry of the survey rather than picked out of the air:

      longitudinal / transverse: one frame spacing. Frames are sampled about
        every 5 m and dedup merges sightings within 2.5 m, so a continuous
        crack re-fires roughly once per frame. Summing a frame spacing per
        detection estimates "metres of roadway showing the distress", which is
        a real windshield-survey quantity. It is NOT crack length and must not
        be described as such.
      alligator: 0.6 x frame spacing. A fatigue patch also re-fires once per
        frame, and is assumed to span a little over half a metre across. This
        is the weakest of the three.

    Tying these to frame_spacing_m rather than hard-coding metres matters: a
    faster drive samples fewer frames and so yields fewer detections, and
    scaling the per-detection extent up compensates. Without it, driving
    faster would quietly improve the score.

    Halving or doubling these moves the network score by roughly six points.
    That band is measured and reported next to the score, not hidden.
    """
    family = ASTM_DISTRESS.get(class_name)
    if family == "pothole":
        return 1.0  # a count, which is exactly what the standard asks for
    if family == "alligator":
        return 0.6 * frame_spacing_m
    if family == "lt_cracking":
        if class_name in ("D10", "Transverse_Crack"):
            return 0.5 * lane_width_m  # crosses part of the lane, once
        return frame_spacing_m
    return 0.0


def _read_curve(points, x: float) -> float:
    """Piecewise-linear read of a traced curve, with honest ends.

    Below the traced span the value ramps linearly to zero, because a deduct
    has to vanish as the distress does, and holding the first traced value
    would charge full price for almost no distress. Above the span the last
    value is held. Both ends under-report rather than extrapolate into
    territory the printed figure does not cover.
    """
    if not points:
        return 0.0
    lo_x, lo_y = points[0]
    hi_x, hi_y = points[-1]
    if x <= lo_x:
        floor_density = 10.0**lo_x
        if floor_density <= 0:
            return 0.0
        return max(0.0, lo_y * (10.0**x) / floor_density)
    if x >= hi_x:
        return hi_y
    left, right = 0, len(points) - 1
    while right - left > 1:
        mid = (left + right) // 2
        if points[mid][0] <= x:
            left = mid
        else:
            right = mid
    x0, y0 = points[left]
    x1, y1 = points[right]
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def deduct_value(distress: str, severity: str, density_pct: float) -> float:
    """Deduct value for one distress family at one severity and density."""
    from math import log10

    from src.reporting.pci_curves import DEDUCT_CURVES

    if density_pct <= 0.0:
        return 0.0
    points = DEDUCT_CURVES.get((distress, severity))
    if not points:
        return 0.0
    return max(0.0, min(100.0, _read_curve(points, log10(density_pct))))


def corrected_deduct_value(deducts) -> tuple[float, int]:
    """Total deduct value corrected for how many distresses are present.

    Follows TM 5-623 section C-3 steps 3 and 4: sum every individual deduct,
    count how many exceed 5 points, and read the correction curve for that q.
    Returns (cdv, q).

    Deliberately NOT the current ASTM D6433 refinement, which counts deducts
    above 2, caps the list at m = 1 + (9/98)(100 - highest deduct), and
    iterates q downward taking the largest corrected value. That refinement
    goes with the modern figures. The curves here are the older Corps of
    Engineers ones, on which q is defined against 5 points and a single read
    is the whole procedure. Mixing a 2000s correction rule with 1980s curves
    would be worse than doing either consistently, and the worked example the
    manual publishes -- total 45 at q=2 giving 33, so PCI 67 -- only
    reproduces under this procedure. A test pins it.

    Three independent bounds stop this growing without limit the way the
    legacy scorer does: density is per unit area so it cannot rise with route
    length, the correction curve is bounded above by 100, and the result is
    never allowed to exceed the raw total.
    """
    from src.reporting.pci_curves import CDV_CURVES

    values = [d for d in deducts if d > 0.0]
    if not values:
        return 0.0, 0
    total = sum(values)
    q = sum(1 for d in values if d > 5.0)
    if q <= 1:
        return min(total, 100.0), max(q, 1)
    curve = CDV_CURVES.get(min(q, max(CDV_CURVES)))
    if not curve:
        return min(total, 100.0), q
    xs = [p[0] for p in curve]
    ys = [p[1] for p in curve]
    if total <= xs[0]:
        cdv = ys[0]
    elif total >= xs[-1]:
        cdv = ys[-1]
    else:
        i = 0
        while i < len(xs) - 2 and xs[i + 1] < total:
            i += 1
        cdv = ys[i] + (ys[i + 1] - ys[i]) * (total - xs[i]) / (xs[i + 1] - xs[i])
    return min(cdv, total, 100.0), q


def sample_unit_pci(
    detections: list[dict],
    area_m2: float,
    *,
    frame_spacing_m: float = DEFAULT_FRAME_SPACING_M,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
    extent_scale: float = 1.0,
) -> dict:
    """Score one sample unit: quantity -> density -> deduct -> CDV -> PCI.

    extent_scale multiplies every nominal extent at once, which is how the
    reported sensitivity band is produced (the same scan run at 0.5 and 2.0).

    Returns the score together with the working, so the number can be audited
    rather than taken on trust.
    """
    if area_m2 <= 0:
        return {"pci": 100.0, "densities": {}, "deducts": {}, "cdv": 0.0, "q": 0}

    quantities: dict[tuple[str, str], float] = {}
    for det in detections:
        class_name = det.get("class_name", "")
        family = ASTM_DISTRESS.get(class_name)
        if family is None:
            continue  # no published curve for this class; do not invent one
        severity = det.get("severity", "low")
        if severity not in ("low", "medium", "high"):
            severity = "low"
        extent = nominal_extent(
            class_name, frame_spacing_m=frame_spacing_m, lane_width_m=lane_width_m
        )
        key = (family, severity)
        quantities[key] = quantities.get(key, 0.0) + extent * extent_scale

    area_sqft = area_m2 * SQFT_PER_M2
    densities, deducts = {}, {}
    for key, quantity in quantities.items():
        family = key[0]
        density = quantity * QUANTITY_TO_IMPERIAL[family] / area_sqft * 100.0
        densities[key] = density
        deducts[key] = deduct_value(family, key[1], density)

    cdv, q = corrected_deduct_value(list(deducts.values()))
    return {
        "pci": max(0.0, min(100.0, 100.0 - cdv)),
        "densities": densities,
        "deducts": deducts,
        "cdv": cdv,
        "q": q,
    }
