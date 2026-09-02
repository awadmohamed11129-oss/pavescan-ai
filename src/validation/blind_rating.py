"""PRE-REGISTRATION: blind-rating validation of PaveScan's 100 m segment PCI.

Written and committed BEFORE a single contact sheet or rating existed. Nothing in
this module may be tuned after a rating is recorded -- that is the entire point of
committing it first, and the commit timestamp is gate V1-1.

WHAT THIS TEST IS
-----------------
PaveScan's segment PCI has never been compared to anything outside PaveScan. The
one planned comparison needs a 50-block drive that cannot happen. This is the
substitute that needs nothing new: take the dashcam footage already on disk, cut
it into 100 m segments, show a rater raw frames from each segment with no boxes
and no scores, and ask whether the rater's ordering of the segments matches
PaveScan's.

The claim this can support is **rank agreement with blind ratings on the same
footage**. It is NOT "PCI accuracy": no ASTM D6433 field survey exists for this
road, so there is no true PCI to be accurate against. Any report, artifact,
README or email that upgrades the wording is wrong.

WHAT IT CANNOT SUPPORT
----------------------
* Not an accuracy claim, not a calibration claim, not a validation of the deduct
  curve. Only the ORDER of segments is being tested.
* The rater sees the same frames the detector saw. That controls for the
  algorithm, not for the camera: a defect invisible at this mount and resolution
  is invisible to both sides, so both can miss it together. This test cannot
  detect that shared blind spot, and saying so is part of the result.
* One drive, one vehicle, one camera, one city, three scans. n is small and the
  segments are spatially autocorrelated, which is why the CI is a block
  bootstrap and why the underpowered case has its own verdict.

THE MANHOLE CEILING -- A STATED LIMITATION, NEVER A QUIET EXCLUSION
-------------------------------------------------------------------
The shipped manhole judge excludes 8 cover sightings from the demo scan's 385
defects (377 scored). Seven further cover sightings measured on this footage are
NOT flagged and still count as pavement damage inside PaveScan's score. The
rubric below tells raters that a sound cover is not distress. So those seven
sightings push PaveScan and the rater APART, and they are left in deliberately:
removing them would be tuning the comparison to flatter the product. Any result
here is a floor, not a ceiling, and the write-up must say so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps

# Pinned in src/validation/stats.py on 2026-08-23, before any ground-truth pair
# existed. Imported rather than restated so the two tests can never drift apart.
from src.validation.stats import PROTOCOL_SEGMENT_LEN_M  # noqa: F401  (re-export)

RUBRIC_VERSION = "blind-rating-1.0"

# ---------------------------------------------------------------------------
# The rubric shown to raters
# ---------------------------------------------------------------------------
#
# D6433-INFORMED, never "D6433 compliant". A real D6433 survey measures each
# distress type by severity and extent over a walked sample unit and reads a
# deduct curve. A rater looking at six to nine forward-facing dashcam frames
# cannot do that. What this scale borrows from D6433 is the ordering of distress
# types by structural seriousness -- surface aging, then non-connected cracking,
# then interconnected/alligator cracking, then material loss and deformation.
#
# Deliberately contains NO PCI numbers and NO score bands. Anchoring a rater to
# the very scale being compared would manufacture agreement.

RATING_SCALE: dict[int, str] = {
    1: (
        "No visible distress. The lane surface is continuous. Colour change, "
        "tyre polishing, lane markings and joints between paving runs do not "
        "count."
    ),
    2: (
        "Slight. A few separate cracks -- hairline to narrow, running along or "
        "across the lane -- with no connected pattern anywhere, and no loss of "
        "material."
    ),
    3: (
        "Moderate. Cracks that have started to connect into a pattern over part "
        "of the lane, OR open/wide cracks, OR visible sealed repairs, OR a patch "
        "in fair shape, OR light loss of surface stone. No holes."
    ),
    4: (
        "Severe. Connected (alligator) cracking over a clear share of the lane, "
        "OR one or more open holes in the surface, OR a failed/settled patch, OR "
        "visible rutting or shoving."
    ),
    5: (
        "Very severe. Extensive connected cracking with pieces of surface coming "
        "loose or gone, multiple or large holes, or obvious deformation of the "
        "driving surface."
    ),
}

CANNOT_RATE = "X"

RATING_INSTRUCTIONS = """\
You are looking at frames from one 100 m stretch of road, in order.

Rate the DRIVEN LANE surface only -- the road directly ahead of the camera.
Ignore the sidewalk, the curb, other lanes, the shoulder, parked cars, and
anything past the intersection at the end of the stretch.

Ignore shadows, wet patches, leaves, dirt, paint, lane markings, and the joint
lines between paving runs. None of those are pavement distress.

A manhole cover, a utility cover or a clean utility cut is NOT distress. It only
counts if the pavement AROUND it is broken, sunken or cracked.

Rate the WORST condition you can clearly see anywhere in the stretch, not the
average. One bad 10 m patch makes the stretch bad.

Give one number 1 to 5 for the stretch. Use X only if you genuinely cannot judge
the surface -- too dark, too blurred, obstructed by a vehicle, or not road.
"""

# ---------------------------------------------------------------------------
# Contact-sheet construction rules (fixed before any sheet was built)
# ---------------------------------------------------------------------------

FRAMES_PER_SHEET_MIN = 6
FRAMES_PER_SHEET_MAX = 9

# A segment with fewer than FRAMES_PER_SHEET_MIN located frames is NOT rated and
# NOT silently padded from a neighbour. It is reported as excluded, with a count.
MIN_FRAMES_TO_RATE = FRAMES_PER_SHEET_MIN

# Frames come from the scan's raw `frames/` directory. NEVER from `annotated/`:
# those carry PaveScan's own boxes and would hand the rater the answer.
FRAME_SOURCE_DIR = "frames"
FORBIDDEN_FRAME_SOURCE_DIR = "annotated"

# Fixed before any sheet existed. Sheets are presented under anonymous IDs in a
# shuffled order so a rater cannot infer which scan a sheet came from and carry a
# whole-scan impression into individual segments.
SHUFFLE_SEED = 20260828

# ---------------------------------------------------------------------------
# Which footage is in, and which is out (measured 2026-08-28, before any rating)
# ---------------------------------------------------------------------------
#
# THE THREE "USABLE" SCANS ARE NOT THREE INDEPENDENT DRIVES. Measured directly:
# scan_20260815-232258_d767 is byte-identical to clip 5 of scan_20260815-072223_404a
# (124/124 frames, same GPS to 1e-7, same image bytes on every sampled frame), and
# scan_20260816-011614_b5a1 is byte-identical to clip 6 of the same scan (139/139).
# _404a's seven clips total 693 frames and already contain both.
#
# Rating all three would have put the same 263 frames in front of the rater twice
# and then fed both copies to the correlation as independent observations --
# inflating n, tightening the confidence interval for free, and manufacturing
# agreement between a segment and its own duplicate. The exclusion list inherited
# from Phase 0 named _cd0d (broken) and _8213 (duplicate); this pair was not known.
#
# So the footage is _404a alone, which is the union, and the other two scan
# directories are dropped as duplicates rather than deduplicated frame by frame.
SOURCE_SCAN = "scan_20260815-072223_404a"
DUPLICATE_SCANS = {
    "scan_20260815-232258_d767": "clip 5 of " + SOURCE_SCAN,
    "scan_20260816-011614_b5a1": "clip 6 of " + SOURCE_SCAN,
}

# The hood is measured PER CLIP, not per scan. _404a was recorded across seven
# clips and the camera was re-mounted twice inside it: hood lines come out at
# 0.804, 0.804, 0.808, 0.726, (one-frame clip, no estimate), 0.726 and 0.630.
# A single per-scan figure of 0.811 left the hood and its burnt-in GPS/time bar
# sitting in the crop for the three lowest-mounted clips -- caught by looking at
# the rendered sheets, which is the only place it was visible.
HOOD_PER_CLIP = True

# A 100 m segment whose frames come from more than one clip is not 100 m of road.
# build_chainage credits a between-clip jump as 0 m, so consecutive clips are
# butted together in chainage space and a bucket that spans the join holds two
# pieces of road that can be kilometres apart. PaveScan scores those buckets and
# the app ships them, so they are not simply discarded:
#
#   PRIMARY analysis  = single-clip segments only (real, contiguous 100 m of road)
#   SENSITIVITY       = every segment, straddlers included
#
# Both are reported, always. A drop rule that is only ever shown in its "after"
# state cannot be told apart from cherry-picking, and if the two disagree
# materially then that disagreement is the finding.
PRIMARY_EXCLUDES_MULTI_CLIP = True

# The nine frames are rendered as three strips of three rather than one nine-up
# grid. A single sheet has to carry all nine frames inside one image budget, and
# at that size the near-field pavement is a few dozen pixels tall -- the rater
# would be forced toward the middle of the scale by resolution alone, which
# shrinks the very variance the test measures. Three strips give each frame about
# three times the pixels. Both raters see the same three strips.
FRAMES_PER_STRIP = 3

# ---------------------------------------------------------------------------
# The crop, fixed here after inspecting the raw frames and BEFORE any sheet or
# rating existed
# ---------------------------------------------------------------------------
#
# Every frame is cropped to a band of pavement above the car's hood line. Three
# separate reasons, all of which would damage the test if ignored:
#
# 1. BLINDING. The dashcam burns a status bar across the bottom of every frame
#    carrying the date, the clock, the LATITUDE AND LONGITUDE and the speed.
#    Leaving it visible would tell a rater which scan a sheet came from and
#    exactly where on the route it sits, so neighbouring segments could be
#    recognised as neighbours and rated as a run instead of independently. It
#    would also put a time-of-day stamp in front of the rater, and those stamps
#    are known not to be local time -- one bright daylight frame is stamped
#    23:23.
# 2. THE HOOD IS NOT ROAD. It is bright, textured and reflective, and it moves
#    between scans: measured 0.81 / 0.73 / 0.63 of frame height on the three
#    scans, because the camera was re-mounted between drives. A fixed crop would
#    leave hood in one scan and throw away good pavement in another, so the hood
#    line is measured per scan with the shipped detector
#    (src/detection/hood_calibration.estimate_hood_mask) rather than assumed.
# 3. RESOLUTION. Sky and treetops occupy the top half of a 2560x1440 frame and
#    carry no pavement information. Spending the rater's image budget on them
#    costs exactly the near-field detail the rating depends on.
#
# The horizontal window drops the far kerb and the oncoming lane while leaving
# enough margin that the driven lane stays in frame through curves.
CROP_X0_FRACTION = 0.12
CROP_X1_FRACTION = 0.78

# Height of the kept band, as a fraction of frame height, measured upward from
# the hood line. 0.30 covers all visible pavement from just below the horizon
# down to the bumper on all three scans.
CROP_BAND_FRACTION = 0.30

# If the hood detector returns None (it is built to fail open rather than invent
# a mask), fall back to the most conservative hood line of the three measured
# scans so a fallback can never leave hood or status bar in the crop.
HOOD_FALLBACK_FRACTION = 0.63


def crop_box(
    width: int, height: int, hood_top_fraction: float
) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) pixel box for one frame's pavement band."""
    bottom = round(hood_top_fraction * height)
    top = max(0, round(bottom - CROP_BAND_FRACTION * height))
    return (
        round(CROP_X0_FRACTION * width),
        top,
        round(CROP_X1_FRACTION * width),
        bottom,
    )


def select_frame_indices(n_frames: int) -> list[int]:
    """Evenly spaced frame picks across a segment, deterministic.

    Fixed rule, no randomness: take FRAMES_PER_SHEET_MAX evenly spaced positions
    across the segment's located frames when there are enough, otherwise every
    frame. Even spacing rather than "the frames with the most detections" is the
    whole point -- picking frames by detection density would be sampling the
    footage with PaveScan's own opinion and then asking whether the rater agrees
    with it.
    """
    if n_frames <= 0:
        return []
    if n_frames <= FRAMES_PER_SHEET_MAX:
        return list(range(n_frames))
    step = (n_frames - 1) / (FRAMES_PER_SHEET_MAX - 1)
    return sorted({round(i * step) for i in range(FRAMES_PER_SHEET_MAX)})


# ---------------------------------------------------------------------------
# Statistics (all parameters fixed here, before any rating existed)
# ---------------------------------------------------------------------------

BOOTSTRAP_ROUNDS = 5000
BOOTSTRAP_SEED = 20260828
PERMUTATION_ROUNDS = 2000

# Adjacent 100 m segments of the same drive are the same road cut into pieces:
# their condition, and PaveScan's error on them, are correlated. An ordinary
# bootstrap that resamples segments independently would treat that shared
# information as independent evidence and return a CI that is too narrow. Blocks
# of 3 consecutive segments (300 m) are resampled instead, within each scan, so a
# whole correlated run travels together.
BOOTSTRAP_BLOCK_SEGMENTS = 3

# Validity preconditions. Each one describes a state in which the arithmetic
# still returns a number but the number means nothing, so they are checked BEFORE
# any band is applied and they override the band.
MIN_RATED_SEGMENTS = 30  # below this the test is underpowered -> INCONCLUSIVE
MIN_RATING_DISTINCT = 3  # a rater using two values has not ranked anything
MIN_RATING_SD = 0.5
MIN_PCI_SD = 2.0  # if PaveScan scores everything alike there is no order to test
MIN_PER_AUC_GROUP = 5  # matches src/validation/stats.MIN_PER_CLASS

# Power, computed rather than asserted: Fisher-z, two-sided alpha 0.05, power
# 0.80, with the standard 1.06 variance inflation for Spearman over Pearson. At
# n = 31 single-clip segments -- what survives once the duplicate scans and the
# clip-straddling buckets are removed -- this test can detect rho ~ 0.50 and no
# smaller, and rho ~ 0.46 on the 36-segment sensitivity set. That figure is
# OPTIMISTIC: it assumes independent segments, and these are autocorrelated, so
# the true detectable effect is larger. A |rho| below it is reported as "too
# small for this sample to resolve", never as a measured absence.
#
# The de-duplication cost real power -- 51 apparent segments became 31 -- and
# that is the correct trade. The 51 included the same road twice.
ALPHA = 0.05
POWER = 0.80


def detectable_rho(n: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """Smallest |rho| this n can detect, ignoring autocorrelation (optimistic)."""
    if n <= 3:
        return float("nan")
    z_alpha = sps.norm.ppf(1 - alpha / 2)
    z_beta = sps.norm.ppf(power)
    z_r = (z_alpha + z_beta) / math.sqrt(n - 3) * math.sqrt(1.06)
    return float(math.tanh(z_r))


# The AUC split. The rating is a 1-5 ordinal, so tertiles land on ties and the
# boundary rule would have to be invented after seeing the ratings. A fixed value
# split cannot be gamed: segments a blind rater called clearly good against ones
# the same rater called clearly bad, with the middle deliberately dropped.
AUC_GOOD_MAX_RATING = 2  # ratings 1-2 = "clearly good"
AUC_BAD_MIN_RATING = 4  # ratings 4-5 = "clearly bad"

# Verdict bands. Primary statistic is the Spearman rho between PaveScan's segment
# PCI and the rater's CONDITION SCORE (6 - rating, so both run higher-is-better).
BAND_STRONG_RHO, BAND_STRONG_CI_LO = 0.60, 0.30
BAND_MODERATE_RHO = 0.40
BAND_WEAK_RHO = 0.20
BAND_INVERTED_RHO = -0.20


def condition_score(rating: int) -> int:
    """Rating (1 best .. 5 worst) -> condition score (5 best .. 1 worst).

    Flipped so the rater's scale runs the same direction as PCI. Without this the
    expected agreement would be a NEGATIVE rho and every band would need a sign
    convention that someone eventually reads backwards.
    """
    return 6 - int(rating)


@dataclass
class RaterAgreement:
    """One rater against PaveScan."""

    rater: str
    n_rated: int
    n_excluded: int
    rho: float | None
    rho_p: float | None
    ci: tuple[float, float] | None
    auc: float | None
    n_good: int
    n_bad: int
    permutation_p: float | None
    null_ci: tuple[float, float] | None
    detectable: float
    validity_failures: list[str] = field(default_factory=list)
    verdict: str = ""


def spearman_rho(pci, cond) -> tuple[float, float]:
    """Spearman between PaveScan PCI and a rater's condition score."""
    r = sps.spearmanr(np.asarray(pci, float), np.asarray(cond, float))
    return float(r.statistic), float(r.pvalue)


def _block_indices(
    rng: np.random.Generator, groups: list[np.ndarray], block: int
) -> np.ndarray:
    """One moving-block resample, blocks drawn within each scan separately."""
    drawn = []
    for idx in groups:
        n = len(idx)
        if n == 0:
            continue
        n_blocks = max(1, math.ceil(n / block))
        starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
        pieces = [idx[s : s + block] for s in starts]
        drawn.append(np.concatenate(pieces)[:n])
    return np.concatenate(drawn) if drawn else np.array([], dtype=int)


def block_bootstrap_ci(
    pci,
    cond,
    scan_ids: list[str],
    *,
    rounds: int = BOOTSTRAP_ROUNDS,
    block: int = BOOTSTRAP_BLOCK_SEGMENTS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95% CI for the Spearman rho, resampling blocks of consecutive segments.

    Rows must already be in route order within each scan; `scan_ids` supplies the
    grouping so a block never straddles two different drives.
    """
    pci = np.asarray(pci, float)
    cond = np.asarray(cond, float)
    scans = np.asarray(scan_ids)
    order = np.arange(len(pci))
    groups = [order[scans == s] for s in dict.fromkeys(scan_ids)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(rounds):
        idx = _block_indices(rng, groups, block)
        # A resample can land on constant values; Spearman is undefined there.
        # Those draws are dropped rather than counted as rho = 0, which would
        # drag the CI toward the null for free.
        if len(idx) < 4 or len(set(cond[idx])) < 2 or len(set(pci[idx])) < 2:
            continue
        draws.append(sps.spearmanr(pci[idx], cond[idx]).statistic)
    if not draws:
        return (float("nan"), float("nan"))
    arr = np.asarray(draws, float)
    return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))


def permutation_null(
    pci,
    cond,
    *,
    rounds: int = PERMUTATION_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, tuple[float, float]]:
    """Negative control: shuffle the ratings and see what chance alone scores.

    Returns (add-one p-value, central 95% of the null). A rho that sits inside
    its own null is not evidence however comfortably it lands in a band. The
    add-one is not a rounding nicety: the observed labelling is itself one of the
    arrangements being counted, so a permutation test can never justify p = 0.
    """
    pci = np.asarray(pci, float)
    cond = np.asarray(cond, float)
    observed = sps.spearmanr(pci, cond).statistic
    rng = np.random.default_rng(seed)
    draws = np.empty(rounds)
    for i in range(rounds):
        draws[i] = sps.spearmanr(pci, rng.permutation(cond)).statistic
    p = float((np.count_nonzero(np.abs(draws) >= abs(observed)) + 1) / (rounds + 1))
    return p, (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def good_bad_auc(pci, ratings) -> tuple[float | None, int, int]:
    """P(PCI of a rater-good segment > PCI of a rater-bad one), ties at 0.5."""
    pci = np.asarray(pci, float)
    ratings = np.asarray(ratings, int)
    good = pci[ratings <= AUC_GOOD_MAX_RATING]
    bad = pci[ratings >= AUC_BAD_MIN_RATING]
    if len(good) < MIN_PER_AUC_GROUP or len(bad) < MIN_PER_AUC_GROUP:
        return None, len(good), len(bad)
    u = sps.mannwhitneyu(good, bad, alternative="two-sided").statistic
    return float(u / (len(good) * len(bad))), len(good), len(bad)


def inter_rater(a, b) -> tuple[float, float]:
    """Spearman between two raters' scores on the same segments."""
    r = sps.spearmanr(np.asarray(a, float), np.asarray(b, float))
    return float(r.statistic), float(r.pvalue)


def check_validity(pci, ratings, n_rated: int) -> list[str]:
    """Preconditions that void the verdict regardless of what rho comes out."""
    fails = []
    if n_rated < MIN_RATED_SEGMENTS:
        fails.append(
            f"only {n_rated} rated segments (need >= {MIN_RATED_SEGMENTS}); "
            "the sample cannot resolve a real effect from noise"
        )
    if len(set(np.asarray(ratings).tolist())) < MIN_RATING_DISTINCT:
        fails.append(
            f"the rater used fewer than {MIN_RATING_DISTINCT} distinct values; "
            "no ordering was actually expressed"
        )
    if float(np.std(np.asarray(ratings, float))) < MIN_RATING_SD:
        fails.append(
            f"rating spread sd < {MIN_RATING_SD}; the rater called the whole "
            "route the same thing"
        )
    if float(np.std(np.asarray(pci, float))) < MIN_PCI_SD:
        fails.append(
            f"PaveScan PCI spread sd < {MIN_PCI_SD}; there is no PaveScan "
            "ordering to agree or disagree with"
        )
    return fails


def verdict_for(
    rho: float | None,
    ci: tuple[float, float] | None,
    permutation_p: float | None,
    validity_failures: list[str],
) -> str:
    """The pre-registered bands. No band may be edited after a rating exists."""
    if validity_failures:
        return "VOID - " + "; ".join(validity_failures)
    if rho is None or ci is None or any(math.isnan(v) for v in (rho, *ci)):
        return "INCONCLUSIVE - the statistic could not be computed on this sample."
    lo, hi = ci
    if permutation_p is not None and permutation_p > ALPHA:
        return (
            f"NO AGREEMENT - rho {rho:+.2f}, but shuffling the ratings reproduces "
            f"it (permutation p = {permutation_p:.3f}). This is 'we measured no "
            "relationship', NOT 'we measured the opposite'."
        )
    if rho <= BAND_INVERTED_RHO and hi < 0:
        return (
            f"INVERTED - rho {rho:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}). PaveScan "
            "ranks the road backwards against a blind rater of the same footage."
        )
    if rho >= BAND_STRONG_RHO and lo > BAND_STRONG_CI_LO:
        return (
            f"STRONG - rho {rho:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}). PaveScan's "
            "segment order agrees with a blind rating of the same footage."
        )
    if rho >= BAND_MODERATE_RHO and lo > 0:
        return (
            f"MODERATE - rho {rho:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}). "
            "Agreement is present but not decisive."
        )
    if rho >= BAND_WEAK_RHO and lo > 0:
        return (
            f"WEAK - rho {rho:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}). Only "
            "slightly better than chance."
        )
    return (
        f"NO AGREEMENT - rho {rho:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}), the "
        "interval includes zero. This is 'we measured no relationship', NOT 'we "
        "measured the opposite'."
    )


# ---------------------------------------------------------------------------
# The null-result write-up, drafted BEFORE the first rating
# ---------------------------------------------------------------------------
#
# Written now so a null cannot later be quietly reframed, dropped, or reported as
# "preliminary". If the verdict comes back NO AGREEMENT, VOID or INCONCLUSIVE,
# this is the text that ships, with the blanks filled from the run.

NULL_RESULT_TEMPLATE = """\
Blind-rating validation: no rank agreement measured.

What was done. {n_rated} segments of 100 m were cut from {n_clips} clips of
dashcam footage already on disk. Each segment was shown as three strips of three
raw frames with no detection boxes and no scores, in a shuffled order under an
anonymous ID. The rating rubric, the statistics, the pass bands and this
paragraph were committed to git before the first sheet was built.

What came back. Spearman rho between PaveScan's segment PCI and the blind rating
was {rho}, 95% block-bootstrap CI {ci}. {permutation_line}

What that means. On this footage PaveScan's ordering of 100 m segments could not
be distinguished from an arbitrary ordering by this test. That is a measured
absence of a relationship. It is not evidence that PaveScan ranks the road
backwards, and it is not evidence that the pipeline is broken -- the same result
would follow from a real but small effect that {n_rated} autocorrelated segments
cannot resolve, since this sample can only detect rho at or above about
{detectable}.

What would change the answer. More road, from more than one drive; a second
independent rater so inter-rater agreement puts a ceiling on what any method
could score here; and a comparison against a published municipal condition index
rather than a rating of the same footage.

What this never claimed. Rank agreement with blind ratings of the same frames,
not PCI accuracy. No ASTM D6433 field survey of this road exists, so there is no
true PCI here to be accurate against.
"""

# Limitations that travel with EVERY result from this test, null or not.
STATED_LIMITATIONS = [
    (
        "Rank agreement with blind ratings on the same footage. Not PCI accuracy "
        "-- no field survey of this road exists to be accurate against."
    ),
    (
        "The rater sees the same frames the detector saw, so a defect invisible "
        "at this camera mount and resolution is invisible to both. This design "
        "cannot detect that shared blind spot."
    ),
    (
        "Seven manhole/utility cover sightings on this footage are not flagged by "
        "the cover judge and still count as pavement damage inside PaveScan's "
        "score, while the rubric tells raters a sound cover is not distress. "
        "Those seven push the two sides apart and are deliberately left in."
    ),
    (
        "One vehicle, one city, one day, six usable clips of a single scan. Two "
        "of the three scan directories on disk turned out to be byte-identical "
        "copies of clips already inside the third and were dropped, which is why "
        "the sample is 31 segments and not the 51 a naive count gives."
    ),
    (
        "Segments along a drive are spatially autocorrelated, which is why the "
        "confidence interval is a block bootstrap and why an underpowered result "
        "has its own verdict instead of being read as a null. At this n the test "
        "resolves rank agreement of about 0.50 and no weaker."
    ),
    (
        "Five 100 m buckets span a join between two clips, where the chainage "
        "credits the gap as zero metres, so they are not contiguous road. They "
        "are excluded from the primary result and reported as a sensitivity "
        "check, never silently dropped."
    ),
    (
        "A model-vision rater is not a certified pavement inspector. Its ratings "
        "are a blind second opinion on the imagery, not a reference standard."
    ),
]
