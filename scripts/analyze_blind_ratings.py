"""Run the Lane V Phase 1 blind-rating analysis and print the pre-registered verdict.

Joins recorded ratings to `sheet_key.json` -- the un-blinding key, opened here for
the first time -- and reports whether PaveScan's 100 m segment PCI orders the road
the way a blind rater of the same footage does.

    VIRTUAL_ENV=...\\pavescan-ai\\.venv uv run --no-project python \\
        scripts/analyze_blind_ratings.py data/validation/blind_rating/ratings_claude.jsonl

Pass more than one ratings file to get inter-rater agreement as well. A rating
pasted out of the phone page can be converted first:

    python scripts/analyze_blind_ratings.py --from-paste "blind-rating-1.0 sheet_001=2 ..." \\
        --write data/validation/blind_rating/ratings_mohamad.jsonl

Every threshold, band, statistic and piece of wording this script prints was
committed in src/validation/blind_rating (commit 3c08684) BEFORE the first
contact sheet existed, and the ratings were committed before this file was
written. The script renders that pre-registration; it decides nothing. Nothing
here may be tuned to move a verdict -- if a number is disappointing, the number
is the result.

ONE NAMED DEVIATION, reported rather than hidden. The pre-registration draws
bootstrap blocks "within a scan", written when the footage was believed to be
three scans. It is one scan (commit 4a354ff), so scan grouping is now a single
group -- and a block of three consecutive segments can then straddle a clip join,
where build_chainage credits the gap as zero metres. That is the exact defect
4a354ff found. Both groupings are therefore printed every run: `scan` is the
pre-registered literal and the verdict is taken from it, `clip` is the faithful
reading of the pre-registration's stated reason. Neither was chosen after seeing
which one flatters the result.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.validation.blind_rating import (
    ALPHA,
    BOOTSTRAP_BLOCK_SEGMENTS,
    BOOTSTRAP_ROUNDS,
    BOOTSTRAP_SEED,
    CANNOT_RATE,
    MIN_PER_AUC_GROUP,
    NULL_RESULT_TEMPLATE,
    PERMUTATION_ROUNDS,
    PRIMARY_EXCLUDES_MULTI_CLIP,
    PROTOCOL_SEGMENT_LEN_M,
    RATING_SCALE,
    RUBRIC_VERSION,
    STATED_LIMITATIONS,
    block_bootstrap_ci,
    check_validity,
    condition_score,
    detectable_rho,
    good_bad_auc,
    inter_rater,
    permutation_null,
    spearman_rho,
    verdict_for,
)

RATINGS_DIR = REPO_ROOT / "data" / "validation" / "blind_rating"
KEY_PATH = RATINGS_DIR / "sheet_key.json"

FRAMING = (
    "Rank agreement with blind ratings on the same footage -- not PCI accuracy. "
    "No ASTM D6433 field survey of this road exists, so there is no true PCI "
    "here to be accurate against."
)

GROUPINGS = ("scan", "clip")
VERDICT_GROUPING = "scan"  # the pre-registered literal

# --------------------------------------------------------------------------
# POST-HOC, added after the round-4 review of 2026-08-29.
#
# Everything above this line renders the pre-registration. Everything below it
# was written AFTER the result existed, and is marked as such wherever it is
# printed or serialised. None of it feeds a statistic, a band or a verdict --
# it reports how fragile the pre-registered number is, and says out loud what
# the pre-registration could not know to say. The pre-registration file itself
# (src/validation/blind_rating.py) is not touched: its commit timestamp is the
# only thing making the result credible, and editing it after the fact would
# spend exactly that.
# --------------------------------------------------------------------------

POST_HOC_PROVENANCE = (
    "post-hoc round-4 review 2026-08-29; never an input to any pre-registered "
    "statistic, band or verdict"
)

SEED_STABILITY_ROUNDS = 20
BLOCK_SWEEP = (1, 3, 5)

QUOTABLE_TEMPLATE = (
    "On {n} blind-rated {seg_len:.0f} m segments from one drive, PaveScan's segment "
    "order had Spearman {rho:+.2f} with a single model-vision rater "
    "(95% block-bootstrap CI {lo:+.2f} to {hi:+.2f}, permutation p {perm:.2f}); "
    "this did not meet the pre-registered agreement bar. Rank agreement on the "
    "same footage, not PCI accuracy."
)

CAVEAT_TEMPLATES = (
    (
        "Effective sample size is closer to {n_clips} than to {n}. One rater, one "
        "drive, {n_clips} clips: Spearman of the clip means is {clip_means:+.2f} "
        "while the Spearman within clips, after each clip's own mean is removed, "
        "is {within_clip:+.2f}. Dropping the single most influential clip ({worst_clip}) "
        "moves the primary rho to {loo_rho:+.2f} (p {loo_p:.2f}). Most of the "
        "agreement is between corridors, not between stretches of the same corridor."
    ),
    (
        "Blindness is SELF-ATTESTED, not enforced. The un-blinding key was written "
        "at {key_mtime} and the ratings file at {ratings_mtime}, in one session, so "
        "the key sat readable on disk for the ~{blind_gap_min:.0f} minutes the rating "
        "took. Commit order proves the ratings were committed before the key was "
        "opened in git; it proves nothing about the rater. The within-clip rho of "
        "{within_clip:+.2f} and notes that are purely visual make peeking unlikely, "
        "not impossible."
    ),
    (
        "The sign of the interval's lower bound turns on the pre-registered block "
        "length, not on the seed: {sweep}. Across {n_seeds} bootstrap seeds at the "
        "pre-registered block of {block}, the lower bound stays within {seed_lo:+.3f} "
        "to {seed_hi:+.3f}. Report the sweep with the interval."
    ),
    (
        "The printed null write-up is the pre-registered template and overstates its "
        "case on this result. Read it with the C2 correction below, never alone."
    ),
    (
        "Sheets for this run were written to disk in route order, so their file "
        "timestamps recover which stretches are adjacent (limitation L2). The rater's "
        "notes show cross-sheet recognition of corridors. Fixed for future builds; "
        "it cannot be undone for this one."
    ),
)

NULL_CORRECTION_C2 = (
    "C2 correction, which must be quoted wherever the null write-up above is "
    "quoted: its fixed sentence -- 'could not be distinguished from an arbitrary "
    "ordering by this test' -- was drafted for a clean null and does not fit this "
    "result, whose permutation control came back significant. The two negative "
    "controls disagree, and that disagreement is itself the finding: the "
    "permutation test treats the segments as exchangeable, the block bootstrap "
    "does not. The bootstrap is the more conservative and it is what the "
    "pre-registered bands read, so NO AGREEMENT stands -- but 'we measured no "
    "relationship at this sample size', never 'the ordering was arbitrary'. The "
    "template ships unedited because editing pre-registered prose after seeing "
    "the number is what a pre-registration exists to prevent."
)

FORBIDDEN_CLAIMS = ("validated", "validates", "accuracy of", "compliant")

# The timestamps that make the result credible. Hard-coded because they are
# history: these commits cannot change, and a downstream reader must be able to
# check the claim without this repo in front of them.
PREREG_COMMITS = (
    {
        "hash": "3c08684",
        "iso": "2026-08-28T15:43:43-04:00",
        "what": "the pre-registration: rubric, statistics, bands, null template",
    },
    {
        "hash": "8df8f45",
        "iso": "2026-08-28T15:49:07-04:00",
        "what": "pre-rating amendment: the frame crop pinned into the protocol",
    },
    {
        "hash": "4a354ff",
        "iso": "2026-08-28T15:59:22-04:00",
        "what": (
            "pre-rating amendment: two byte-identical scans dropped (51 -> 36 "
            "sheets) and the PRIMARY/SENSITIVITY split introduced. The split was "
            "NOT in the 15:43 registration. It did not flatter the result -- the "
            "straddlers it moves out of PRIMARY are the extreme-PCI segments, and "
            "PRIMARY is the weaker of the two numbers."
        ),
    },
    {
        "hash": "14fa1ee",
        "iso": "2026-08-28T23:59:12-04:00",
        "what": "the ratings, committed before the key was opened",
    },
)

POST_HOC_LIMITATIONS = [
    (
        "L1. The 100 m grid used here ran across a chainage axis that concatenates "
        "separate recording runs, so 5 buckets spanned a run boundary; they are "
        "excluded from PRIMARY and reported as SENSITIVITY. The segmentation was "
        "corrected after this analysis was pre-registered and run (Lane B, c15d9ad), "
        "giving 38 segments instead of 36. This result is on the original cut and "
        "has not been recomputed on the corrected one, because that needs new "
        "contact sheets and fresh ratings from a rater who has not seen the key."
    ),
    (
        "L2. The contact sheets for this run were written to disk in route order, so "
        "their file timestamps recover which stretches are adjacent -- a channel the "
        "shuffled sheet IDs were meant to close, and the rater's notes do show "
        "cross-sheet recognition of corridors. Fixed for future builds "
        "(scripts/build_contact_sheets.py writes in sheet-ID order); it cannot be "
        "undone for this run."
    ),
    (
        "L3. The pre-registration says the crop keeps road surface only. On this "
        "footage the top third to two fifths of a strip is sky and horizon, so the "
        "rater saw more than the protocol claims. The crop is pre-registered and was "
        "not changed after the fact; the claim about it is what is wrong."
    ),
]

_VALID_RATINGS = set(RATING_SCALE) | {CANNOT_RATE}


@dataclass(frozen=True)
class Joined:
    """One rated segment, after the key has been opened."""

    sheet_id: str
    scan: str
    segment_index: int
    clips: tuple[int, ...]
    multi_clip: bool
    pci: float  # PaveScan's segment PCI, unrounded
    pci_rounded: int  # the integer the app displays
    rating: int
    cond: int  # 6 - rating, so both scales run higher-is-better


# ---------------------------------------------------------------------------
# Reading ratings
# ---------------------------------------------------------------------------


def _coerce_rating(value, sheet_id: str) -> int | str:
    if value == CANNOT_RATE:
        return CANNOT_RATE
    try:
        rating = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{sheet_id}: rating {value!r} is not a number or {CANNOT_RATE}"
        ) from None
    if rating not in _VALID_RATINGS:
        raise ValueError(
            f"{sheet_id}: rating {rating} is outside the pre-registered scale "
            f"{sorted(RATING_SCALE)} + {CANNOT_RATE}"
        )
    return rating


def read_ratings(path: Path) -> list[dict]:
    """One JSONL rating file -> rows, in file order, ratings validated."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["rating"] = _coerce_rating(row["rating"], row["sheet_id"])
        row.setdefault("note", "")
        rows.append(row)
    return rows


def parse_pasted(text: str) -> list[dict]:
    """The phone page's one-line output -> the same rows a JSONL file gives.

    Format: `blind-rating-1.0 sheet_001=2 sheet_002=X ...`. The rubric version
    leads deliberately: a pasted string is the one input a human produces by
    hand, and an old paste must never be analysed silently under a newer scale.
    """
    parts = text.split()
    if not parts or parts[0] != RUBRIC_VERSION:
        got = parts[0] if parts else "(empty)"
        raise ValueError(
            f"rubric version mismatch: expected {RUBRIC_VERSION}, got {got}"
        )
    rows = []
    for token in parts[1:]:
        sheet_id, _, value = token.partition("=")
        rows.append(
            {
                "sheet_id": sheet_id,
                "rating": _coerce_rating(value, sheet_id),
                "note": "",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# The join -- this is where the key is opened
# ---------------------------------------------------------------------------


def join(rows: list[dict], key: dict) -> tuple[list[Joined], int]:
    """Ratings + un-blinding key -> rated segments in ROUTE order, and the X count.

    Route order, not sheet-ID order. Sheet IDs are shuffled by design, so file
    order says nothing about position on the road; the block bootstrap resamples
    runs of consecutive segments, and handing it shuffled rows would quietly undo
    the block it depends on.
    """
    by_id = {s["sheet_id"]: s for s in key["sheets"]}
    seen = set()
    joined = []
    n_cannot_rate = 0
    for row in rows:
        sheet_id = row["sheet_id"]
        if sheet_id not in by_id:
            raise KeyError(
                f"{sheet_id} is not in the key -- rated against a different sheet set?"
            )
        if sheet_id in seen:
            # Two pastes concatenated, or a file appended to rather than
            # rewritten. Counting the sheet twice would inflate n and narrow
            # every interval, and the missing-rating check below cannot catch it
            # because a duplicate plus a missing sheet still balances.
            raise ValueError(
                f"{sheet_id} is rated more than once. A sheet counted twice "
                "inflates n and narrows every interval."
            )
        seen.add(sheet_id)
        if row["rating"] == CANNOT_RATE:
            n_cannot_rate += 1
            continue
        sheet = by_id[sheet_id]
        rating = int(row["rating"])
        joined.append(
            Joined(
                sheet_id=sheet_id,
                scan=sheet["scan"],
                segment_index=int(sheet["segment_index"]),
                clips=tuple(sheet["clips"]),
                multi_clip=bool(sheet["multi_clip"]),
                pci=float(sheet.get("pci_exact", sheet["pci"])),
                pci_rounded=int(sheet["pci"]),
                rating=rating,
                cond=condition_score(rating),
            )
        )
    missing = sorted(set(by_id) - seen)
    if missing:
        raise ValueError(
            f"{len(missing)} sheet(s) have no rating: {', '.join(missing)}. "
            "A partial rating set would silently shrink the sample."
        )
    return sorted(joined, key=lambda j: (j.scan, j.segment_index)), n_cannot_rate


def primary_set(joined: list[Joined]) -> list[Joined]:
    """Single-clip segments -- real, contiguous 100 m of road."""
    if not PRIMARY_EXCLUDES_MULTI_CLIP:
        return list(joined)
    return [j for j in joined if not j.multi_clip]


def sensitivity_set(joined: list[Joined]) -> list[Joined]:
    """Every rated segment, clip-straddlers included."""
    return list(joined)


def group_keys(joined: list[Joined], grouping: str) -> list[str]:
    """The bootstrap's grouping labels. A block never crosses a group boundary."""
    if grouping not in GROUPINGS:
        raise ValueError(f"unknown grouping {grouping!r}; expected one of {GROUPINGS}")
    if grouping == "scan":
        return [j.scan for j in joined]
    # A straddler is filed under its first clip; it only ever appears in the
    # sensitivity set, where the straddle itself is the thing being tested.
    return [f"clip {j.clips[0]}" for j in joined]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def auc_line(pci, ratings) -> str:
    """The pre-registered good-vs-bad AUC, or why it could not be computed."""
    auc, n_good, n_bad = good_bad_auc(pci, ratings)
    if auc is None:
        return (
            f"AUC not computed: {n_good} good / {n_bad} bad, floor {MIN_PER_AUC_GROUP} "
            "per group. The split is the pre-registered one and was not moved to "
            "produce a number."
        )
    return f"AUC {auc:.2f} on {n_good} clearly-good vs {n_bad} clearly-bad segments"


def inter_rater_section(by_rater: dict[str, list[int]]) -> str:
    names = sorted(by_rater)
    if len(names) < 2:
        return (
            "Inter-rater agreement: NOT AVAILABLE -- one rater only. This is a "
            "limitation, not an omission. Agreement between two independent "
            "raters of the same frames is the ceiling on what any method could "
            "score on this footage; without it there is no way to tell a low "
            "number here from footage that is simply hard to rate."
        )
    lines = ["Inter-rater agreement:"]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            rho, p = inter_rater(by_rater[a], by_rater[b])
            lines.append(f"  {a} vs {b}: rho {rho:+.2f} (p {p:.4f})")
    return "\n".join(lines)


def analyse(rows: list[Joined], label: str) -> dict:
    """Every pre-registered statistic for one set of rated segments."""
    pci = [j.pci for j in rows]
    cond = [j.cond for j in rows]
    ratings = [j.rating for j in rows]
    failures = check_validity(pci, ratings, len(rows))
    rho, p = spearman_rho(pci, cond)
    perm_p, null_ci = permutation_null(pci, cond)
    cis = {g: block_bootstrap_ci(pci, cond, group_keys(rows, g)) for g in GROUPINGS}
    rho_rounded, _ = spearman_rho([j.pci_rounded for j in rows], cond)
    return {
        "label": label,
        "n": len(rows),
        "n_clips": len({c for j in rows for c in j.clips}),
        "rho": rho,
        "p": p,
        "rho_rounded_pci": rho_rounded,
        "cis": cis,
        "permutation_p": perm_p,
        "null_ci": null_ci,
        "auc": auc_line(pci, ratings),
        "detectable": detectable_rho(len(rows)),
        "validity_failures": failures,
        "verdict": verdict_for(rho, cis[VERDICT_GROUPING], perm_p, failures),
        "groups": {g: len(set(group_keys(rows, g))) for g in GROUPINGS},
    }


# ---------------------------------------------------------------------------
# Post-hoc robustness. Computed, never typed: a caveat carrying a number that
# nothing recomputes is the same failure as a result carrying one.
# ---------------------------------------------------------------------------


def _clips_of(rows: list[Joined]) -> dict[int, list[Joined]]:
    """Rated segments grouped by their first clip, in route order."""
    by_clip: dict[int, list[Joined]] = {}
    for j in rows:
        by_clip.setdefault(j.clips[0], []).append(j)
    return by_clip


def within_clip_rho(rows: list[Joined]) -> tuple[float, float, int]:
    """Spearman after each clip's own mean is removed from both sides.

    Adjacent 100 m of one corridor share a surface, a mount and a lighting
    condition. Agreement that survives removing the clip mean is agreement
    about stretches; agreement that does not is agreement about corridors, and
    six corridors is a much smaller experiment than thirty-one stretches.
    """
    pci_r: list[float] = []
    cond_r: list[float] = []
    for group in _clips_of(rows).values():
        if len(group) < 2:
            continue
        mean_pci = fmean(j.pci for j in group)
        mean_cond = fmean(j.cond for j in group)
        pci_r += [j.pci - mean_pci for j in group]
        cond_r += [j.cond - mean_cond for j in group]
    if len(pci_r) < 4:
        return float("nan"), float("nan"), len(pci_r)
    rho, p = spearman_rho(pci_r, cond_r)
    return rho, p, len(pci_r)


def clip_means_rho(rows: list[Joined]) -> tuple[float, float, int]:
    """Spearman between clips, one point per clip."""
    groups = _clips_of(rows)
    if len(groups) < 3:
        return float("nan"), float("nan"), len(groups)
    pci = [fmean(j.pci for j in g) for g in groups.values()]
    cond = [fmean(j.cond for j in g) for g in groups.values()]
    rho, p = spearman_rho(pci, cond)
    return rho, p, len(groups)


def leave_one_clip_out(rows: list[Joined]) -> list[dict]:
    """The primary rho with each clip dropped in turn, worst first."""
    groups = _clips_of(rows)
    out = []
    for clip in sorted(groups):
        kept = [j for j in rows if j.clips[0] != clip]
        if len(kept) < 4:
            continue
        rho, p = spearman_rho([j.pci for j in kept], [j.cond for j in kept])
        out.append({"dropped_clip": clip, "n": len(kept), "rho": rho, "p": p})
    return sorted(out, key=lambda r: r["rho"])


def block_length_sweep(rows: list[Joined], grouping: str = VERDICT_GROUPING) -> dict:
    """The pre-registered CI recomputed at other block lengths.

    The block length is pre-registered and is not being re-chosen here. This
    reports how much of the interval's sign is the block length's doing.
    """
    pci = [j.pci for j in rows]
    cond = [j.cond for j in rows]
    keys = group_keys(rows, grouping)
    return {
        str(b): list(block_bootstrap_ci(pci, cond, keys, block=b)) for b in BLOCK_SWEEP
    }


def seed_stability(rows: list[Joined], grouping: str = VERDICT_GROUPING) -> dict:
    """The pre-registered CI over many seeds -- is the seed doing the work?"""
    pci = [j.pci for j in rows]
    cond = [j.cond for j in rows]
    keys = group_keys(rows, grouping)
    los, his = [], []
    for k in range(SEED_STABILITY_ROUNDS):
        lo, hi = block_bootstrap_ci(pci, cond, keys, seed=BOOTSTRAP_SEED + k)
        los.append(lo)
        his.append(hi)
    return {
        "seeds": SEED_STABILITY_ROUNDS,
        "block": BOOTSTRAP_BLOCK_SEGMENTS,
        "lower_bound_range": [min(los), max(los)],
        "upper_bound_range": [min(his), max(his)],
        "lower_bound_crosses_zero_every_seed": max(los) < 0,
    }


def robustness(rows: list[Joined]) -> dict:
    """Every post-hoc sensitivity check, on one set of rated segments."""
    wc_rho, wc_p, wc_n = within_clip_rho(rows)
    cm_rho, cm_p, cm_n = clip_means_rho(rows)
    return {
        "provenance": POST_HOC_PROVENANCE,
        "within_clip": {
            "rho": wc_rho,
            "p": wc_p,
            "n": wc_n,
            "method": "clip mean removed from both sides, then Spearman",
        },
        "clip_means": {"rho": cm_rho, "p": cm_p, "n_clips": cm_n},
        "leave_one_clip_out": leave_one_clip_out(rows),
        "block_length_sweep": block_length_sweep(rows),
        "seed_stability": seed_stability(rows),
    }


def format_robustness(rob: dict) -> str:
    wc, cm = rob["within_clip"], rob["clip_means"]
    loo = rob["leave_one_clip_out"]
    sweep = rob["block_length_sweep"]
    seed = rob["seed_stability"]
    out = [
        "--- POST-HOC ROBUSTNESS (round-4 review, NOT pre-registered) ---",
        (
            f"  within clips (clip mean removed)  rho {wc['rho']:+.3f}  "
            f"(p {wc['p']:.4f}, n {wc['n']})"
        ),
        (
            f"  between clips (one point per clip) rho {cm['rho']:+.3f}  "
            f"(p {cm['p']:.4f}, {cm['n_clips']} clips)"
        ),
    ]
    if loo:
        worst = loo[0]
        out.append(
            f"  drop one clip, worst case: without clip {worst['dropped_clip']} "
            f"rho {worst['rho']:+.3f} (p {worst['p']:.4f}, n {worst['n']})"
        )
        out.append(
            "    all: "
            + ", ".join(f"-{r['dropped_clip']}:{r['rho']:+.2f}" for r in loo)
        )
    out.append(
        "  CI by block length: "
        + ", ".join(f"block {b} {lo:+.3f}..{hi:+.3f}" for b, (lo, hi) in sweep.items())
    )
    out.append(
        f"  lower bound over {seed['seeds']} seeds at block {seed['block']}: "
        f"{seed['lower_bound_range'][0]:+.3f} to {seed['lower_bound_range'][1]:+.3f}"
    )
    return "\n".join(out)


def format_set(res: dict) -> str:
    lo, hi = res["cis"][VERDICT_GROUPING]
    out = [
        f"--- {res['label']} : n = {res['n']} segments ---",
        f"  Spearman rho            {res['rho']:+.3f}  (p {res['p']:.4f})",
        (
            f"  95% CI, {VERDICT_GROUPING}-grouped     {lo:+.3f} to {hi:+.3f}   "
            f"[PRE-REGISTERED, verdict taken from this]"
        ),
    ]
    for g in GROUPINGS:
        if g == VERDICT_GROUPING:
            continue
        glo, ghi = res["cis"][g]
        out.append(
            f"  95% CI, {g}-grouped     {glo:+.3f} to {ghi:+.3f}   "
            f"[deviation, reported not chosen: {res['groups'][g]} groups]"
        )
    out += [
        (
            f"  permutation null        p {res['permutation_p']:.4f}, "
            f"chance spans {res['null_ci'][0]:+.3f} to {res['null_ci'][1]:+.3f}"
        ),
        f"  {res['auc']}",
        (
            f"  smallest rho this n can detect  {res['detectable']:.2f} "
            "(optimistic: assumes independent segments, these are not)"
        ),
        f"  robustness: rho on the app's rounded PCI  {res['rho_rounded_pci']:+.3f}",
    ]
    if res["validity_failures"]:
        for f in res["validity_failures"]:
            out.append(f"  VALIDITY FAILURE: {f}")
    else:
        out.append("  validity preconditions: all pass")
    out.append(f"  VERDICT: {res['verdict']}")
    return "\n".join(out)


def is_null(verdict: str) -> bool:
    return verdict.startswith(("NO AGREEMENT", "VOID", "INCONCLUSIVE"))


# ---------------------------------------------------------------------------
# The machine-readable result. One artifact, quoted -- never recomputed -- by
# the Evidence page, a report, or anything recruiter-facing. A second surface
# that recalculates this number is a second surface that can disagree with it.
# ---------------------------------------------------------------------------


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def quotable_sentence(primary: dict) -> str:
    """The one sentence anything outside this repo may quote."""
    lo, hi = primary["cis"][VERDICT_GROUPING]
    return QUOTABLE_TEMPLATE.format(
        n=primary["n"],
        seg_len=PROTOCOL_SEGMENT_LEN_M,
        rho=primary["rho"],
        lo=lo,
        hi=hi,
        perm=primary["permutation_p"],
    )


def caveats(primary: dict, rob: dict, key_mtime: float, ratings_mtime: float) -> list:
    """The caveats, with every number filled in from the run that just ran."""
    loo = rob["leave_one_clip_out"]
    worst = (
        loo[0]
        if loo
        else {"dropped_clip": "n/a", "rho": float("nan"), "p": float("nan")}
    )
    seed = rob["seed_stability"]
    sweep = ", ".join(
        f"block {b} gives {lo:+.2f} to {hi:+.2f}"
        for b, (lo, hi) in rob["block_length_sweep"].items()
    )
    filled = [
        CAVEAT_TEMPLATES[0].format(
            n=primary["n"],
            n_clips=primary["n_clips"],
            clip_means=rob["clip_means"]["rho"],
            within_clip=rob["within_clip"]["rho"],
            worst_clip=worst["dropped_clip"],
            loo_rho=worst["rho"],
            loo_p=worst["p"],
        ),
        CAVEAT_TEMPLATES[1].format(
            key_mtime=_iso(key_mtime),
            ratings_mtime=_iso(ratings_mtime),
            blind_gap_min=max(ratings_mtime - key_mtime, 0) / 60.0,
            within_clip=rob["within_clip"]["rho"],
        ),
        CAVEAT_TEMPLATES[2].format(
            sweep=sweep,
            n_seeds=seed["seeds"],
            block=seed["block"],
            seed_lo=seed["lower_bound_range"][0],
            seed_hi=seed["lower_bound_range"][1],
        ),
        CAVEAT_TEMPLATES[3],
        CAVEAT_TEMPLATES[4],
    ]
    return filled


def _set_json(res: dict) -> dict:
    lo, hi = res["cis"][VERDICT_GROUPING]
    return {
        "label": res["label"],
        "n": res["n"],
        "n_clips": res["n_clips"],
        "rho": res["rho"],
        "p": res["p"],
        "rho_on_rounded_pci": res["rho_rounded_pci"],
        "ci_95": [lo, hi],
        "ci_95_grouping": VERDICT_GROUPING,
        "ci_95_by_grouping": {g: list(v) for g, v in res["cis"].items()},
        "permutation_p": res["permutation_p"],
        "permutation_null_ci": list(res["null_ci"]),
        "auc": res["auc"],
        "smallest_detectable_rho": res["detectable"],
        "validity_failures": res["validity_failures"],
        "verdict": res["verdict"],
    }


def build_result(
    primary: dict,
    sensitivity: dict,
    rob: dict,
    *,
    rater: str,
    ratings_path: Path,
    key_path: Path,
    inter_rater_text: str,
) -> dict:
    """Everything a downstream surface is allowed to quote, in one object."""
    key_mtime = key_path.stat().st_mtime
    ratings_mtime = ratings_path.stat().st_mtime
    return {
        "schema": "pavescan.blind_rating.result/1",
        "generated_by": "scripts/analyze_blind_ratings.py",
        "phase": "Lane V Phase 1",
        "rubric_version": RUBRIC_VERSION,
        "framing": FRAMING,
        "headline": "quotable_sentence",
        "quotable_sentence": quotable_sentence(primary),
        "never_say": list(FORBIDDEN_CLAIMS)
        + ["agrees with blind ratings", "the sensitivity number on its own"],
        "verdict": primary["verdict"],
        "verdict_taken_from": "PRIMARY, scan-grouped CI (the pre-registered literal)",
        "primary": _set_json(primary),
        "sensitivity": _set_json(sensitivity),
        "robustness_post_hoc": rob,
        "caveats": caveats(primary, rob, key_mtime, ratings_mtime),
        "caveats_provenance": POST_HOC_PROVENANCE,
        "null_correction_C2": NULL_CORRECTION_C2,
        "inter_rater": inter_rater_text,
        "protocol": {
            "segment_length_m": PROTOCOL_SEGMENT_LEN_M,
            "bootstrap_rounds": BOOTSTRAP_ROUNDS,
            "bootstrap_block_segments": BOOTSTRAP_BLOCK_SEGMENTS,
            "permutation_rounds": PERMUTATION_ROUNDS,
            "alpha": ALPHA,
            "primary_excludes_multi_clip": PRIMARY_EXCLUDES_MULTI_CLIP,
        },
        "pre_registration": {
            "file": "src/validation/blind_rating.py",
            "commits": PREREG_COMMITS,
            "note": (
                "The pre-registration was committed before any contact sheet "
                "existed and has not been edited since the first rating. The two "
                "amendments below are both pre-rating, and one of them "
                "introduced the PRIMARY/SENSITIVITY split -- it was not in the "
                "original 15:43 registration."
            ),
        },
        "rating": {
            "rater": rater,
            "file": ratings_path.as_posix(),
            "file_mtime": _iso(ratings_mtime),
            "key_file_mtime": _iso(key_mtime),
            "blindness": (
                "self-attested: the key was on disk and readable while the rating "
                "was produced, in the same session"
            ),
        },
        "limitations": list(STATED_LIMITATIONS) + POST_HOC_LIMITATIONS,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ratings", nargs="*", type=Path, help="ratings_*.jsonl file(s)")
    ap.add_argument("--key", type=Path, default=KEY_PATH, help="the un-blinding key")
    ap.add_argument("--from-paste", help="a line copied out of the phone rating page")
    ap.add_argument(
        "--write", type=Path, help="write --from-paste to this JSONL and exit"
    )
    ap.add_argument(
        "--json",
        type=Path,
        help="write the machine-readable result here (one rater only)",
    )
    args = ap.parse_args()

    if args.from_paste:
        rows = parse_pasted(args.from_paste)
        if not args.write:
            print("--from-paste needs --write <path>")
            return 1
        args.write.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        print(f"wrote {len(rows)} ratings -> {args.write}")
        return 0

    if not args.ratings:
        ap.error("give at least one ratings file")

    key = json.loads(args.key.read_text(encoding="utf-8"))
    if key.get("rubric_version") != RUBRIC_VERSION:
        print(f"key is rubric {key.get('rubric_version')}, expected {RUBRIC_VERSION}")
        return 1

    print("=" * 78)
    print("BLIND-RATING VALIDATION -- PaveScan segment PCI vs a blind rating of the")
    print("same footage. Lane V Phase 1.")
    print("=" * 78)
    print(f"\n{FRAMING}\n")
    print(
        f"Protocol: rubric {RUBRIC_VERSION}, {PROTOCOL_SEGMENT_LEN_M:.0f} m segments, "
        f"{BOOTSTRAP_ROUNDS} bootstrap rounds in blocks of {BOOTSTRAP_BLOCK_SEGMENTS}, "
        f"{PERMUTATION_ROUNDS} permutations, alpha {ALPHA}."
    )
    print(f"Key: {args.key}")

    by_rater: dict[str, list[int]] = {}
    verdicts = []
    sets: dict[str, dict] = {}
    for path in args.ratings:
        rater = path.stem.replace("ratings_", "")
        rows = read_ratings(path)
        joined, n_x = join(rows, key)
        by_rater[rater] = [j.cond for j in joined]
        print(f"\n{'=' * 78}\nRATER: {rater}   ({path})")
        print(
            f"{len(rows)} ratings, {n_x} marked {CANNOT_RATE} and dropped, "
            f"{len(joined)} rated segments joined to the key."
        )
        for label, rows_set in (
            ("PRIMARY (single-clip segments)", primary_set(joined)),
            ("SENSITIVITY (adds clip-straddlers)", sensitivity_set(joined)),
        ):
            res = analyse(rows_set, label)
            print()
            print(format_set(res))
            if label.startswith("PRIMARY"):
                verdicts.append((rater, res))
                rob = robustness(rows_set)
                print()
                print(format_robustness(rob))
                sets[rater] = {"primary": res, "robustness": rob, "path": path}
            else:
                sets[rater]["sensitivity"] = res

    print(f"\n{'=' * 78}")
    inter = inter_rater_section(by_rater)
    print(inter)

    for rater, res in verdicts:
        if is_null(res["verdict"]):
            print(
                f"\n{'=' * 78}\nNULL-RESULT WRITE-UP ({rater}) -- drafted before the first rating"
            )
            print("=" * 78)
            lo, hi = res["cis"][VERDICT_GROUPING]
            perm = (
                f"Shuffling the ratings reproduced it (permutation p = "
                f"{res['permutation_p']:.3f})."
                if res["permutation_p"] > ALPHA
                else f"A label-shuffle null put chance at p = {res['permutation_p']:.3f}."
            )
            print(
                NULL_RESULT_TEMPLATE.format(
                    n_rated=res["n"],
                    n_clips=res["n_clips"],
                    rho=f"{res['rho']:+.2f}",
                    ci=f"{lo:+.2f} to {hi:+.2f}",
                    permutation_line=perm,
                    detectable=f"{res['detectable']:.2f}",
                )
            )

    print(f"\n{'=' * 78}\nLIMITATIONS THAT TRAVEL WITH THIS RESULT\n{'=' * 78}")
    for i, limitation in enumerate(
        list(STATED_LIMITATIONS) + POST_HOC_LIMITATIONS, start=1
    ):
        print(f"{i}. {limitation}")

    if args.json:
        if len(sets) != 1:
            print(
                f"\n--json writes the result for ONE rater; {len(sets)} were "
                "analysed. Run it with the single pre-registered ratings file."
            )
            return 1
        rater, s = next(iter(sets.items()))
        result = build_result(
            s["primary"],
            s["sensitivity"],
            s["robustness"],
            rater=rater,
            ratings_path=s["path"],
            key_path=args.key,
            inter_rater_text=inter,
        )
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )
        print(f"\n{'=' * 78}\nTHE QUOTABLE SENTENCE (never without the caveats)")
        print("=" * 78)
        print(result["quotable_sentence"])
        for i, c in enumerate(result["caveats"], start=1):
            print(f"\nCaveat {i}. {c}")
        print(f"\n{NULL_CORRECTION_C2}")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
