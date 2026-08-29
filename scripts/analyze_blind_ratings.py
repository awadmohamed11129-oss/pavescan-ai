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
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.validation.blind_rating import (
    ALPHA,
    BOOTSTRAP_BLOCK_SEGMENTS,
    BOOTSTRAP_ROUNDS,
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ratings", nargs="*", type=Path, help="ratings_*.jsonl file(s)")
    ap.add_argument("--key", type=Path, default=KEY_PATH, help="the un-blinding key")
    ap.add_argument("--from-paste", help="a line copied out of the phone rating page")
    ap.add_argument(
        "--write", type=Path, help="write --from-paste to this JSONL and exit"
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

    print(f"\n{'=' * 78}")
    print(inter_rater_section(by_rater))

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
    for i, limitation in enumerate(STATED_LIMITATIONS, start=1):
        print(f"{i}. {limitation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
