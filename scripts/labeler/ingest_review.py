"""Turn Mohamad's phone reply into verified labels.

The review is ten minutes on a phone, so the answer format has to survive being
typed with a thumb. He replies with the sheet's numbers and a word:

    12 cover, 15 pothole, 33 other
    12: cover
    15 = pothole
    1-4 crack
    everything else ok

and all of those mean the same thing here. The parser is deliberately generous
about punctuation and wording and completely ungenerous about anything else: a
word it does not recognise is reported back rather than guessed at, because a
mis-parsed label is worse than a missing one -- it becomes ground truth.

Anything he does not mention keeps whatever the store already had. Silence is
not a verdict, and treating it as one would manufacture an acceptance set out
of the crops he ran out of time for.

The rows written are `source: human`, which is the only source the protocol
lets gate a retrain.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from contact_sheet import needs_review

from src.labels import LabelError, append, load_schema, read_rows

# What he might reasonably type, and what the schema calls it. The left-hand
# side is everyday words, because nobody reviewing on a phone should have to
# remember an enum.
SYNONYMS = {
    "cover": "cover",
    "manhole": "cover",
    "lid": "cover",
    "utility": "cover",
    "grate": "grate",
    "drain": "grate",
    "grating": "grate",
    "pothole": "pothole",
    "hole": "pothole",
    "crack": "crack",
    "cracking": "crack",
    "shadow": "shadow",
    "shade": "shadow",
    "nothing": "not_damage",
    "none": "not_damage",
    "ok": "not_damage",
    "okay": "not_damage",
    "clean": "not_damage",
    "fine": "not_damage",
    "good": "not_damage",
    "not_damage": "not_damage",
    "notdamage": "not_damage",
    "patch": "not_damage",
    "marking": "not_damage",
    "joint": "not_damage",
    "other": "other",
    "unsure": "other",
    "unclear": "other",
    "dunno": "other",
}

# "12 cover", "12: cover", "12 = cover", "1-4 crack", "1 to 4 crack"
_ENTRY = re.compile(
    r"(?P<first>\d+)\s*(?:(?:-|–|to)\s*(?P<last>\d+))?\s*[:=]?\s*(?P<label>[A-Za-z_]+)"
)


def parse_reply(text: str) -> tuple[dict[int, str], list[str]]:
    """`({index: class}, unrecognised)` from whatever he typed."""
    labels: dict[int, str] = {}
    unknown: list[str] = []

    for match in _ENTRY.finditer(text or ""):
        word = match.group("label").lower().strip("_")
        label = SYNONYMS.get(word)
        if label is None:
            unknown.append(match.group(0).strip())
            continue
        first = int(match.group("first"))
        last = int(match.group("last") or first)
        if last < first or last - first > 200:
            unknown.append(match.group(0).strip())
            continue
        for index in range(first, last + 1):
            labels[index] = label
    return labels, unknown


def ingest(
    reply: str,
    *,
    store: Path | None = None,
    reviewer: str = "Mohamad",
    verified_at: str | None = None,
    limit: int = 60,
) -> dict:
    """Write one `human` row per number he answered.

    The sheet is rebuilt from the store rather than trusted from a saved list,
    so an index means the same crop it meant when the sheet was made -- as long
    as the store has not been appended to since. It has a hash for that; the
    ledger records it.
    """
    labels, unknown = parse_reply(reply)
    rows = read_rows(store)
    sheet = needs_review(rows, limit)
    stamp = verified_at or datetime.now().astimezone().isoformat(timespec="seconds")
    schema = load_schema()

    written = 0
    out_of_range: list[int] = []
    changed: list[str] = []
    for index, label in sorted(labels.items()):
        if not 1 <= index <= len(sheet):
            out_of_range.append(index)
            continue
        base = sheet[index - 1]
        if label != base["class"]:
            changed.append(f"{index}: {base['class']} -> {label}")
        row = {
            **{
                key: base[key]
                for key in ("image", "scan_id", "frame", "bbox", "frame_size")
            },
            "id": f"{base['id']}#human",
            "class": label,
            "source": "human",
            "licence": base["licence"],
            "reviewer": reviewer,
            "verified_at": stamp,
            "detector_class": base.get("detector_class"),
            "detector_confidence": base.get("detector_confidence"),
            "notes": f"sheet index {index}",
        }
        try:
            append(row, store=store, schema=schema)
        except LabelError as exc:
            if "already" not in str(exc):
                raise
            continue
        written += 1

    return {
        "n_verified": written,
        "n_answered": len(labels),
        "sheet_size": len(sheet),
        "corrections": changed,
        "unrecognised": unknown,
        "out_of_range": out_of_range,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reply", help="his message, quoted")
    parser.add_argument("--reply-file", type=Path)
    parser.add_argument("--reviewer", default="Mohamad")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--store", type=Path, default=None)
    args = parser.parse_args()

    if not args.reply and not args.reply_file:
        parser.error("give --reply or --reply-file")
    text = args.reply or args.reply_file.read_text(encoding="utf-8")
    print(
        json.dumps(
            ingest(text, store=args.store, reviewer=args.reviewer, limit=args.limit),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
