"""Run a vision model over every crop and record what it thinks each one is.

Split into two halves on purpose, because the interesting half is not the one
that is automated:

``--prepare``  lays every unproposed crop onto numbered sheets sized for a
               vision model's input, and writes a manifest saying which sheet
               cell is which label id.
``--ingest``   takes the model's answers back and appends one `claude-vision`
               row per crop.

Why not one command that calls an API: there is no API key on this machine, so
the proposer here IS the session's own vision, reading the prepared sheets with
its Read tool. That is a real method and the manifest makes it a repeatable
one — the same sheets and the same answer format work unchanged against the
Anthropic API the day a key exists, and the `proposer` field records which was
used, so nobody has to guess later how a label came to be.

Sheet size is chosen for the reader, not for the page. A vision model resizes
an image so its long side is about 1568 px, so a 60-crop sheet arrives with
65 px cells and the model is guessing. Fifteen crops on a 1232x1250 sheet
arrive at roughly 400 px each, which is the crop's own resolution or better.

A proposal is never a label. It may train; only a human row may gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from contact_sheet import build_sheet, caption_for

from src.labels import (
    LabelError,
    append,
    load_schema,
    read_rows,
)

# Fifteen to a sheet: three columns of five, which lands at 1232x1250 -- inside
# the ~1568 px a vision model downscales to, so no cell is shrunk on the way in.
PER_SHEET = 15
PROPOSAL_CLASSES = (
    "cover",
    "grate",
    "pothole",
    "crack",
    "shadow",
    "not_damage",
    "other",
)


def _unproposed(rows: list[dict], proposer: str) -> list[dict]:
    """Detector rows that this proposer has not already answered."""
    done = {
        r["id"]
        for r in rows
        if r["source"] == "claude-vision" and r.get("proposer") == proposer
    }
    return [r for r in rows if r["source"] == "detector" and r["id"] not in done]


def prepare(
    out_dir: Path,
    *,
    store: Path | None = None,
    proposer: str,
    per_sheet: int = PER_SHEET,
    limit: int | None = None,
) -> dict:
    """Write the sheets and the manifest that says what is on them."""
    pending = _unproposed(read_rows(store), proposer)
    if limit:
        pending = pending[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)

    sheets = []
    for start in range(0, len(pending), per_sheet):
        batch = pending[start : start + per_sheet]
        number = len(sheets) + 1
        path = out_dir / f"proposal_{number:02d}.jpg"
        entries = [
            {"index": i + 1, "image": row["image"], "caption": caption_for(row)}
            for i, row in enumerate(batch)
        ]
        summary = build_sheet(entries, path)
        sheets.append(
            {
                "sheet": number,
                "path": str(path),
                "width": summary["width"],
                "height": summary["height"],
                "bytes": summary["bytes"],
                "cells": {str(i + 1): row["id"] for i, row in enumerate(batch)},
            }
        )

    manifest = {
        "proposer": proposer,
        "classes": list(PROPOSAL_CLASSES),
        "n_crops": len(pending),
        "per_sheet": per_sheet,
        "sheets": sheets,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def ingest(
    answers_path: Path,
    manifest_path: Path,
    *,
    store: Path | None = None,
) -> dict:
    """Turn `{sheet: {cell: [class, confidence, reason]}}` into proposal rows.

    Every row keeps the detector's own verdict alongside the proposal, so
    "where do the two disagree" is a filter rather than a join -- and that
    filter is what builds the human review sheet.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in read_rows(store)}
    cells = {str(sheet["sheet"]): sheet["cells"] for sheet in manifest["sheets"]}
    schema = load_schema()

    appended = agreed = 0
    unknown: list[str] = []
    for sheet_number, sheet_answers in answers.items():
        lookup = cells.get(str(sheet_number))
        if lookup is None:
            unknown.append(f"sheet {sheet_number}")
            continue
        for cell, answer in sheet_answers.items():
            identifier = lookup.get(str(cell))
            if identifier is None or identifier not in by_id:
                unknown.append(f"{sheet_number}/{cell}")
                continue
            label, confidence, reason = (
                answer if isinstance(answer, list) else (answer, None, None)
            )
            if label not in PROPOSAL_CLASSES:
                raise SystemExit(f"{sheet_number}/{cell}: {label!r} is not a class")

            base = by_id[identifier]
            row = {
                **{
                    k: base[k]
                    for k in ("image", "scan_id", "frame", "bbox", "frame_size")
                },
                "id": f"{identifier}#vision",
                "class": label,
                "source": "claude-vision",
                "licence": base["licence"],
                "proposer": manifest["proposer"],
                "confidence": confidence,
                "detector_class": base.get("detector_class"),
                "detector_confidence": base.get("detector_confidence"),
                "notes": reason,
            }
            try:
                append(row, store=store, schema=schema)
            except LabelError as exc:
                if "already" not in str(exc):
                    raise
                continue
            appended += 1
            agreed += int(label == base["class"])

    return {
        "n_appended": appended,
        "n_agreed_with_detector": agreed,
        "agreement_rate": round(agreed / appended, 4) if appended else None,
        "unknown": unknown[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--ingest", type=Path, default=None)
    parser.add_argument("--sheets-dir", type=Path, required=True)
    parser.add_argument(
        "--proposer",
        default="claude-opus-5 (contact sheet, 3x5 cells at 400 px, read directly)",
    )
    parser.add_argument("--per-sheet", type=int, default=PER_SHEET)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--store", type=Path, default=None)
    args = parser.parse_args()

    if args.prepare:
        manifest = prepare(
            args.sheets_dir,
            store=args.store,
            proposer=args.proposer,
            per_sheet=args.per_sheet,
            limit=args.limit,
        )
        print(
            json.dumps(
                {k: v for k, v in manifest.items() if k != "sheets"}
                | {"n_sheets": len(manifest["sheets"])},
                indent=2,
            )
        )
    elif args.ingest:
        print(
            json.dumps(
                ingest(
                    args.ingest, args.sheets_dir / "manifest.json", store=args.store
                ),
                indent=2,
            )
        )
    else:
        parser.error("give --prepare or --ingest")


if __name__ == "__main__":
    main()
