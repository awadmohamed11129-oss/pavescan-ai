"""Lay crops out as one numbered sheet a person can review on a phone.

The whole review budget is ten minutes on a phone, so the sheet is the product
here, not a debug artefact. Three decisions follow from that:

* **Three columns, not six.** The brief allows 1600 px and sixty crops, and six
  columns would fit both — at 65 px a cell on a 390 px screen, which is not a
  review, it is a guess. Three columns put each crop at roughly a third of the
  screen, which is the widest thing that still shows a whole row.
* **A crop is never blown up more than 2x.** A 128 px crop stretched to fill a
  400 px cell looks like detail that was never captured, and a reviewer who
  trusts it is being misled by the layout. Small crops sit small, and the cell
  says how much they were enlarged.
* **The number is the interface.** Mohamad replies "12 cover, 15 pothole" from
  his phone, so the index has to be unmissable and unambiguous — a filled badge
  in the corner, not grey text under the picture.

Sheets are written to `archive/` like every other one-off artefact, never to the
repository root.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.labels import LABELS_DIR, read_rows

DEFAULT_COLUMNS = 3
DEFAULT_CELL_PX = 400
MAX_PER_SHEET = 60
MAX_UPSCALE = 2.0
CAPTION_PX = 54
GUTTER_PX = 8
JPEG_QUALITY = 84
# What a phone message will carry without the sender re-compressing it for us.
MAX_BYTES = 2 * 1024 * 1024

_INK = (236, 234, 237)  # near-white, BGR
_GROUND = (23, 25, 26)
_BADGE = (60, 190, 250)  # amber, BGR
_MUTED = (150, 149, 154)


def _fit(crop, box_w: int, box_h: int) -> tuple[np.ndarray, float]:
    """Letterbox `crop` into the cell, never enlarging it past MAX_UPSCALE."""
    height, width = crop.shape[:2]
    scale = min(box_w / width, box_h / height, MAX_UPSCALE)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    canvas = np.full((box_h, box_w, 3), _GROUND, dtype=np.uint8)
    top, left = (box_h - new_h) // 2, (box_w - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, scale


def _cell(crop, index: int, caption: str, cell_px: int) -> np.ndarray:
    image, scale = _fit(crop, cell_px, cell_px * 3 // 4)
    panel = np.full((image.shape[0] + CAPTION_PX, cell_px, 3), _GROUND, dtype=np.uint8)
    panel[: image.shape[0]] = image

    # The badge. Drawn over the picture, top-left, because a reviewer scanning
    # for "number 37" should not have to read a caption to find it.
    label = str(index)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 2)
    cv2.rectangle(panel, (0, 0), (tw + 22, th + 20), _BADGE, -1)
    cv2.putText(
        panel, label, (11, th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (20, 20, 20), 2
    )

    cv2.putText(
        panel,
        caption[:34],
        (6, image.shape[0] + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        _INK,
        1,
        cv2.LINE_AA,
    )
    if scale > 1.001:
        cv2.putText(
            panel,
            f"shown {scale:.1f}x actual size",
            (6, image.shape[0] + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            _MUTED,
            1,
            cv2.LINE_AA,
        )
    return panel


def build_sheet(
    entries: list[dict],
    out_path: Path,
    *,
    labels_dir: Path = LABELS_DIR,
    columns: int = DEFAULT_COLUMNS,
    cell_px: int = DEFAULT_CELL_PX,
    quality: int = JPEG_QUALITY,
) -> dict:
    """One sheet from `[{index, image, caption}]`. Returns what it produced.

    `index` is the number the reviewer types back, so it is the caller's to
    choose and this function never renumbers.
    """
    if not entries:
        raise SystemExit("nothing to lay out")
    if len(entries) > MAX_PER_SHEET:
        raise SystemExit(f"{len(entries)} crops: a sheet holds at most {MAX_PER_SHEET}")

    cells = []
    for entry in entries:
        crop = cv2.imread(str(labels_dir / entry["image"]))
        if crop is None:
            crop = np.full((cell_px, cell_px, 3), (40, 40, 46), dtype=np.uint8)
        cells.append(_cell(crop, entry["index"], entry["caption"], cell_px))

    cell_h = max(c.shape[0] for c in cells)
    rows = (len(cells) + columns - 1) // columns
    width = columns * cell_px + (columns + 1) * GUTTER_PX
    height = rows * cell_h + (rows + 1) * GUTTER_PX
    sheet = np.full((height, width, 3), _GROUND, dtype=np.uint8)

    for position, cell in enumerate(cells):
        row, column = divmod(position, columns)
        y = GUTTER_PX + row * (cell_h + GUTTER_PX)
        x = GUTTER_PX + column * (cell_px + GUTTER_PX)
        sheet[y : y + cell.shape[0], x : x + cell_px] = cell

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # The sheet has to arrive on a phone, so the byte budget is a requirement
    # and not a hope. Sixty crops of ordinary asphalt land around 1.2 MB at q84;
    # a sheet of high-entropy surfaces can triple that, so quality steps down
    # until it fits rather than shipping something the messenger will refuse.
    used = quality
    for attempt in (quality, 76, 68, 60, 52):
        used = attempt
        cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, attempt])
        if out_path.stat().st_size <= MAX_BYTES:
            break

    return {
        "path": str(out_path),
        "n_crops": len(cells),
        "width": width,
        "height": height,
        "bytes": out_path.stat().st_size,
        "jpeg_quality": used,
        "within_budget": out_path.stat().st_size <= MAX_BYTES,
    }


def caption_for(row: dict) -> str:
    """What the detector called it, and how sure it was."""
    confidence = row.get("detector_confidence")
    suffix = f" {confidence:.0%}" if isinstance(confidence, (int, float)) else ""
    return f"{row['class']}{suffix}"


# The order a ten-minute review should spend itself in. Covers and grates come
# first because the manhole judge is the one with a shipped weight and a
# measured frontier, so a verified cover is worth more than a verified crack;
# potholes second, for the judge that has no weight at all; shadows third.
# Crack-versus-nothing fills whatever is left, and there is a lot of it.
_REVIEW_PRIORITY = ("cover", "grate", "pothole", "shadow")


def needs_review(rows: list[dict], limit: int = MAX_PER_SHEET) -> list[dict]:
    """The crops worth a person's time: disagreements and low-confidence calls.

    A crop where the detector and the proposer agree, confidently, is the one
    place a human adds least. What is left is where they disagree about the
    class, or where the proposer said so itself by answering under 0.5 -- and
    that is 166 of 400 on the bundled drive, far more than one sheet holds. So
    it is ordered rather than truncated arbitrarily: anything either side calls
    infrastructure or a pothole first, then the rest by how unsure the proposer
    was, then by id so the sheet is reproducible.
    """
    detector = {row["id"]: row for row in rows if row["source"] == "detector"}
    contested = []
    for row in rows:
        if row["source"] != "claude-vision":
            continue
        base = detector.get(row["id"].split("#")[0])
        if base is None:
            continue
        confidence = row.get("confidence") or 0.0
        if row["class"] == base["class"] and confidence >= 0.5:
            continue
        interesting = min(
            (
                _REVIEW_PRIORITY.index(c)
                for c in (row["class"], base["class"])
                if c in _REVIEW_PRIORITY
            ),
            default=len(_REVIEW_PRIORITY),
        )
        contested.append((interesting, confidence, base["id"], base, row))

    contested.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        {
            **base,
            "proposed_class": proposal["class"],
            "proposed_confidence": proposal.get("confidence"),
        }
        for _, _, _, base, proposal in contested[:limit]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--scan-id", default=None)
    parser.add_argument("--label-class", default=None)
    parser.add_argument(
        "--needs-review",
        action="store_true",
        help="the crops a person should spend a review on, worst-value-first",
    )
    parser.add_argument("--limit", type=int, default=MAX_PER_SHEET)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument("--cell-px", type=int, default=DEFAULT_CELL_PX)
    args = parser.parse_args()

    all_rows = read_rows(args.store)
    if args.needs_review:
        chosen = needs_review(all_rows, args.limit)
        entries = [
            {
                "index": i + 1,
                "image": row["image"],
                # Both verdicts on the card: the reviewer is settling an
                # argument, and cannot do that without seeing both sides.
                "caption": f"{row['class']} / {row['proposed_class']}",
            }
            for i, row in enumerate(chosen)
        ]
    else:
        rows = [
            row
            for row in all_rows
            if row["source"] == "detector"
            and (args.scan_id is None or row["scan_id"] == args.scan_id)
            and (args.label_class is None or row["class"] == args.label_class)
        ]
        chosen = rows[args.offset : args.offset + args.limit]
        entries = [
            {
                "index": args.offset + i + 1,
                "image": row["image"],
                "caption": caption_for(row),
            }
            for i, row in enumerate(chosen)
        ]
    summary = build_sheet(entries, args.out, columns=args.columns, cell_px=args.cell_px)
    summary["ids"] = [row["id"] for row in chosen]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
