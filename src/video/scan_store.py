"""On-disk scan store: plain files under data/scans/<scan_id>/.

Layout per scan: clips/ osd/ frames/ masks/ annotated/ plus manifest.json
(ingest output), results.json (detection output), progress.json (job
contract), job.log. Everything a scan needs survives a browser refresh or
process restart by construction — nothing lives only in session state.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCANS_ROOT = REPO_ROOT / "data" / "scans"

_CLIP_TIME = re.compile(r"(\d{8})-(\d{6})")


def clip_start_time(clip_name: str):
    """Recording start from the M95 filename (CH1-YYYYMMDD-HHMMSS), or None."""
    from datetime import datetime

    m = _CLIP_TIME.search(clip_name)
    if not m:
        return None
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def new_scan_dir(first_clip_name: str, scans_root: Path | str | None = None) -> Path:
    """Create data/scans/scan_<first clip timestamp>_<4 hex>/ and return it."""
    root = Path(scans_root) if scans_root else DEFAULT_SCANS_ROOT
    m = _CLIP_TIME.search(first_clip_name)
    stamp = f"{m.group(1)}-{m.group(2)}" if m else "unknown"
    d = root / f"scan_{stamp}_{uuid.uuid4().hex[:4]}"
    d.mkdir(parents=True)
    return d


def write_json_atomic(path: Path, obj) -> None:
    """Write-temp-then-rename so readers never see a partial file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def write_manifest(scan_dir: Path, manifest: dict) -> None:
    write_json_atomic(Path(scan_dir) / "manifest.json", manifest)


def read_manifest(scan_dir: Path) -> dict | None:
    p = Path(scan_dir) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_progress(
    scan_dir: Path,
    status: str,
    done: int,
    total: int,
    message: str = "",
    error: str | None = None,
) -> None:
    write_json_atomic(
        Path(scan_dir) / "progress.json",
        {
            "status": status,
            "done": done,
            "total": total,
            "message": message,
            "error": error,
            "pid": os.getpid(),
            "updated_at": time.time(),
        },
    )


def read_progress(scan_dir: Path) -> dict | None:
    p = Path(scan_dir) / "progress.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def list_scans(scans_root: Path | str | None = None) -> list[dict]:
    """All scans, newest first: {scan_id, path, status, done, total}."""
    root = Path(scans_root) if scans_root else DEFAULT_SCANS_ROOT
    if not root.is_dir():
        return []
    rows = []
    for d in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        pr = read_progress(d) or {"status": "new", "done": 0, "total": 0}
        rows.append(
            {
                "scan_id": d.name,
                "path": str(d),
                "status": pr["status"],
                "done": pr["done"],
                "total": pr["total"],
            }
        )
    return rows
