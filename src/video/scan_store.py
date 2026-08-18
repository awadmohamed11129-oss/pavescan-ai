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
import sys
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCANS_ROOT = REPO_ROOT / "data" / "scans"

# Heartbeat freshness for derive_status: the detect loop writes progress every
# frame (~1 s) but a single ingest step (whole-clip decode) can take longer,
# so a stale heartbeat alone only means "check whether the worker is alive".
STALE_AFTER_S = 60
# "queued" is written by the launcher (UI process), so its pid says nothing
# about the worker — a scan stuck in queued this long never started.
QUEUED_GRACE_S = 120
_ACTIVE_STATUSES = {"queued", "ingesting", "ingested", "detecting"}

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
    """Write-temp-then-rename so readers never see a partial file.

    On Windows the rename fails with PermissionError while any reader holds
    the destination open (the UI polls progress.json every 2 s); readers
    hold it for microseconds, so retry briefly instead of crashing the scan.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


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
    """All scans, newest first: {scan_id, path, status, done, total, progress}."""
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
                "progress": pr,
            }
        )
    return rows


def pid_alive(pid: int) -> bool:
    """Best-effort liveness check for a worker pid (Windows + POSIX)."""
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def derive_status(
    progress: dict | None, *, now: float | None = None, is_pid_alive=None
) -> str:
    """Effective scan state for the UI: new/running/stalled/error/done.

    A fresh heartbeat means running; a stale one is only "stalled" once the
    worker pid is confirmed dead (pid reuse can keep a dead scan "running" —
    rare, and the safe direction: we never launch a second worker over a
    live one).
    """
    if not progress:
        return "new"
    status = progress.get("status")
    if status not in _ACTIVE_STATUSES:
        return status
    age = (time.time() if now is None else now) - progress.get("updated_at", 0)
    if status == "queued":
        return "running" if age <= QUEUED_GRACE_S else "stalled"
    if age <= STALE_AFTER_S:
        return "running"
    alive = (pid_alive if is_pid_alive is None else is_pid_alive)(
        progress.get("pid") or 0
    )
    return "running" if alive else "stalled"
