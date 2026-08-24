"""Download model weights from the GitHub Release on first start.

Idempotent: re-runs are cheap (sha256 check only) when weights are already
present and uncorrupted. Safe to call from app startup, from a CLI shell, or
from a CI/CD step.
"""

import hashlib
import os
import time
import urllib.request
from pathlib import Path

WEIGHTS_RELEASE_TAG = "weights-v1.0"
WEIGHTS_BASE_URL = (
    "https://github.com/awadmohamed11129-oss/pavescan-ai/"
    f"releases/download/{WEIGHTS_RELEASE_TAG}"
)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# {filename: (sha256, size_bytes)} — sizes are advisory (used by progress UI)
EXPECTED_WEIGHTS = {
    "pavescan_crack_seg.pt": (
        "a53e9af5ad685796cb3b5269eda4c5a111a483d07b5d9a33029de5424aded323",
        6_782_260,
    ),
    "pavescan_crack_seg_v2.pt": (
        "8740dbaf489e679d177bb88d09237348b583f6ea942bab8369c09e7c8813d99d",
        55_993_569,
    ),
    "pavescan_rdd2022.pt": (
        "fac7777db23e1f82fbd5de2e0f02836006f597f5a39ac5a18bf2d92a8225c572",
        6_247_914,
    ),
    "pavescan_rdd2022_v2.pt": (
        "fada7bce63ffed462cdac0a8c8ba39d119a7014ad53e1e5b7fee8430f65d2891",
        51_193_369,
    ),
    "roadseg_segformer_b2.onnx": (
        "c4ca9ca041be43b7902ff4b14ac0baa83c21caccbed1aebd46fbd4a4ec6dafb9",
        112_332_718,
    ),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Per-process memo of files already verified by sha256, keyed by resolved path
# string and invalidated by (size, mtime_ns). app/dashboard.py calls
# list_missing_or_invalid() at module scope, and Streamlit re-executes that
# script in the SAME process on every rerun -- so without this, every widget
# click re-read and re-hashed ~232 MB of weights. With it, a warm rerun costs
# five stat() calls.
#
# This is deliberately a memo and not a size check: it never introduces a new
# reason for a file to be judged invalid, it only skips recomputing a digest
# whose inputs provably have not changed. A stale entry cannot make a bad file
# look good, because any write to the file moves both size and mtime.
_VERIFIED: dict[str, tuple[int, int]] = {}

# How settled an mtime must be before the memo will trust it. Filesystem
# timestamp granularity varies wildly -- 100 ns on NTFS, but a full second on
# ext3 and some container overlay mounts -- so this is sized for the coarsest
# case rather than this machine's.
_MTIME_SETTLE_NS = 2_000_000_000


def _memoize_if_settled(path: Path, stat: os.stat_result) -> None:
    """Record a verified file, but only once its mtime has settled.

    A same-size overwrite landing in the same timestamp tick as the read that
    verified it would otherwise be invisible: size and mtime_ns both unchanged,
    so the memo would report a corrupt file as verified. Declining to cache a
    just-written file costs one extra hash and closes that window. Real weights
    are minutes to months old, so they cache on the first call.
    """
    if time.time_ns() - stat.st_mtime_ns > _MTIME_SETTLE_NS:
        _VERIFIED[str(path)] = (stat.st_size, stat.st_mtime_ns)


def _is_verified(path: Path, expected_hash: str) -> bool:
    """True when the file exists and its sha256 matches the manifest.

    Hashes at most once per (path, size, mtime_ns) per process. Truncation,
    in-place overwrite and re-download all change size or mtime and so force a
    fresh hash; deletion evicts the entry.
    """
    key = str(path)
    try:
        stat = path.stat()
    except OSError:  # missing, or unreadable
        _VERIFIED.pop(key, None)
        return False

    stamp = (stat.st_size, stat.st_mtime_ns)
    if _VERIFIED.get(key) == stamp:
        return True

    # Evict before hashing, so a failure part-way through cannot leave a stale
    # entry claiming this file was verified.
    _VERIFIED.pop(key, None)
    if _sha256(path) != expected_hash:
        return False

    _memoize_if_settled(path, stat)
    return True


def list_missing_or_invalid() -> list[str]:
    """Return filenames whose local copy is missing or whose sha256 doesn't match.

    Signature and return value are unchanged. Repeat calls in one process skip
    re-hashing files that have not changed on disk.
    """
    return [
        name
        for name, (expected_hash, _size) in EXPECTED_WEIGHTS.items()
        if not _is_verified(MODELS_DIR / name, expected_hash)
    ]


def ensure_weights_present(progress_callback=None) -> None:
    """Download any missing or corrupted weights from the GitHub Release.

    progress_callback, if provided, is called as `cb(filename, downloaded_bytes, total_bytes)`
    during each download. With no callback, status is logged via print().
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in list_missing_or_invalid():
        expected_hash, total = EXPECTED_WEIGHTS[name]
        url = f"{WEIGHTS_BASE_URL}/{name}"
        dest = MODELS_DIR / name

        if progress_callback:
            progress_callback(name, 0, total)
        else:
            print(
                f"[fetch_weights] downloading {name} ({total / 1e6:.1f} MB) from {url}"
            )

        def _hook(blocks, blocksize, _totalsize, _name=name, _total=total):
            done = min(blocks * blocksize, _total)
            if progress_callback:
                progress_callback(_name, done, _total)

        try:
            urllib.request.urlretrieve(url, dest, reporthook=_hook)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download {name} from {url}. "
                f"Confirm the GitHub Release '{WEIGHTS_RELEASE_TAG}' exists and has "
                f"'{name}' attached as an asset. Underlying error: {exc}"
            ) from exc

        # A freshly downloaded file is ALWAYS fully hashed: it only got here
        # because _is_verified() returned False, which evicted any memo entry.
        got = _sha256(dest)
        if got != expected_hash:
            _VERIFIED.pop(str(dest), None)
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"sha256 mismatch for {name}: expected {expected_hash}, got {got}. "
                f"Downloaded file has been deleted. The asset on the GitHub Release "
                f"may have been replaced or corrupted in transit."
            )

        _memoize_if_settled(dest, dest.stat())


if __name__ == "__main__":
    ensure_weights_present()
    print("[fetch_weights] all weights present and verified")
