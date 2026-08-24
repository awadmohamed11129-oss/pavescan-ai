"""Tests for the weight-verification memo in scripts/fetch_weights.py.

app/dashboard.py calls list_missing_or_invalid() at module scope, and Streamlit
re-runs that script in the same process on every interaction, so the function
used to re-hash ~232 MB per click. A per-process memo fixes that — but a cache
in front of an integrity check is only safe if it can never make a corrupt file
look valid. The corruption tests are the ones that earn it: each corrupts the
file *after* a warm pass, because a test that corrupts before the first call
would pass even with a completely broken memo.
"""

import hashlib
import os
import time
from pathlib import Path

import pytest

from scripts import fetch_weights


@pytest.fixture
def weights(tmp_path, monkeypatch):
    """Isolated MODELS_DIR + EXPECTED_WEIGHTS + an empty memo.

    monkeypatch restores all three afterwards, so memo state can never leak
    between tests — which is precisely the bug class a module-level cache
    could otherwise introduce into the suite.
    """
    monkeypatch.setattr(fetch_weights, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(fetch_weights, "_VERIFIED", {})

    def install(name: str, payload: bytes, *, age_seconds: int = 3600) -> Path:
        """Write a weight file and backdate it.

        Backdating matters: the memo deliberately refuses to trust a file whose
        mtime is younger than the clock's granularity, so a file created
        microseconds ago is never cached. Real weights are minutes to months
        old, and these tests are about that case. `age_seconds=0` exercises the
        fresh-file path instead.
        """
        path = tmp_path / name
        path.write_bytes(payload)
        if age_seconds:
            past = time.time() - age_seconds
            os.utime(path, (past, past))
        monkeypatch.setattr(
            fetch_weights,
            "EXPECTED_WEIGHTS",
            {name: (hashlib.sha256(payload).hexdigest(), len(payload))},
        )
        return path

    install.dir = tmp_path
    return install


def test_valid_file_reports_nothing(weights):
    weights("w.pt", b"x" * 4096)
    assert fetch_weights.list_missing_or_invalid() == []


def test_missing_file_is_reported(weights):
    weights("w.pt", b"x" * 4096).unlink()
    assert fetch_weights.list_missing_or_invalid() == ["w.pt"]


def test_truncated_file_is_caught_even_after_a_warm_pass(weights):
    """The headline safety property: the memo must not hide a truncation."""
    path = weights("w.pt", b"x" * 4096)
    assert fetch_weights.list_missing_or_invalid() == []  # warms the memo

    path.write_bytes(b"x" * 100)

    assert fetch_weights.list_missing_or_invalid() == ["w.pt"]


def test_same_size_corruption_is_caught_after_a_warm_pass(weights):
    """Size alone is not the gate — identical length, different bytes."""
    path = weights("w.pt", b"x" * 4096)
    assert fetch_weights.list_missing_or_invalid() == []

    path.write_bytes(b"y" * 4096)

    assert fetch_weights.list_missing_or_invalid() == ["w.pt"]


def test_deleting_a_verified_file_evicts_the_memo(weights):
    path = weights("w.pt", b"x" * 4096)
    assert fetch_weights.list_missing_or_invalid() == []

    path.unlink()

    assert fetch_weights.list_missing_or_invalid() == ["w.pt"]
    assert str(path) not in fetch_weights._VERIFIED


def test_warm_rerun_does_not_rehash(weights, monkeypatch):
    """The whole point: the second call must do no hashing at all."""
    weights("w.pt", b"x" * 4096)
    hashed: list[str] = []
    real = fetch_weights._sha256
    monkeypatch.setattr(
        fetch_weights, "_sha256", lambda p: (hashed.append(str(p)), real(p))[1]
    )

    assert fetch_weights.list_missing_or_invalid() == []
    assert len(hashed) == 1, "the cold pass must hash"

    assert fetch_weights.list_missing_or_invalid() == []
    assert len(hashed) == 1, "the warm pass must NOT re-hash"


def test_corrupt_download_raises_deletes_and_is_not_memoized(weights, monkeypatch):
    """A downloaded file is always fully hashed, and a bad one leaves no trace."""
    payload = b"x" * 4096
    path = weights("w.pt", payload)
    path.unlink()

    monkeypatch.setattr(
        fetch_weights.urllib.request,
        "urlretrieve",
        lambda url, dest, reporthook=None: Path(dest).write_bytes(b"CORRUPT"),
    )

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        fetch_weights.ensure_weights_present()

    assert not path.exists(), "a corrupt download must be deleted"
    assert str(path) not in fetch_weights._VERIFIED


def test_successful_download_is_hashed_then_memoized(weights, monkeypatch):
    payload = b"x" * 4096
    path = weights("w.pt", payload)
    path.unlink()
    monkeypatch.setattr(
        fetch_weights.urllib.request,
        "urlretrieve",
        lambda url, dest, reporthook=None: Path(dest).write_bytes(payload),
    )

    fetch_weights.ensure_weights_present()

    assert path.exists()
    # Not asserting the memo is warm here: the file was just written, so the
    # settle guard deliberately declines to cache it. What matters is that the
    # download was verified and the file now reads as valid.
    assert fetch_weights.list_missing_or_invalid() == []


def test_declared_sizes_match_the_real_weights_on_disk():
    """Guards the manifest's advisory size field against drift."""
    checked = 0
    for name, (_hash, size) in fetch_weights.EXPECTED_WEIGHTS.items():
        path = fetch_weights.MODELS_DIR / name
        if path.exists():
            assert path.stat().st_size == size, name
            checked += 1
    if not checked:
        pytest.skip("no weights downloaded on this machine")


def test_a_just_written_file_is_not_memoized(weights, monkeypatch):
    """The hole this closes: same-size corruption inside one timestamp tick.

    If a file is written, verified, and overwritten with different bytes of the
    same length fast enough that mtime does not move, a naive (size, mtime)
    memo reports the corrupt file as verified. So a file whose mtime has not
    settled is never cached — it costs one extra hash and removes the window.
    """
    weights("w.pt", b"x" * 4096, age_seconds=0)
    hashed: list[str] = []
    real = fetch_weights._sha256
    monkeypatch.setattr(
        fetch_weights, "_sha256", lambda p: (hashed.append(str(p)), real(p))[1]
    )

    assert fetch_weights.list_missing_or_invalid() == []
    assert fetch_weights.list_missing_or_invalid() == []

    assert len(hashed) == 2, "a file too fresh to trust must be re-hashed"
    assert fetch_weights._VERIFIED == {}


def test_same_size_corruption_within_one_tick_is_still_caught(weights):
    """The end-to-end version of the above: no sleeps, worst-case timing."""
    path = weights("w.pt", b"x" * 4096, age_seconds=0)
    assert fetch_weights.list_missing_or_invalid() == []

    path.write_bytes(b"y" * 4096)  # same length, new bytes, same mtime tick

    assert fetch_weights.list_missing_or_invalid() == ["w.pt"]
