"""Tests for the drive-date the correlation CLI reads out of a scan.

The date is not cosmetic: it is what separates RENEWED from SCHEDULED. Reading
the wrong one silently relabels blocks, and the test would still print a
confident AUC. So the rule that the recording stamp wins over the processing
timestamp gets a test of its own.
"""

import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from correlate_scan import build_parser, drive_date_from_manifest

from src.validation.stats import PROTOCOL_SEGMENT_LEN_M


def _manifest(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_drive_date_comes_from_the_clip_filename(tmp_path):
    path = _manifest(
        tmp_path,
        {
            "created_at": "2026-08-18 00:11:43",
            "clips": [{"name": "CH1-20260815-072223.TS", "order": 0}],
        },
    )
    assert drive_date_from_manifest(path) == dt.date(2026, 8, 15)


def test_processing_timestamp_is_never_mistaken_for_the_drive_date(tmp_path):
    # The real Scarborough scan was processed three days after it was driven.
    # Three days is enough to move a block across a construction boundary.
    path = _manifest(
        tmp_path,
        {
            "created_at": "2026-08-18 00:11:43",
            "clips": [{"name": "CH1-20260815-072223.TS", "order": 0}],
        },
    )
    assert drive_date_from_manifest(path) != dt.date(2026, 8, 18)


def test_first_clip_wins_when_a_scan_spans_several_files(tmp_path):
    path = _manifest(
        tmp_path,
        {
            "clips": [
                {"name": "CH1-20260815-072223.TS", "order": 0},
                {"name": "CH1-20260815-072323.TS", "order": 1},
            ]
        },
    )
    assert drive_date_from_manifest(path) == dt.date(2026, 8, 15)


def test_unstamped_clip_names_are_skipped_not_guessed(tmp_path):
    path = _manifest(
        tmp_path,
        {"clips": [{"name": "front.mp4"}, {"name": "CH1-20260701-101500.TS"}]},
    )
    assert drive_date_from_manifest(path) == dt.date(2026, 7, 1)


def test_a_manifest_with_no_usable_stamp_returns_none(tmp_path):
    # None makes the CLI ask for --drive-date. Falling back to today's date
    # would classify every block as RENEWED and quietly invert the test.
    path = _manifest(tmp_path, {"clips": [{"name": "front.mp4"}]})
    assert drive_date_from_manifest(path) is None


def test_an_impossible_stamp_is_rejected_rather_than_coerced(tmp_path):
    path = _manifest(tmp_path, {"clips": [{"name": "CH1-20261345-072223.TS"}]})
    assert drive_date_from_manifest(path) is None


def test_a_missing_manifest_is_not_an_error(tmp_path):
    assert drive_date_from_manifest(tmp_path / "absent.json") is None


def test_segment_length_default_is_the_pre_registered_protocol_value():
    # The knob this pins was a real researcher degree of freedom: under the
    # legacy scorer PaveScan's network PCI moved 52 points across 25-300 m on
    # the demo scan. The density default flattens that to 0, but fixing the
    # length in advance is still what stops it being chosen after the ground
    # truth is visible. If this ever fails, someone changed the protocol -- that
    # needs a deliberate decision and a note in the ledger, not a green test.
    default = build_parser().get_default("segment_len_m")
    assert default == PROTOCOL_SEGMENT_LEN_M
    assert default == 100.0


def test_sensitivity_sweep_is_opt_in_and_off_by_default():
    # The sweep is a robustness check, not a menu of verdicts to pick from.
    assert build_parser().get_default("sensitivity") is False


# --- dry run, negative control, scorer provenance ------------------------


def _scan(tmp_path: Path, n_frames: int = 85) -> Path:
    """A minimal scan directory: a straight run with a damage ramp on it.

    Real scans are gitignored, so a test that needs one has to build it. The
    ramp gives every 100 m segment a different PCI, which is what lets a planted
    ranking be read back out unblurred by ties.
    """
    lat, lon, step = 43.7600, -79.2600, 0.0002
    frames = [
        {"file": f"f{i:04d}.jpg", "lat": lat, "lon": lon + i * step}
        for i in range(n_frames)
    ]
    # ~16 m between frames at this latitude, so ~6 frames per 100 m segment.
    defects = []
    for i, frame in enumerate(frames):
        segment = int((i * 16.06) // 100)
        if i % 6 == 3:  # one frame near the middle of each segment carries them
            for _ in range(segment):
                defects.append(
                    {
                        "best_frame": frame["file"],
                        "class_name": "crack",
                        "severity": "high",
                    }
                )
    scan_dir = tmp_path / "scan_20260815-072223_test"
    scan_dir.mkdir()
    (scan_dir / "results.json").write_text(
        json.dumps({"frames": frames, "defects": defects}), encoding="utf-8"
    )
    (scan_dir / "manifest.json").write_text(
        json.dumps({"clips": [{"name": "CH1-20260815-072223.TS"}]}), encoding="utf-8"
    )
    return scan_dir


def _run(monkeypatch, capsys, *argv: str) -> str:
    import correlate_scan

    monkeypatch.setattr(sys, "argv", ["correlate_scan.py", *argv])
    assert correlate_scan.main() == 0
    return capsys.readouterr().out


def test_dry_run_is_off_by_default():
    parser = build_parser()
    assert parser.get_default("dry_run") is None
    # get_default returns None for an unknown dest too, so pin the option's
    # existence as well -- otherwise this test passes with the feature deleted.
    modes = {a.dest: a.choices for a in parser._actions}["dry_run"]
    assert set(modes) == {"agree", "null", "invert"}


def test_permutation_is_off_by_default():
    assert build_parser().get_default("permutation") == 0


def test_a_dry_run_says_loudly_that_it_is_not_a_result(tmp_path, monkeypatch, capsys):
    out = _run(monkeypatch, capsys, str(_scan(tmp_path)), "--dry-run", "agree")
    assert "SYNTHETIC GROUND TRUTH" in out
    assert "NOT a result" in out


def test_a_dry_run_never_reaches_the_network(tmp_path, monkeypatch, capsys):
    """Synthetic ground truth replaces the City fetch; it must not also do it."""
    import correlate_scan

    def explode(*args, **kwargs):
        raise AssertionError("dry run must not fetch the City's data")

    monkeypatch.setattr(correlate_scan, "load_projects", explode)
    _run(monkeypatch, capsys, str(_scan(tmp_path)), "--dry-run", "null")


def test_a_perfectly_ranked_dry_run_reports_strong(tmp_path, monkeypatch, capsys):
    out = _run(monkeypatch, capsys, str(_scan(tmp_path)), "--dry-run", "agree")
    assert "VERDICT: STRONG" in out


def test_a_signal_free_dry_run_reports_no_agreement(tmp_path, monkeypatch, capsys):
    out = _run(monkeypatch, capsys, str(_scan(tmp_path)), "--dry-run", "null")
    assert "VERDICT: NO AGREEMENT" in out


def test_a_backwards_dry_run_fails_the_positive_control(tmp_path, monkeypatch, capsys):
    """The band that matters most: the harness must be able to say FAIL."""
    out = _run(monkeypatch, capsys, str(_scan(tmp_path)), "--dry-run", "invert")
    assert "VERDICT: FAIL" in out
    assert "positive control  : False" in out


def test_the_negative_control_reports_the_null_it_was_measured_against(
    tmp_path, monkeypatch, capsys
):
    out = _run(
        monkeypatch,
        capsys,
        str(_scan(tmp_path)),
        "--dry-run",
        "agree",
        "--permutation",
        "500",
    )
    assert "NEGATIVE CONTROL" in out
    assert "shuffled-label AUC" in out


def test_every_run_names_the_scorer_that_produced_its_numbers(
    tmp_path, monkeypatch, capsys
):
    """An AUC whose scorer is unrecorded is not reproducible."""
    out = _run(monkeypatch, capsys, str(_scan(tmp_path)), "--dry-run", "agree")
    assert "pci method" in out


def test_the_sensitivity_sweep_survives_the_dry_run_change(
    tmp_path, monkeypatch, capsys
):
    """The sweep re-scores at other segment lengths; it shares score_at()."""
    out = _run(
        monkeypatch,
        capsys,
        str(_scan(tmp_path)),
        "--dry-run",
        "agree",
        "--sensitivity",
    )
    assert "SENSITIVITY" in out
    assert "100 m <-" in out


def test_asking_for_a_scorer_this_commit_lacks_is_refused(
    tmp_path, monkeypatch, capsys
):
    """Silently falling back would file numbers under the wrong scorer.

    The refusal branch keys off ``PCI_METHOD_SUPPORTED``, which this commit
    computes as True -- so the guard is forced False here rather than skipping.
    Skipping made the test unrunnable on every commit that has both scorers,
    i.e. from now on: it would have reported green for the rest of the repo's
    life without ever executing the branch it exists to protect.
    """
    import correlate_scan

    monkeypatch.setattr(correlate_scan, "PCI_METHOD_SUPPORTED", False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["correlate_scan.py", str(_scan(tmp_path)), "--pci-method", "density"],
    )
    with pytest.raises(SystemExit):
        correlate_scan.main()


def test_the_csv_records_how_its_pci_column_was_produced(tmp_path, monkeypatch, capsys):
    """A labelled-segment CSV whose scorer is unrecorded cannot be reproduced.

    The two scorers give the same segments different PCI (measured on _404a:
    medians 84.0/48.5 legacy against 91.5/78.0 density), so the column is
    meaningless without the method beside it.
    """
    out = tmp_path / "labelled.csv"
    _run(
        monkeypatch,
        capsys,
        str(_scan(tmp_path)),
        "--dry-run",
        "agree",
        "--out",
        str(out),
    )
    header, first = out.read_text(encoding="utf-8").splitlines()[:2]
    for column in ("pci_method", "segment_len_m", "ground_truth", "planted_auc"):
        assert column in header, f"{column} missing from the CSV"
    assert "synthetic:agree" in first


def test_the_refusal_names_the_flag_the_user_actually_passed(
    tmp_path, monkeypatch, capsys
):
    """SystemExit alone would pass if main() died for any unrelated reason.

    argparse.error exits 2 and writes to stderr, so both are pinned: the exit
    has to be the refusal, not a crash that happens to look like one.
    """
    import correlate_scan

    monkeypatch.setattr(correlate_scan, "PCI_METHOD_SUPPORTED", False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["correlate_scan.py", str(_scan(tmp_path)), "--pci-method", "density"],
    )
    with pytest.raises(SystemExit) as exit_info:
        correlate_scan.main()
    assert exit_info.value.code == 2
    assert "--pci-method" in capsys.readouterr().err


def test_a_checkout_without_density_reports_legacy_and_says_so(
    tmp_path, monkeypatch, capsys
):
    """The other half of the same guard, and the half provenance depends on.

    Refusing an impossible --pci-method is only useful if the run that is NOT
    refused also tells the truth. On a checkout predating the density scorer the
    output must say `legacy`, must not inherit the newer default, and must say
    why -- otherwise a CSV from an old checkout gets filed under a scorer that
    machine could not run.

    Both module constants are forced, because on a genuinely old checkout both
    would be: the flag False and the default 'legacy'. Patching only the flag
    would simulate a state that never exists.
    """
    import correlate_scan

    monkeypatch.setattr(correlate_scan, "PCI_METHOD_SUPPORTED", False)
    monkeypatch.setattr(correlate_scan, "APP_DEFAULT_PCI_METHOD", "legacy")
    out = _run(monkeypatch, capsys, str(_scan(tmp_path)), "--dry-run", "agree")
    assert "pci method        : legacy" in out
    assert "this commit has no other scorer" in out
    assert "density" not in out
