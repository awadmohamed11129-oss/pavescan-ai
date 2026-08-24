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
