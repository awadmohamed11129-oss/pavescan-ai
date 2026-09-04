"""The review round trip: pick what is worth asking, then read the answer.

Two halves, and the second one is the one that can quietly corrupt an
acceptance set. A crop selection that is merely suboptimal wastes ten minutes;
a reply parser that guesses at a word it does not know writes a wrong label
into the only source the protocol lets gate a retrain. So the parser is tested
for what it REFUSES as much as for what it reads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "labeler"))

from contact_sheet import needs_review
from ingest_review import ingest, parse_reply

from src.labels import append, query


def _detector(index, label="crack", scan="s"):
    return {
        "id": f"{scan}_f{index:05d}_0",
        "image": f"crops/{scan}/f{index:05d}_0.jpg",
        "scan_id": scan,
        "frame": f"f{index:05d}.jpg",
        "bbox": [1.0, 2.0, 30.0, 40.0],
        "frame_size": [2560, 1440],
        "class": label,
        "source": "detector",
        "licence": "Mohamad's own footage",
        "detector_class": "Longitudinal_Crack",
        "detector_confidence": 0.2,
    }


def _proposal(index, label, confidence, scan="s"):
    base = _detector(index, scan=scan)
    return {
        **{k: base[k] for k in ("image", "scan_id", "frame", "bbox", "frame_size")},
        "id": f"{base['id']}#vision",
        "class": label,
        "source": "claude-vision",
        "licence": base["licence"],
        "proposer": "test",
        "confidence": confidence,
    }


# --- the parser -------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "12 cover, 15 pothole, 33 other",
        "12: cover\n15: pothole\n33: other",
        "12=cover 15=pothole 33=other",
        "  12 cover ;  15   pothole ;33 other  ",
    ],
)
def test_the_same_answer_in_four_shapes_reads_the_same(reply):
    labels, unknown = parse_reply(reply)

    assert labels == {12: "cover", 15: "pothole", 33: "other"}
    assert unknown == []


def test_everyday_words_are_understood():
    labels, _ = parse_reply("3 manhole, 4 drain, 5 hole, 6 nothing, 7 ok, 8 unsure")

    assert labels == {
        3: "cover",
        4: "grate",
        5: "pothole",
        6: "not_damage",
        7: "not_damage",
        8: "other",
    }


def test_a_range_covers_every_number_in_it():
    assert parse_reply("1-4 crack")[0] == dict.fromkeys(range(1, 5), "crack")
    assert parse_reply("7 to 9 cover")[0] == dict.fromkeys(range(7, 10), "cover")


def test_a_word_it_does_not_know_is_reported_not_guessed():
    """A guessed label becomes ground truth. Refuse instead."""
    labels, unknown = parse_reply("12 cover, 15 sqiggle, 20 pothole")

    assert labels == {12: "cover", 20: "pothole"}
    assert unknown == ["15 sqiggle"]


def test_a_later_answer_wins_over_an_earlier_one():
    assert parse_reply("12 cover, 12 crack")[0] == {12: "crack"}


def test_an_empty_or_wordless_reply_yields_nothing():
    for reply in ("", "   ", "thanks!", None):
        assert parse_reply(reply) == ({}, [])


# --- selection --------------------------------------------------------------


def test_agreed_and_confident_crops_are_not_put_in_front_of_a_person():
    rows = [_detector(1), _proposal(1, "crack", 0.9)]

    assert needs_review(rows) == []


def test_a_disagreement_or_an_unsure_call_is_reviewable():
    rows = [
        _detector(1),
        _proposal(1, "cover", 0.9),  # disagrees
        _detector(2),
        _proposal(2, "crack", 0.3),  # agrees but unsure
        _detector(3),
        _proposal(3, "crack", 0.8),  # agrees, confident -- skipped
    ]

    assert [row["id"] for row in needs_review(rows)] == ["s_f00001_0", "s_f00002_0"]


def test_infrastructure_and_potholes_come_before_crack_arguments():
    """Ten minutes buys more verified covers than verified cracks."""
    rows = [
        _detector(1),
        _proposal(1, "not_damage", 0.4),
        _detector(2),
        _proposal(2, "cover", 0.4),
        _detector(3, label="pothole"),
        _proposal(3, "crack", 0.4),
    ]

    assert [row["proposed_class"] for row in needs_review(rows)] == [
        "cover",
        "crack",
        "not_damage",
    ]


def test_the_sheet_is_capped_and_reproducible():
    rows = []
    for i in range(1, 100):
        rows += [_detector(i), _proposal(i, "not_damage", 0.4)]

    first = [row["id"] for row in needs_review(rows, 60)]

    assert len(first) == 60
    assert first == [row["id"] for row in needs_review(rows, 60)]


# --- the round trip ---------------------------------------------------------


def test_his_reply_becomes_verified_rows(tmp_path):
    store = tmp_path / "labels.jsonl"
    for i in (1, 2, 3):
        append(_detector(i), store=store)
        append(_proposal(i, "not_damage", 0.4), store=store)

    result = ingest("1 cover, 2 ok, 3 crack", store=store, limit=60)

    assert result["n_verified"] == 3
    verified = query(store=store, verified_only=True)
    assert [row["class"] for row in verified] == ["cover", "not_damage", "crack"]
    assert all(row["reviewer"] == "Mohamad" for row in verified)
    assert all(row["verified_at"] for row in verified)


def test_a_crop_he_did_not_mention_gets_no_verdict(tmp_path):
    """Silence is not a label. Inventing one would fabricate ground truth."""
    store = tmp_path / "labels.jsonl"
    for i in (1, 2, 3):
        append(_detector(i), store=store)
        append(_proposal(i, "not_damage", 0.4), store=store)

    ingest("2 cover", store=store)

    assert [row["id"] for row in query(store=store, verified_only=True)] == [
        "s_f00002_0#human"
    ]


def test_an_index_off_the_end_of_the_sheet_is_reported(tmp_path):
    store = tmp_path / "labels.jsonl"
    append(_detector(1), store=store)
    append(_proposal(1, "cover", 0.4), store=store)

    result = ingest("1 cover, 99 pothole", store=store)

    assert result["n_verified"] == 1
    assert result["out_of_range"] == [99]


def test_corrections_are_reported_so_the_ledger_can_quote_them(tmp_path):
    store = tmp_path / "labels.jsonl"
    append(_detector(1), store=store)  # detector says crack
    append(_proposal(1, "cover", 0.4), store=store)

    result = ingest("1 cover", store=store)

    assert result["corrections"] == ["1: crack -> cover"]
