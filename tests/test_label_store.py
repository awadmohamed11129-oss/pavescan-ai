"""The label store: append-only, licence-gated, and freezable.

Both judges are starved of real labelled data, and the reason is not that
labelling is hard -- it is that there has never been anywhere to put a label.
Every crop that has ever been judged was judged in a training script and thrown
away. This is the somewhere.

Three properties the tests are actually about:

* **A proposal is not a label.** A model's guess and a person's verdict live in
  the same file and must never be mistaken for each other, because the whole
  zero-false-positive protocol rests on the acceptance set being human. Only a
  `human` row with a reviewer and a timestamp counts as verified.
* **A row without a licence does not exist.** Training on an image nobody can
  point to a licence for is how a portfolio project becomes a liability.
  `append` refuses it rather than storing it with a blank.
* **The set can be frozen.** RoadRisk learned this the hard way: ground truth
  that can drift under a model is not ground truth. `verify` hashes what is
  there so a later commit can prove the acceptance set predates the training.
"""

from __future__ import annotations

import json

import pytest

from src.labels import (
    LabelError,
    append,
    freeze,
    label_id,
    load_schema,
    query,
    verify,
)

_ROW = {
    "id": "scan_x_f00001_0",
    "image": "crops/scan_x/f00001_0.jpg",
    "scan_id": "scan_x",
    "frame": "f00001.jpg",
    "bbox": [10.0, 20.0, 60.0, 70.0],
    "frame_size": [2560, 1440],
    "class": "cover",
    "source": "detector",
    "licence": "Mohamad's own footage",
}


def _row(**over):
    return {**_ROW, **over}


# --- the schema itself ------------------------------------------------------


def test_the_schema_ships_as_a_real_json_schema_document():
    """Written to disk so a trainer in another language can read it too."""
    schema = load_schema()

    assert schema["$schema"].startswith("http")
    assert schema["type"] == "object"
    for field in ("id", "scan_id", "frame", "bbox", "class", "source", "licence"):
        assert field in schema["required"], field
    assert set(schema["properties"]["source"]["enum"]) == {
        "detector",
        "claude-vision",
        "human",
    }


def test_a_row_round_trips_through_the_store(tmp_path):
    store = tmp_path / "labels.jsonl"
    append(_ROW, store=store)

    rows = query(store=store)

    assert len(rows) == 1
    assert rows[0]["bbox"] == [10.0, 20.0, 60.0, 70.0]
    assert rows[0]["frame_size"] == [2560, 1440]


def test_the_store_is_append_only(tmp_path):
    """Two appends, two lines -- the second never rewrites the first."""
    store = tmp_path / "labels.jsonl"
    append(_ROW, store=store)
    append(_row(id="scan_x_f00002_0", frame="f00002.jpg"), store=store)

    assert store.read_text(encoding="utf-8").count("\n") == 2
    assert len(query(store=store)) == 2
    # And a re-append of the same id is refused rather than silently duplicated.
    with pytest.raises(LabelError, match="already"):
        append(_ROW, store=store)


# --- the rules that make it trustworthy -------------------------------------


def test_a_row_without_a_licence_is_refused(tmp_path):
    store = tmp_path / "labels.jsonl"

    for bad in ("", "   ", None):
        with pytest.raises(LabelError, match="licence"):
            append(_row(licence=bad), store=store)

    assert not store.exists()


def test_an_unknown_class_or_source_is_refused(tmp_path):
    store = tmp_path / "labels.jsonl"

    with pytest.raises(LabelError, match="class"):
        append(_row(**{"class": "manhole"}), store=store)
    with pytest.raises(LabelError, match="source"):
        append(_row(source="gpt"), store=store)


def test_a_proposal_must_name_its_proposer(tmp_path):
    store = tmp_path / "labels.jsonl"

    with pytest.raises(LabelError, match="proposer"):
        append(_row(source="claude-vision"), store=store)

    append(_row(source="claude-vision", proposer="claude-opus-5"), store=store)
    assert query(store=store)[0]["proposer"] == "claude-opus-5"


def test_a_human_row_must_name_its_reviewer_and_when(tmp_path):
    store = tmp_path / "labels.jsonl"

    with pytest.raises(LabelError, match="reviewer"):
        append(_row(source="human"), store=store)
    with pytest.raises(LabelError, match="verified_at"):
        append(_row(source="human", reviewer="Mohamad"), store=store)


def test_only_human_rows_count_as_verified(tmp_path):
    """The acceptance set is people. A model's guess may train; it may not gate."""
    store = tmp_path / "labels.jsonl"
    append(_ROW, store=store)
    append(_row(id="b", source="claude-vision", proposer="claude-opus-5"), store=store)
    append(
        _row(
            id="c",
            source="human",
            reviewer="Mohamad",
            verified_at="2026-09-03T12:00:00-04:00",
        ),
        store=store,
    )

    assert len(query(store=store)) == 3
    verified = query(store=store, verified_only=True)
    assert [r["id"] for r in verified] == ["c"]


def test_query_filters_by_class_and_scan(tmp_path):
    store = tmp_path / "labels.jsonl"
    append(_ROW, store=store)
    append(_row(id="b", **{"class": "pothole"}), store=store)
    append(_row(id="c", scan_id="scan_y"), store=store)

    assert [r["id"] for r in query(store=store, label_class="pothole")] == ["b"]
    assert [r["id"] for r in query(store=store, scan_id="scan_y")] == ["c"]


# --- freezing ---------------------------------------------------------------


def test_freeze_then_verify_proves_nothing_moved(tmp_path):
    store = tmp_path / "labels.jsonl"
    append(_ROW, store=store)
    manifest = freeze(store=store, manifest=tmp_path / "manifest.json")

    assert manifest["n_rows"] == 1
    assert len(manifest["sha256"]) == 64
    assert verify(store=store, manifest=tmp_path / "manifest.json") is True


def test_verify_fails_once_a_row_is_added_after_the_freeze(tmp_path):
    store = tmp_path / "labels.jsonl"
    append(_ROW, store=store)
    freeze(store=store, manifest=tmp_path / "manifest.json")

    append(_row(id="later"), store=store)

    assert verify(store=store, manifest=tmp_path / "manifest.json") is False


def test_the_hash_does_not_depend_on_key_order(tmp_path):
    """Two stores with the same labels written differently hash the same."""
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    append(_ROW, store=a)
    shuffled = {k: _ROW[k] for k in reversed(list(_ROW))}
    b.write_text(json.dumps(shuffled) + "\n", encoding="utf-8")

    assert (
        freeze(store=a, manifest=tmp_path / "ma.json")["sha256"]
        == freeze(store=b, manifest=tmp_path / "mb.json")["sha256"]
    )


# --- ids --------------------------------------------------------------------


def test_ids_are_deterministic_and_carry_where_they_came_from():
    assert label_id("scan_x", "f00042.jpg", 3) == "scan_x_f00042_3"
    assert label_id("scan_x", "f00042.jpg", 3) == label_id("scan_x", "f00042.jpg", 3)
