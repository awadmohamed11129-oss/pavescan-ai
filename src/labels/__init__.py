"""The label store: where a claim about a crop goes so it survives training.

Both judges are starved of labelled data, and the reason is not that labelling
is hard. It is that there was nowhere to put a label. Every crop that has ever
been judged in this project was cut inside a training script, used once, and
thrown away, so the next run started from nothing and no acceptance set could
outlive the model it was meant to gate.

This module is the somewhere. Four functions and one rule each:

``append``  validates against ``data/labels/schema.json`` and refuses rather
            than storing something unusable -- no licence, unknown class, a
            proposal with no proposer, a human verdict with no reviewer.
``query``   reads rows back, and knows that only a human row is verified.
``freeze``  hashes the store so an acceptance set can be proved to predate the
            model it gates.
``verify``  checks that hash again later.

Deliberately stdlib-only. A trainer, a script and a Streamlit page all need to
read labels, and none of them should pay for cv2 or torch to do it.

The store is append-only. A correction is a new row from a ``human`` source;
``query(latest=True)`` resolves an id to its last human row, or to its last row
if no human has spoken. Editing history in place is how an acceptance set
quietly becomes the thing it was supposed to check.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LABELS_DIR = REPO_ROOT / "data" / "labels"
DEFAULT_STORE = LABELS_DIR / "labels.jsonl"
DEFAULT_MANIFEST = LABELS_DIR / "manifest.json"
SCHEMA_PATH = LABELS_DIR / "schema.json"

# The one licence string the bundled footage may use. Anything else has to be
# spelled out by whoever imports it.
OWN_FOOTAGE = "Mohamad's own footage"


class LabelError(ValueError):
    """A row that may not enter the store, and why."""


def load_schema(path: Path | None = None) -> dict:
    """The JSON Schema document, read from disk rather than duplicated here."""
    return json.loads((path or SCHEMA_PATH).read_text(encoding="utf-8"))


def label_id(scan_id: str, frame: str, index: int) -> str:
    """`<scan>_<frame stem>_<index>` -- the same detection, always the same id.

    Determinism is what lets crops be thrown away and re-cut without forking
    the store, and what makes "has this been reviewed?" answerable without
    comparing pixels.
    """
    return f"{scan_id}_{Path(frame).stem}_{index}"


# --- validation -------------------------------------------------------------
#
# A hand-rolled check of the subset of JSON Schema this file actually uses:
# required, type, enum, minLength, min/maxItems. NOT a JSON Schema validator --
# it will not honour a keyword nobody here writes. That is a deliberate trade:
# the schema stays a real, portable document that another language can read,
# while the app gains no dependency for four rules.

_TYPES = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "array": list,
    "object": dict,
    "boolean": bool,
}


def _check_type(name: str, value, spec: dict) -> None:
    declared = spec.get("type")
    if declared is None:
        return
    allowed = [declared] if isinstance(declared, str) else list(declared)
    if value is None:
        if "null" in allowed:
            return
        raise LabelError(f"{name}: must not be null")
    types = tuple(
        t for key in allowed if key != "null" for t in _as_tuple(_TYPES.get(key))
    )
    # bool is an int in Python and would sail through a "number" check.
    if types and (isinstance(value, bool) or not isinstance(value, types)):
        raise LabelError(
            f"{name}: expected {'/'.join(allowed)}, got {type(value).__name__}"
        )


def _as_tuple(value) -> tuple:
    if value is None:
        return ()
    return value if isinstance(value, tuple) else (value,)


def _validate(row: dict, schema: dict) -> None:
    properties = schema["properties"]

    unknown = set(row) - set(properties)
    if unknown:
        raise LabelError(f"unknown field(s): {', '.join(sorted(unknown))}")

    for field in schema["required"]:
        if field not in row:
            raise LabelError(f"{field}: required")

    for name, value in row.items():
        spec = properties[name]
        _check_type(name, value, spec)
        if value is None:
            continue
        if "enum" in spec and value not in spec["enum"]:
            raise LabelError(
                f"{name}: {value!r} is not one of {', '.join(spec['enum'])}"
            )
        if "minLength" in spec and len(str(value).strip()) < spec["minLength"]:
            raise LabelError(f"{name}: must not be blank")
        if isinstance(value, list):
            if "minItems" in spec and len(value) < spec["minItems"]:
                raise LabelError(f"{name}: needs {spec['minItems']} items")
            if "maxItems" in spec and len(value) > spec["maxItems"]:
                raise LabelError(f"{name}: takes at most {spec['maxItems']} items")
            for item in value:
                _check_type(f"{name}[]", item, spec.get("items", {}))
        for bound, ok in (
            ("minimum", lambda v, b: v >= b),
            ("maximum", lambda v, b: v <= b),
        ):
            if (
                bound in spec
                and isinstance(value, (int, float))
                and not ok(value, spec[bound])
            ):
                raise LabelError(f"{name}: {bound} is {spec[bound]}")

    # Rules the schema cannot express, and which are the point of the store.
    if not str(row.get("licence") or "").strip():
        raise LabelError("licence: mandatory, and a blank is not a licence")
    if row["source"] == "claude-vision" and not row.get("proposer"):
        raise LabelError("proposer: required when source is claude-vision")
    if row["source"] == "human":
        if not row.get("reviewer"):
            raise LabelError("reviewer: required when source is human")
        if not row.get("verified_at"):
            raise LabelError("verified_at: required when source is human")


# --- the store --------------------------------------------------------------


def _canonical(row: dict) -> str:
    """One row, one line, key order fixed -- so the hash is about the labels."""
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read_rows(store: Path | None = None) -> list[dict]:
    """Every row in file order, blank lines skipped. No validation."""
    path = Path(store) if store else DEFAULT_STORE
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append(row: dict, *, store: Path | None = None, schema: dict | None = None) -> dict:
    """Validate and append one row. Raises ``LabelError`` rather than storing junk.

    An id already in the store is refused. Appending the same detection twice
    is nearly always a re-run rather than an intention, and a store with two
    rows for one id makes every count downstream ambiguous. A genuine change of
    mind is a new row with ``source="human"`` and its own id suffix, which
    ``ingest_review`` writes.
    """
    path = Path(store) if store else DEFAULT_STORE
    _validate(row, schema or load_schema())

    if any(existing["id"] == row["id"] for existing in read_rows(path)):
        raise LabelError(f"{row['id']}: already in the store")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(_canonical(row) + "\n")
    return row


def append_many(rows, *, store: Path | None = None) -> int:
    """``append`` over an iterable, schema read once. Returns how many landed."""
    schema = load_schema()
    return sum(bool(append(row, store=store, schema=schema)) for row in rows)


def query(
    *,
    store: Path | None = None,
    scan_id: str | None = None,
    label_class: str | None = None,
    source: str | None = None,
    verified_only: bool = False,
    latest: bool = False,
) -> list[dict]:
    """Rows matching every filter given, in file order.

    ``verified_only`` means human rows and nothing else. A model proposal may
    train; it may never be the thing that decides whether training worked --
    that is the whole zero-false-positive protocol in one filter.

    ``latest`` collapses an id to its last human row, or to its last row when no
    human has spoken, which is how an append-only file answers "what do we
    currently believe about this crop".
    """
    rows = read_rows(store)

    if latest:
        best: dict[str, dict] = {}
        for row in rows:
            kept = best.get(row["id"])
            if kept is None or row["source"] == "human" or kept["source"] != "human":
                best[row["id"]] = row
        rows = list(best.values())

    return [
        row
        for row in rows
        if (scan_id is None or row["scan_id"] == scan_id)
        and (label_class is None or row["class"] == label_class)
        and (source is None or row["source"] == source)
        and (not verified_only or row["source"] == "human")
    ]


# --- freezing ---------------------------------------------------------------


def store_hash(store: Path | None = None) -> str:
    """SHA-256 over the canonical rows, sorted by id.

    Canonical and sorted so the hash is a statement about the labels rather
    than about how the file happened to be written -- two stores holding the
    same claims agree even if one was appended in a different order or with a
    different key order.
    """
    digest = hashlib.sha256()
    for line in sorted(_canonical(row) for row in read_rows(store)):
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def freeze(*, store: Path | None = None, manifest: Path | None = None) -> dict:
    """Write a manifest recording what the store holds right now.

    This is the RoadRisk lesson applied to labels: ground truth that can drift
    under a model is not ground truth. Freeze before training, commit the
    manifest, and the acceptance set can later be proved to predate the weights
    it gates.
    """
    rows = read_rows(store)
    by_source: dict[str, int] = {}
    by_class: dict[str, int] = {}
    for row in rows:
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1
        by_class[row["class"]] = by_class.get(row["class"], 0) + 1

    payload = {
        "sha256": store_hash(store),
        "n_rows": len(rows),
        "n_verified": sum(1 for r in rows if r["source"] == "human"),
        "by_source": dict(sorted(by_source.items())),
        "by_class": dict(sorted(by_class.items())),
    }
    path = Path(manifest) if manifest else DEFAULT_MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def verify(*, store: Path | None = None, manifest: Path | None = None) -> bool:
    """True when the store still hashes to what the manifest recorded."""
    path = Path(manifest) if manifest else DEFAULT_MANIFEST
    if not path.exists():
        return False
    recorded = json.loads(path.read_text(encoding="utf-8"))
    return recorded.get("sha256") == store_hash(store)
