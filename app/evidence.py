"""Read the committed evidence artifacts. Compute nothing.

Three files hold every number the Evidence page shows:

* ``data/validation/blind_rating/result_phase1.json`` -- the pre-registered
  rank-agreement result, written by ``scripts/analyze_blind_ratings.py --json``
  from the same run that printed it.
* ``data/validation/evidence.json`` -- how far the network PCI moves when the
  assumptions under it move, written by ``scripts/pci_sensitivity.py --json``,
  again from the run that printed the table.
* ``data/validation/evidence_notes.json`` -- the hand-maintained half: judge
  benchmarks quoted verbatim out of the model cards, and the limitations that
  are still open.

This module is deliberately stdlib-only. ``src/validation/__init__.py`` imports
``stats``, which imports ``scipy``, so a page that reached for the analysis code
would pull the whole scientific stack onto the app's boot path to re-derive
numbers that were settled and committed weeks ago. Reading a file is also the
honest shape: the page cannot quietly produce a different number from the one
that was pre-registered, because it has no way to compute one.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RANK_AGREEMENT_PATH = PROJECT_ROOT / "data/validation/blind_rating/result_phase1.json"
SENSITIVITY_PATH = PROJECT_ROOT / "data/validation/evidence.json"
NOTES_PATH = PROJECT_ROOT / "data/validation/evidence_notes.json"

# Claims this page may never make. "accuracy" is not on the list: the result's
# own quotable sentence ends "not PCI accuracy", and it ships verbatim, so the
# word appears here only ever inside a denial. The blocklist that lives in
# result_phase1.json under "never_say" is deliberately NOT rendered -- printing
# it would put "validated" and "compliant" on screen in the one context where
# they mean the opposite of a claim, and no reader would be helped by that.
NEVER_ON_SCREEN = ("validated", "validates", "compliant")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rank_agreement() -> dict:
    """The Lane V Phase 1 blind-rating result, exactly as committed."""
    return _read(RANK_AGREEMENT_PATH)


def pci_sensitivity() -> dict:
    """The PCI assumption sweep on the bundled demo drive, as committed."""
    return _read(SENSITIVITY_PATH)


def notes() -> dict:
    """Judge benchmarks and open limitations, hand-maintained and sourced."""
    return _read(NOTES_PATH)


def artifact_paths() -> dict[str, Path]:
    """Where each block on the page comes from, for the page's own footer."""
    return {
        "Rank agreement": RANK_AGREEMENT_PATH,
        "PCI sensitivity": SENSITIVITY_PATH,
        "Judge benchmarks and open limitations": NOTES_PATH,
    }
