"""Tests for the V1 recall diagnostic script."""

from typing import get_type_hints

from scripts.diagnose_v1_recall import integrity_check


def test_integrity_check_return_annotation_is_resolvable():
    """Catch undeclared model types that break runtime annotation introspection."""
    assert get_type_hints(integrity_check)["return"] == dict[str, object]
