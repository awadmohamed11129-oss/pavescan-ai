"""The report cache has to be fast AND right, and right is the hard half.

Building the report cost about a second of every Report page rerun. Caching it
is easy; the risk is a key that misses something, so a visitor types their name
into the inspector field, the key does not move, and they are handed back the
PDF from before they typed it. Every input that changes the document therefore
gets a test saying the key moved.
"""

import json
import time
from pathlib import Path

import pytest

from app.report_cache import (
    render_report,
    report_cache_key,
    results_digest,
)
from src.reporting.generator import REPORT_FORMAT_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO = REPO_ROOT / "data" / "demo" / "demo_scan"

BASE = {
    "active_scan": "/scans/one",
    "digest": "abc123",
    "priority_overrides": {},
    "project_name": "Pavement Inspection",
    "inspector_name": "",
    "notes": "",
    "segment_len_m": 100.0,
}


class TestTheKeyMovesWhenTheReportWould:
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("active_scan", "/scans/two"),
            ("digest", "def456"),
            ("project_name", "Ward 23 resurfacing"),
            ("inspector_name", "M. Awad"),
            ("notes", "Second pass after rain."),
            ("segment_len_m", 50.0),
            ("priority_overrides", {"d1": "critical"}),
        ],
    )
    def test_changing_an_input_changes_the_key(self, field, value):
        assert report_cache_key(**{**BASE, field: value}) != report_cache_key(**BASE)

    def test_an_override_is_caught_even_though_the_count_is_unchanged(self):
        """The case a count-based key would miss.

        Overriding a priority rewrites the priority tiles and the maintenance
        plan while leaving the number of defects exactly as it was.
        """
        one = report_cache_key(**{**BASE, "priority_overrides": {"d1": "critical"}})
        two = report_cache_key(**{**BASE, "priority_overrides": {"d1": "routine"}})

        assert one != two

    def test_override_order_does_not_matter(self):
        """Same overrides, different dict order, same report, same key."""
        a = report_cache_key(**{**BASE, "priority_overrides": {"a": 1, "b": 2}})
        b = report_cache_key(**{**BASE, "priority_overrides": {"b": 2, "a": 1}})

        assert a == b

    def test_the_generator_version_is_in_the_key(self):
        """st.cache_data watches render_report's source, not the generator's.

        Without the version in the key, editing the report's layout leaves the
        cache serving a PDF built by code that no longer exists.
        """
        assert str(REPORT_FORMAT_VERSION) in report_cache_key(**BASE)

    def test_identical_inputs_give_an_identical_key(self):
        assert report_cache_key(**BASE) == report_cache_key(**dict(BASE))

    def test_none_overrides_reads_as_empty(self):
        assert report_cache_key(**{**BASE, "priority_overrides": None}) == (
            report_cache_key(**BASE)
        )


class TestResultsDigest:
    def test_no_scan(self):
        assert results_digest(None) == "no-scan"

    def test_scan_with_no_results_file(self, tmp_path):
        assert results_digest(str(tmp_path)) == "no-results"

    def test_two_different_files_hash_differently(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        for d, payload in ((a, {"x": 1}), (b, {"x": 2})):
            d.mkdir()
            (d / "results.json").write_text(json.dumps(payload), encoding="utf-8")

        assert results_digest(str(a)) != results_digest(str(b))

    def test_rewriting_a_scan_in_place_changes_the_digest(self, tmp_path):
        """The hole a `path|len|len` key would leave open."""
        (tmp_path / "results.json").write_text('{"defects": [1, 2]}', encoding="utf-8")
        before = results_digest(str(tmp_path))

        (tmp_path / "results.json").write_text('{"defects": [3, 4]}', encoding="utf-8")

        assert results_digest(str(tmp_path)) != before

    def test_the_same_file_hashes_the_same_twice(self, tmp_path):
        (tmp_path / "results.json").write_text('{"a": 1}', encoding="utf-8")

        assert results_digest(str(tmp_path)) == results_digest(str(tmp_path))


@pytest.mark.skipif(
    not (DEMO / "results.json").exists(), reason="bundled demo scan not on disk"
)
class TestItIsActuallyFaster:
    """G3: the second build of the same report must be a lookup, not a render."""

    @staticmethod
    def _inputs():
        from src.reporting.counts import defect_counts
        from src.reporting.evidence import evidence_rows
        from src.reporting.segments import network_pci, segment_pci, undersized_spans
        from src.video import jobs

        results = json.loads((DEMO / "results.json").read_text(encoding="utf-8"))
        detection_results, coords = jobs.rehydrate(results)
        counted = defect_counts(results["defects"]).counted
        segments = segment_pci(counted, coords, 100.0)
        return {
            "detection_results": detection_results,
            "uploaded_files": [],
            "scan_coords": coords,
            "scan_defects": counted,
            "segments": segments,
            "street_segments": [],
            "route_len_m": sum(float(s["length_m"]) for s in segments) or None,
            "pci_override": network_pci(segments) if segments else None,
            "evidence": evidence_rows(counted, scan_dir=str(DEMO)),
            "unscored_spans": undersized_spans(counted, coords),
            "project_info": {
                "project_name": "Pavement Inspection",
                "inspector_name": "Not specified",
                "notes": "",
                "inspector_has_overrides": False,
                "manholes_excluded": 8,
            },
        }

    def test_second_call_is_a_cache_hit(self):
        inputs = self._inputs()
        key = f"timing-test-{time.time_ns()}"

        t0 = time.perf_counter()
        first_html, first_pdf = render_report(inputs, key)
        cold_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        second_html, second_pdf = render_report(inputs, key)
        warm_ms = (time.perf_counter() - t1) * 1000

        assert second_html == first_html
        assert second_pdf == first_pdf
        assert warm_ms < 50, f"cache hit took {warm_ms:.0f} ms (cold {cold_ms:.0f} ms)"
        assert warm_ms < cold_ms

    def test_a_different_key_rebuilds(self):
        """Proves the speed above comes from the key, not from a global memo."""
        inputs = self._inputs()
        render_report(inputs, f"warm-{time.time_ns()}")

        t0 = time.perf_counter()
        render_report(inputs, f"cold-{time.time_ns()}")
        rebuild_ms = (time.perf_counter() - t0) * 1000

        assert rebuild_ms > 50, (
            f"a new key returned in {rebuild_ms:.0f} ms, so it did not rebuild"
        )

    def test_the_cached_pdf_is_a_real_pdf(self):
        """A cache that returns the wrong bytes fast is worse than no cache."""
        _, pdf = render_report(self._inputs(), f"shape-{time.time_ns()}")

        assert pdf.startswith(b"%PDF-")
        assert len(pdf) > 50_000


@pytest.mark.skipif(
    not (DEMO / "results.json").exists(), reason="bundled demo scan not present"
)
class TestTheCacheDoesNotEatTheAppendix:
    """The merge that introduced the cache nearly deleted B-Phase 6 from the PDF.

    `render_report` was written against a generator that had no evidence
    appendix and no undersized-road sentence, so it called
    `generate_report_html` without either argument. Routing the Report page
    through it would have dropped both from every PDF while every B-Phase 6
    test kept passing -- they call the generator directly, not through the
    cache. This is the assertion that was missing.
    """

    def test_the_appendix_survives_the_cache(self):
        inputs = TestItIsActuallyFaster._inputs()
        assert inputs["evidence"], "the demo scan should produce evidence rows"
        html, _ = render_report(inputs, f"appendix-{time.time_ns()}")
        assert "highest-priority findings" in html, (
            "the evidence appendix did not reach the report"
        )
        crops = [row["crop"] for row in inputs["evidence"] if row.get("crop")]
        assert crops, "the bundled scan should render at least one crop"
        for crop in crops:
            assert crop in html, "an appendix crop was built but never printed"

    def test_dropping_evidence_is_loud_rather_than_silent(self):
        """A caller that forgets the appendix must fail, not ship without it."""
        inputs = TestItIsActuallyFaster._inputs()
        del inputs["evidence"]
        with pytest.raises(KeyError):
            render_report(inputs, f"missing-evidence-{time.time_ns()}")
