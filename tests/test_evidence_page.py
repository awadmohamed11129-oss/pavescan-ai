"""The Evidence page shows committed numbers, and only committed numbers.

The page itself is Streamlit and is checked in a browser (see the Lane V
ledger, gate G1c.1). What these tests hold down is the contract underneath it:

* the artifacts it reads are reproducible from the code that wrote them,
* every judge figure on the page is a literal quote from the model card it
  cites, so a card and the page cannot drift apart,
* importing the page's data layer does not drag scipy onto the app's boot path,
* no figure is typed into the page source, and
* no forbidden claim can reach the screen through an artifact field.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app import evidence

PAGE = REPO_ROOT / "app" / "pages" / "6_Evidence.py"
DATA_LAYER = REPO_ROOT / "app" / "evidence.py"
DEMO_RESULTS = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"


def _strings(node) -> list[str]:
    """Every string anywhere inside a parsed artifact, keys included."""
    if isinstance(node, dict):
        return [k for k in node] + [s for v in node.values() for s in _strings(v)]
    if isinstance(node, list):
        return [s for v in node for s in _strings(v)]
    return [node] if isinstance(node, str) else []


class TestArtifactsExist:
    def test_all_three_are_committed(self):
        for path in evidence.artifact_paths().values():
            assert path.exists(), f"{path} is not on disk"

    def test_the_result_still_carries_what_the_page_renders(self):
        result = evidence.rank_agreement()
        # Counts, not contents: the contents are pre-registered and must never
        # be edited, but an artifact that quietly loses a caveat would render a
        # shorter, friendlier page and nothing else would notice.
        assert len(result["caveats"]) == 5
        assert len(result["limitations"]) == 10
        assert len(result["pre_registration"]["commits"]) == 4
        for block in ("primary", "sensitivity"):
            for key in ("n", "n_clips", "rho", "ci_95", "permutation_p", "verdict"):
                assert key in result[block]


class TestSensitivityIsReproducible:
    def test_committed_evidence_json_matches_a_fresh_sweep(self, tmp_path):
        """The committed file is what the script writes today, or it is stale.

        Unlike result_phase1.json -- which is pre-registered and reproduces
        only on the machine that has the rating file's mtimes -- this artifact
        is a pure function of the bundled demo scan, so a drifted copy is
        always a bug and never an environment difference.
        """
        fresh = tmp_path / "evidence.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "pci_sensitivity.py"),
                "--results",
                str(DEMO_RESULTS),
                "--json",
                str(fresh),
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(fresh.read_text(encoding="utf-8")) == json.loads(
            evidence.SENSITIVITY_PATH.read_text(encoding="utf-8")
        )

    def test_the_headline_band_brackets_the_reported_score(self):
        sens = evidence.pci_sensitivity()
        band = sens["headline_band"]
        assert band["low"] <= band["as_reported"] <= band["high"]
        assert band["as_reported"] == sens["reported_pci"]

    def test_the_closing_paragraph_is_the_scripts_own_words(self):
        # The page must not be able to soften it independently of the terminal.
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import pci_sensitivity

        assert evidence.pci_sensitivity()["not_an_astm_survey"] == (
            pci_sensitivity.NOT_A_SURVEY
        )


class TestJudgeQuotesAreLiteral:
    """Every judge figure on the page is a quote, checked against its card."""

    @staticmethod
    def _claims():
        for judge in evidence.notes()["judges"]:
            for claim in judge["claims"]:
                yield judge["name"], claim

    def test_every_claim_names_a_source_and_a_quote(self):
        claims = list(self._claims())
        assert claims, "no judge claims at all"
        for _, claim in claims:
            assert claim["quote"].strip()
            assert claim["source"].strip()

    def test_every_quote_appears_verbatim_in_the_file_it_cites(self):
        misses = []
        for judge_name, claim in self._claims():
            card = (REPO_ROOT / claim["source"]).read_text(encoding="utf-8")
            if claim["quote"] not in card:
                misses.append(f"{judge_name}: {claim['claim']} -> {claim['source']}")
        assert not misses, "quotes that no longer match their source: " + "; ".join(
            misses
        )

    def test_the_unshipped_judge_is_named_as_unshipped(self):
        statuses = {j["name"]: j["status"] for j in evidence.notes()["judges"]}
        assert any("NOT SHIPPED" in s for s in statuses.values()), statuses


class TestOpenLimitations:
    def test_the_sample_unit_note_is_closed_and_says_what_the_fix_moved(self):
        items = evidence.notes()["open_limitations"]
        su1 = next(i for i in items if i["id"] == "SU1")
        assert su1["status"] == "CLOSED"
        assert su1["pending_phase"] == "B-Phase 5"
        assert "sample unit" in su1["text"].lower()

    def test_a_closed_limitation_carries_the_numbers_it_closed_on(self):
        """A status flip on its own would leave the prose describing a live bug.

        The page quotes this text verbatim under its own heading, so a CLOSED
        item has to read as a fixed one and say what the fix cost or did not.
        """
        su1 = next(i for i in evidence.notes()["open_limitations"] if i["id"] == "SU1")
        assert "55 units" in su1["text"]
        assert "84.9234" in su1["text"]
        assert su1["when_fixed"].startswith("Done ")

    def test_every_limitation_carries_the_fields_the_page_prints(self):
        for item in evidence.notes()["open_limitations"]:
            for field in ("title", "status", "text", "pending_phase", "recorded_in"):
                assert item.get(field), (item.get("id"), field)


class TestNothingIsRecomputedAtRenderTime:
    def test_importing_the_data_layer_pulls_in_no_scientific_stack(self):
        """Run in a fresh interpreter: sys.modules is process-global.

        The suite imports scipy elsewhere, so an in-process assertion here
        would pass or fail on test ordering rather than on the import graph.
        """
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r});"
                    " import app.evidence as e; e.rank_agreement();"
                    " e.pci_sensitivity(); e.notes();"
                    " heavy = [m for m in ('scipy', 'numpy', 'torch', 'pandas')"
                    " if m in sys.modules];"
                    " src = [m for m in sys.modules if m.startswith('src.')];"
                    " print(heavy, src)"
                ),
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "[] []", proc.stdout

    @pytest.mark.parametrize("path", [PAGE, DATA_LAYER])
    def test_the_page_never_imports_the_analysis_code(self, path):
        source = path.read_text(encoding="utf-8")
        for banned in ("scipy", "src.validation", "src.reporting", "numpy"):
            assert not re.search(
                rf"^\s*(from|import)\s+{re.escape(banned)}", source, re.MULTILINE
            ), f"{path.name} imports {banned}"


class TestNoFigureIsTypedIntoThePage:
    # A number that appears in the page source is a number that can go stale
    # without any artifact changing. These are the distinctive figures from the
    # three artifacts; none of them can occur in a CSS rule by accident.
    FIGURES = (
        "0.40",
        "0.48",
        "0.711",
        "0.723",
        "8 of 14",
        "0.731",
        "0.000 recall",
        "0.795",
        "78 to 90",
    )

    @pytest.mark.parametrize("figure", FIGURES)
    def test_figure_is_not_hardcoded(self, figure):
        assert figure not in PAGE.read_text(encoding="utf-8")


class TestForbiddenClaims:
    """No artifact field the page can render may carry a forbidden claim."""

    def test_no_artifact_field_says_validated_or_compliant(self):
        result = evidence.rank_agreement()
        # never_say IS the blocklist; it is the one field the page must not
        # render, and app/evidence.py documents why.
        renderable = {k: v for k, v in result.items() if k != "never_say"}
        pools = {
            "result_phase1.json": renderable,
            "evidence.json": evidence.pci_sensitivity(),
            "evidence_notes.json": evidence.notes(),
        }
        hits = [
            f"{name}: {word} in {text[:80]!r}"
            for name, pool in pools.items()
            for text in _strings(pool)
            for word in evidence.NEVER_ON_SCREEN
            if word in text.lower()
        ]
        assert not hits, hits

    def test_the_page_does_not_render_the_blocklist(self):
        assert "never_say" not in PAGE.read_text(encoding="utf-8")

    def test_every_use_of_the_word_accuracy_is_a_denial(self):
        """The quotable sentence ships verbatim and ends "not PCI accuracy".

        The word is therefore allowed on this page, but only ever inside a
        denial -- so this asserts the shape of every occurrence rather than
        banning the word and breaking the verbatim requirement.
        """
        pool = {k: v for k, v in evidence.rank_agreement().items() if k != "never_say"}
        for text in _strings(pool):
            for match in re.finditer(r"accuracy", text, re.IGNORECASE):
                before = text[max(0, match.start() - 60) : match.start()].lower()
                assert "not " in before or "no " in before, text


class TestTheNavListsThePage:
    def test_evidence_is_in_the_sidebar(self):
        from app.nav import _PAGES

        paths = [p for p, _, _ in _PAGES]
        assert "pages/6_Evidence.py" in paths
        assert paths[-1] == "pages/6_Evidence.py", "evidence belongs after the app"
