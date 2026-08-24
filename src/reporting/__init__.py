"""Reporting module — PDF inspection report generation.

The PCI scorers are imported eagerly (they are stdlib-only). The report
renderer is NOT: importing it pulls matplotlib and xhtml2pdf, ~0.68 s and
~56 MB RSS. Because Python runs this file before any submodule, an eager
`from .generator import ...` here would make `src.reporting.pci` just as
expensive as the renderer and defeat the whole split. Hence PEP 562.
"""

from src.reporting.pci import (
    compute_pci_score,
    exclude_manhole_suspects,
    rating_for,
)

_RENDERER_EXPORTS = frozenset(
    {"generate_chart_base64", "generate_report_html", "html_to_pdf"}
)

__all__ = [
    "compute_pci_score",
    "exclude_manhole_suspects",
    "generate_chart_base64",
    "generate_report_html",
    "html_to_pdf",
    "rating_for",
]


def __getattr__(name: str):
    """Load the report renderer only when one of its names is actually used."""
    if name in _RENDERER_EXPORTS:
        from src.reporting import generator

        return getattr(generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
