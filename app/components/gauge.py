"""Inline SVG instruments for condition scores."""

from html import escape

from app.ui import CONDITION_INK, INK, INK_DIM, RULE


def pci_gauge(score: int, rating: str, size: int = 220) -> str:
    """Return a semicircular 0–100 PCI gauge for ``st.html``."""
    shown = min(100, max(0, int(score)))
    safe_rating = escape(str(rating))
    band_ink = CONDITION_INK.get(rating, INK)
    height = round(size * 0.73)

    return f"""<svg xmlns="http://www.w3.org/2000/svg"
  width="{size}" height="{height}" viewBox="0 0 220 160"
  role="img" aria-label="PCI {shown}, {safe_rating}">
  <path d="M 20 120 A 90 90 0 0 1 200 120" fill="none"
    stroke="{RULE}" stroke-width="14" stroke-linecap="round" pathLength="100" />
  <path d="M 20 120 A 90 90 0 0 1 200 120" fill="none"
    stroke="{band_ink}" stroke-width="14" stroke-linecap="round" pathLength="100"
    stroke-dasharray="{shown} 100" />
  <text x="110" y="105" text-anchor="middle" fill="{INK}"
    font-family="'Barlow Condensed', 'Arial Narrow', sans-serif"
    font-size="58" font-weight="600">{shown}</text>
  <text x="110" y="139" text-anchor="middle" fill="{INK_DIM}"
    font-family="'IBM Plex Sans', Arial, sans-serif"
    font-size="16" font-weight="600">{safe_rating}</text>
</svg>"""
