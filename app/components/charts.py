"""Small Plotly primitives for the Asphalt visual identity."""

import plotly.graph_objects as go

from app.ui import ACCENT, INK


def asphalt_template() -> go.layout.Template:
    """Return the transparent, grid-free chart template used by the app."""
    return go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"family": "IBM Plex Sans", "color": INK},
            colorway=[ACCENT],
            margin={"l": 8, "r": 8, "t": 8, "b": 8},
            xaxis={"showgrid": False},
            yaxis={"showgrid": False},
        )
    )


def bar_by_class(counts: dict[str, int]) -> go.Figure:
    """Build a one-trace class-count bar chart."""
    return go.Figure(
        data=[go.Bar(x=list(counts), y=list(counts.values()), marker_color=ACCENT)],
        layout=go.Layout(template=asphalt_template(), showlegend=False),
    )
