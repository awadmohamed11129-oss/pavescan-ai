"""Tests for the Asphalt Plotly helpers."""

from app.components.charts import asphalt_template, bar_by_class


def test_asphalt_template_has_transparent_quiet_plot_surfaces():
    layout = asphalt_template().layout

    assert layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert layout.font.family == "IBM Plex Sans"
    assert layout.colorway[0] == "#F2C200"
    assert layout.xaxis.showgrid is False
    assert layout.yaxis.showgrid is False
    assert (layout.margin.l, layout.margin.r, layout.margin.t, layout.margin.b) == (
        8,
        8,
        8,
        8,
    )


def test_bar_by_class_has_one_trace():
    figure = bar_by_class({"Longitudinal": 12, "Pothole": 3})

    assert len(figure.data) == 1
    assert tuple(figure.data[0].x) == ("Longitudinal", "Pothole")
    assert tuple(figure.data[0].y) == (12, 3)
    assert figure.data[0].marker.color == "#F2C200"
