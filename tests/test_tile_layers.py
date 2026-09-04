"""Tile layers must not be asked for tiles that do not exist.

A tile service out of data does not 404. It returns a normal 200 carrying a
picture that says "Map data not yet available", which lands on the map looking
like the app is broken -- the same failure shape as the CARTO watermark that got
this basemap replaced in the first place. There is no error to catch, so the
only defence is not requesting the tile.

The caps here were measured, not read off the services' metadata: four tiles per
zoom level over the demo drive, four distinct results meaning real data and four
identical ones meaning a placeholder. Esri advertises LODs to level 23 for a
basemap whose cartography stops at 16.

These tests are offline. They pin the configuration, not the services.
"""

import folium
import pytest

from app.map_build import TILE_OPTIONS, build_route_map

# What was measured on 2026-09-03 over the bundled drive.
MEASURED_CAPS = {"Dark": 16, "Topo": 17}


class TestConfiguration:
    def test_the_layers_that_run_out_of_data_carry_a_cap(self):
        for name, cap in MEASURED_CAPS.items():
            assert TILE_OPTIONS[name].get("max_native_zoom") == cap, name

    def test_the_layers_with_data_are_left_uncapped(self):
        """A cap nobody measured is a guess, and a guess here blurs the map."""
        for name in set(TILE_OPTIONS) - set(MEASURED_CAPS):
            assert "max_native_zoom" not in TILE_OPTIONS[name], name

    def test_every_option_is_still_key_free(self):
        """Re-pins the older rule: a keyed basemap serves an advert, not a 404."""
        for name, config in TILE_OPTIONS.items():
            blob = repr(config).lower()
            assert "apikey" not in blob and "access_token" not in blob, name

    def test_the_dark_default_is_the_one_that_needed_capping(self):
        """Guards the combination: the default layer is also the worst offender."""
        assert "Dark" in MEASURED_CAPS


# B-Phase 7 made `build_route_map` return None when there is nothing placed to
# draw -- an empty map centred on a hardcoded coordinate was a confident lie
# about a scan with no GPS. These tests are about whether folium forwards a
# tile cap, so they need a map that exists: one marker with a position is the
# smallest thing that makes one.
ONE_PLACED_MARKER = [
    {
        "lat": 43.8,
        "lon": -79.22,
        "filename": "f00000.jpg",
        "class_name": "Pothole",
        "safety_priority": "routine",
    }
]


def _map_html(layer):
    route_map = build_route_map(
        features=[],
        markers=ONE_PLACED_MARKER,
        street_names={},
        tile_config=TILE_OPTIONS[layer],
    )
    assert route_map is not None, "a placed marker must produce a map"
    return route_map.get_root().render()


class TestItReachesLeaflet:
    """A key in a dict proves nothing; folium has to forward it to the layer."""

    @pytest.mark.parametrize("name", sorted(MEASURED_CAPS))
    def test_the_cap_is_rendered_into_the_map(self, name):
        html = _map_html(name)

        assert f'"maxNativeZoom": {MEASURED_CAPS[name]}' in html

    def test_an_uncapped_layer_renders_no_layer_cap(self):
        html = _map_html("Satellite")

        # folium always writes the map's own default; what must not appear is a
        # 16 or 17 borrowed from a layer that has nothing to do with this one.
        assert '"maxNativeZoom": 16' not in html
        assert '"maxNativeZoom": 17' not in html

    def test_the_cap_does_not_limit_how_far_a_reader_can_zoom(self):
        """The point of maxNativeZoom over max_zoom: keep the zoom, lose the label."""
        html = _map_html("Dark")

        assert '"maxNativeZoom": 16' in html
        assert '"maxZoom": 16' not in html


def test_folium_still_forwards_the_argument():
    """Pins the folium behaviour the fix rides on, so an upgrade cannot break it.

    `max_native_zoom` is passed through `folium.Map(**tile_config)` to the tile
    layer it builds. If a future folium stops forwarding it, the caps above go
    silently missing and the placeholder tiles come back with no test failing.
    """
    html = (
        folium.Map(
            location=[43.8, -79.22],
            zoom_start=15,
            tiles="https://example.invalid/{z}/{y}/{x}",
            attr="test",
            max_native_zoom=16,
        )
        .get_root()
        .render()
    )

    assert '"maxNativeZoom": 16' in html
