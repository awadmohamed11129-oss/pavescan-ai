"""Plan a drive that actually collects correlation-test evidence.

The existing Scarborough scan covers 3.58 km and touches exactly one capital
works project, which is why the test cannot be run on footage already in hand.
Toronto has ~1,300 usable blocks; the problem is purely that a drive taken for
other reasons does not pass them.

This picks a dense, class-balanced cluster of blocks near a start point and
orders them into a tour, emitting a GPX of waypoints, a folium map, and a CSV
checklist. It does NOT compute turn-by-turn directions -- that needs a routing
engine and a road graph. Waypoints are what a phone navigation app can consume,
and the street list is what a human can actually follow.

Balance is enforced rather than hoped for: a route made only of scheduled blocks
would produce no contrast, and the positive control (renewed blocks scoring
higher) is the part of the test that can catch a detector measuring nothing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.ground_truth import (
    METRIC_CRS,
    GroundTruthClass,
    load_projects,
)

RENEWED = GroundTruthClass.RENEWED.value
SCHEDULED = GroundTruthClass.SCHEDULED.value

# Straight-line tours understate real driving: streets are a grid and blocks are
# one-way or discontinuous. Measured detour factors for urban grids run 1.25-1.4;
# 1.3 keeps the reported estimate honest without pretending to route.
DETOUR_FACTOR = 1.3

# Scan scan_20260815-072223_404a starts here.
DEFAULT_START = (43.80576172, -79.2182024)

LEGEND_HTML = (
    '<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:#fff;'
    'padding:10px 14px;border:1px solid #999;font:13px sans-serif">'
    "<b>Correlation route</b><br>"
    '<span style="color:#1a9850">&#9644;</span> RENEWED (expect high PCI)<br>'
    '<span style="color:#d73027">&#9644;</span> SCHEDULED (expect low PCI)'
    "</div>"
)


def _densest_center(projects: gpd.GeoDataFrame, radius_m: float) -> tuple[float, float]:
    """Centre maximising the *balanced* block count within `radius_m`.

    Scored on min(renewed, scheduled) so a pocket of forty scheduled blocks and
    no renewed ones cannot win: it would yield a route with no contrast.
    """
    centroids = projects.geometry.centroid
    best, best_score = None, -1
    for point in centroids:
        near = projects[centroids.distance(point) <= radius_m]
        counts = near.gt_class.value_counts()
        score = min(counts.get(RENEWED, 0), counts.get(SCHEDULED, 0))
        if score > best_score:
            best, best_score = point, score
    return (best.x, best.y)


def _greedy_tour(
    points: list[tuple[float, float]], start: tuple[float, float]
) -> list[int]:
    """Nearest-neighbour ordering. Good enough to compare candidate routes."""
    remaining = list(range(len(points)))
    order: list[int] = []
    cursor = start
    while remaining:
        nearest = min(
            remaining,
            key=lambda i: (
                (points[i][0] - cursor[0]) ** 2 + (points[i][1] - cursor[1]) ** 2
            ),
        )
        order.append(nearest)
        cursor = points[nearest]
        remaining.remove(nearest)
    return order


def _tour_length_m(
    points: list[tuple[float, float]], start: tuple[float, float]
) -> float:
    total = 0.0
    cursor = start
    for point in points:
        total += ((point[0] - cursor[0]) ** 2 + (point[1] - cursor[1]) ** 2) ** 0.5
        cursor = point
    return total


def write_gpx(selected: gpd.GeoDataFrame, path: Path) -> None:
    gpx = ET.Element(
        "gpx",
        version="1.1",
        creator="PaveScan correlation route",
        xmlns="http://www.topografix.com/GPX/1/1",
    )
    wgs = selected.to_crs("EPSG:4326")
    for i, (_, row) in enumerate(wgs.iterrows(), start=1):
        centroid = row.geometry.centroid
        waypoint = ET.SubElement(
            gpx, "wpt", lat=f"{centroid.y:.6f}", lon=f"{centroid.x:.6f}"
        )
        ET.SubElement(waypoint, "name").text = f"{i:02d} {row.street or 'unnamed'}"
        ET.SubElement(
            waypoint, "desc"
        ).text = (
            f"{row.gt_class} | {row.street} from {row.from_street} to {row.to_street}"
        )
    ET.ElementTree(gpx).write(path, encoding="utf-8", xml_declaration=True)


def write_map(
    selected: gpd.GeoDataFrame, start_wgs: tuple[float, float], path: Path
) -> None:
    import folium

    wgs = selected.to_crs("EPSG:4326")
    fmap = folium.Map(location=list(start_wgs), zoom_start=14, tiles="cartodbpositron")
    folium.Marker(
        list(start_wgs), tooltip="START", icon=folium.Icon(color="blue", icon="play")
    ).add_to(fmap)
    colors = {RENEWED: "#1a9850", SCHEDULED: "#d73027"}
    for i, (_, row) in enumerate(wgs.iterrows(), start=1):
        color = colors.get(row.gt_class, "#888888")
        folium.GeoJson(
            row.geometry.__geo_interface__,
            style_function=lambda _f, c=color: {
                "color": c,
                "weight": 6,
                "opacity": 0.85,
            },
            tooltip=(
                f"{i:02d}. {row.street} ({row.gt_class})<br>"
                f"{row.from_street} to {row.to_street}"
            ),
        ).add_to(fmap)
    fmap.get_root().html.add_child(folium.Element(LEGEND_HTML))
    fmap.save(str(path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-lat", type=float, default=DEFAULT_START[0])
    parser.add_argument("--start-lon", type=float, default=DEFAULT_START[1])
    parser.add_argument(
        "--per-class",
        type=int,
        default=25,
        help="target blocks per class (RENEWED and SCHEDULED each)",
    )
    parser.add_argument("--radius-km", type=float, default=3.0)
    parser.add_argument(
        "--as-of",
        default=dt.datetime.now().astimezone().date().isoformat(),
        help="drive date; decides which blocks count as already renewed",
    )
    parser.add_argument("--out-dir", default="reports/correlation-route")
    args = parser.parse_args()

    as_of = dt.date.fromisoformat(args.as_of)
    projects = load_projects(as_of=as_of)
    usable = projects[projects.gt_class.isin([RENEWED, SCHEDULED])].copy()

    start = (
        gpd.GeoSeries.from_xy([args.start_lon], [args.start_lat], crs="EPSG:4326")
        .to_crs(METRIC_CRS)
        .iloc[0]
    )
    start_xy = (start.x, start.y)

    radius_m = args.radius_km * 1000
    near_start = usable[usable.geometry.centroid.distance(start) <= radius_m * 2.5]
    if near_start.empty:
        print("No usable blocks near the start point; widen --radius-km.")
        return 1

    center = _densest_center(near_start, radius_m)
    centroids = near_start.geometry.centroid
    distance_to_center = (
        (centroids.x - center[0]) ** 2 + (centroids.y - center[1]) ** 2
    ) ** 0.5
    near_start = near_start.assign(_d=distance_to_center)

    selected = gpd.GeoDataFrame(
        near_start.sort_values("_d")
        .groupby("gt_class", group_keys=False)
        .head(args.per_class),
        crs=near_start.crs,
    )

    midpoints = [(g.centroid.x, g.centroid.y) for g in selected.geometry]
    order = _greedy_tour(midpoints, start_xy)
    selected = selected.iloc[order].reset_index(drop=True)
    ordered_points = [(g.centroid.x, g.centroid.y) for g in selected.geometry]

    straight = _tour_length_m(ordered_points, start_xy)
    estimate_km = straight * DETOUR_FACTOR / 1000
    block_km = selected.length_m.sum() / 1000

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_gpx(selected, out_dir / "route.gpx")
    write_map(selected, (args.start_lat, args.start_lon), out_dir / "route.html")
    columns = [
        "gt_class",
        "street",
        "from_street",
        "to_street",
        "source",
        "window_start",
        "window_end",
        "length_m",
    ]
    selected[columns].to_csv(out_dir / "route.csv", index=False)

    counts = selected.gt_class.value_counts()
    print(f"drive date        : {as_of}")
    print(f"blocks selected   : {len(selected)}")
    print(f"  RENEWED         : {counts.get(RENEWED, 0)}")
    print(f"  SCHEDULED       : {counts.get(SCHEDULED, 0)}")
    print(f"block length      : {block_km:.1f} km of target road")
    print(
        f"est. drive        : {estimate_km:.1f} km "
        f"(straight-line tour x {DETOUR_FACTOR})"
    )
    print(f"outputs           : {out_dir}/route.gpx, route.html, route.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
