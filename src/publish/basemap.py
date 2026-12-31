"""A small OpenStreetMap basemap that ships with the drive.

The page draws its own map from this one file instead of calling a tile
service, so there is no key to expire, no bill, and nothing to wait for on a
phone. Main roads cover the whole drive for the zoomed-out view; every street
and building is kept only close to the road that was driven.

Data (c) OpenStreetMap contributors, ODbL. The page credits it.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from shapely.geometry import LineString, Point, Polygon, box, mapping
from shapely.ops import polygonize, unary_union

CACHE = Path(__file__).resolve().parents[2] / "data" / "publish_cache"
# Free public servers that all hold the same map; any of them may be busy.
SERVERS = (
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)
ROUNDS = 4
NEAR_M = 330
PAD_DEG = 0.02
_RANK = {
    "motorway": 3,
    "trunk": 3,
    "motorway_link": 2,
    "primary": 2,
    "secondary": 2,
    "tertiary": 1,
}
_STREETS = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|service"
_DEFAULT_HEIGHT_M = 7.0


def _ask(query: str) -> list[dict]:
    """Elements for one Overpass query, from the cache when it was asked before."""
    query = f"[out:json][timeout:60];{query}out geom qt;"
    CACHE.mkdir(parents=True, exist_ok=True)
    kept = CACHE / f"{hashlib.sha256(query.encode()).hexdigest()[:24]}.json"
    if kept.exists():
        return json.loads(kept.read_text(encoding="utf-8"))["elements"]
    problem: Exception | None = None
    for turn in range(ROUNDS):
        for server in SERVERS:
            ask = Request(
                server,
                data=urlencode({"data": query}).encode(),
                headers={"User-Agent": "drive-map-builder/1.0"},
            )
            try:
                with urlopen(ask, timeout=70) as reply:
                    body = reply.read().decode("utf-8")
                answer = json.loads(body)
            except (URLError, TimeoutError, ValueError) as e:
                problem = e
                continue
            if "remark" in answer:  # it gave up halfway and sent what it had
                problem = RuntimeError(answer["remark"])
                continue
            kept.write_text(body, encoding="utf-8")
            return answer["elements"]
        time.sleep(5 * (turn + 1))
    raise RuntimeError(f"no map server answered: {problem}")


def _points(element: dict) -> list[tuple[float, float]]:
    return [(p["lon"], p["lat"]) for p in element.get("geometry") or [] if p]


def _polygons(elements: list[dict]) -> list[Polygon]:
    """Closed ways, and the outer rings of multipolygons."""
    out = []
    for e in elements:
        if e["type"] == "relation":
            rings = [
                LineString(_points(m))
                for m in e["members"]
                if m.get("role") == "outer" and len(_points(m)) > 1
            ]
            out += polygonize(unary_union(rings)) if rings else []
        elif len(pts := _points(e)) > 3:
            out.append(Polygon(pts))
    return [p if p.is_valid else p.buffer(0) for p in out]


def _round(coords, nd=5):
    if isinstance(coords[0], (int, float)):
        return [round(coords[0], nd), round(coords[1], nd)]
    return [_round(c, nd) for c in coords]


def _feature(geom, props: dict) -> dict:
    g = mapping(geom)
    return {
        "type": "Feature",
        "properties": props,
        "geometry": {"type": g["type"], "coordinates": _round(g["coordinates"])},
    }


def _height(tags: dict) -> float:
    for key, per in (("height", 1.0), ("building:levels", 3.2)):
        try:
            value = float(tags.get(key, "").split()[0]) * per
        except (ValueError, IndexError):
            continue
        if 0 < value < 600:
            return round(value, 1)
    return _DEFAULT_HEIGHT_M


def _roads(elements: list[dict], simplify: float) -> list[dict]:
    out = []
    for e in elements:
        tags, pts = e.get("tags", {}), _points(e)
        # Driveways and parking aisles are clutter.
        if len(pts) < 2 or "service" in tags:
            continue
        props = {"r": _RANK.get(tags["highway"], 0)}
        if tags.get("name"):
            props["n"] = tags["name"]
        out.append(_feature(LineString(pts).simplify(simplify), props))
    return out


def _areas(elements: list[dict], clip, min_area: float) -> list[dict]:
    shapes = [p for p in _polygons(elements) if p.area >= min_area]
    merged = unary_union(shapes).intersection(clip).simplify(5e-5)
    parts = getattr(merged, "geoms", [merged])
    return [_feature(p, {}) for p in parts if p.geom_type == "Polygon" and p.area]


def streets_at(
    layers: dict, lat: float, lon: float, road: str | None, reach_m: float = 90.0
) -> tuple[str | None, str | None]:
    """(road, nearest side street), so a spot reads like an address."""
    here = Point(0, 0)
    squeeze = math.cos(math.radians(lat))
    close: dict[str, float] = {}
    for f in layers["streets"]["features"]:
        name = f["properties"].get("n")
        if not name:
            continue
        line = [
            ((x - lon) * squeeze * 111_195, (y - lat) * 111_195)
            for x, y in f["geometry"]["coordinates"]
        ]
        away = LineString(line).distance(here)
        if away <= reach_m:
            close[name] = min(away, close.get(name, away))
    names = sorted(close, key=close.__getitem__)
    road = road or (names[0] if names else None)
    return road, next((n for n in names if n != road), None)


def build_basemap(runs: list[list[tuple[float, float]]]) -> dict:
    """GeoJSON layers around the driven runs, each a list of (lat, lon)."""
    lats = [p[0] for r in runs for p in r]
    lons = [p[1] for r in runs for p in r]
    south, west = min(lats) - PAD_DEG, min(lons) - PAD_DEG
    north, east = max(lats) + PAD_DEG, max(lons) + PAD_DEG
    clip = box(west, south, east, north)
    wide = f"({south:.4f},{west:.4f},{north:.4f},{east:.4f})"

    main = _ask(
        f'way["highway"~"^(motorway|trunk|primary|secondary|motorway_link)$"]{wide};'
    )
    land = _ask(
        f'(wr["leisure"~"^(park|golf_course)$"]{wide};'
        f'wr["landuse"~"^(cemetery|forest)$"]{wide};wr["natural"="water"]{wide};);'
    )
    near = {}
    for run in runs:
        # A point every ~50 m is plenty for a 330 m reach.
        path = ",".join(f"{lat:.5f},{lon:.5f}" for lat, lon in [*run[::10], run[-1]])
        around = f"(around:{NEAR_M},{path})"
        for e in _ask(
            f'(way["highway"~"^({_STREETS})$"]{around};way["building"]{around};);'
        ):
            near[e["id"]] = e
    streets = [e for e in near.values() if "highway" in e.get("tags", {})]
    buildings = [e for e in near.values() if "building" in e.get("tags", {})]
    water = [e for e in land if e.get("tags", {}).get("natural") == "water"]
    green = [e for e in land if e.get("tags", {}).get("natural") != "water"]
    layers = {
        "main": _roads(main, 1e-4),
        "streets": _roads(streets, 2e-5),
        "buildings": [
            _feature(shape.simplify(1e-5), {"h": _height(e["tags"])})
            for e in buildings
            for shape in _polygons([e])
        ],
        "green": _areas(green, clip, 2e-6),
        "water": _areas(water, clip, 2e-7),
    }
    return {
        name: {"type": "FeatureCollection", "features": features}
        for name, features in layers.items()
    }
