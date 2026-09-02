"""Match scan frames to OpenStreetMap streets, and cut segments by street.

A report that says "1200-1300 m" is chainage from wherever the drive happened
to start. A city cannot act on that; it acts on "Neilson Rd, from Ellesmere to
Sheppard". This module turns the frame track into street names, and then into
street-bounded segments carrying the same PCI the Report already computes.

Three things are load-bearing here:

**osmnx is imported lazily, inside functions.** It is a real runtime dependency
but the app boot, the demo path and the photo-upload path must never pay for
it -- the same rule src/detection/model.py follows for ultralytics.
tests/test_mapping_imports.py pins it.

**Everything fails open.** osmnx missing, Overpass down, an empty graph, a
corrupt cache file: every one of those comes back as "no street data" rather
than an exception. `match_frames` returns matches with `name=None` and
`segments_by_street` returns `[]`, which the caller reads as "keep today's
chainage labels". Street naming is a nicety; it must never be able to take the
Report page down.

**The PCI is not recomputed.** A street run scores through `span_pci` against
the same fixed sample-unit grid `segment_pci` uses, so cutting the route by
street instead of by 100 m cannot move the network average.

One graph is fetched per contiguous driven run, not per scan. The demo scan's
seven clips span 12 km of city for 3.6 km of driving, so a single bounding box
would ask Overpass for two orders of magnitude more road than the drive
touches.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.reporting.pci import (
    DEFAULT_FRAME_SPACING_M,
    DEFAULT_LANE_WIDTH_M,
    PCI_RATINGS_D6433,
    TARGET_SAMPLE_UNIT_M,
    effective_route_len,
    rating_for,
)
from src.reporting.segments import (
    DEFAULT_MAX_GAP_M,
    build_chainage,
    defect_chainage,
    run_of_frame,
    score_sample_units,
    span_pci,
    split_runs,
)

if TYPE_CHECKING:
    from networkx import MultiDiGraph

log = logging.getLogger(__name__)

# Anchored to the repo, not to the caller's working directory. The six demo
# graphs are committed, and a cwd-relative default found them only because
# everything local runs from the repo root. On the VPS the service starts
# wherever systemd left it: the cache was invisible, Overpass was queried for
# ~94 s, and the deploy's smoke test reported no streets.
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "osm_cache"

# Only drivable public road. Footpaths and driveways would win the nearest-edge
# search on a residential street and name the segment after a laneway.
NETWORK_TYPE = "drive"

# Room around a run's extent so a street the drive only clips still comes back
# whole, and so a slightly-off GPS fix near the edge still has road to match.
DEFAULT_BBOX_PAD_M = 150.0

# Past this the nearest road is not plausibly the road being driven, so the
# frame is left unmatched rather than snapped onto a wrong street.
DEFAULT_MAX_SNAP_M = 25.0

# A street the drive is only on for a few metres is almost always one frame
# catching the cross street at an intersection. The scan carries no heading
# (the dashcam's GPS stream has none, and a bearing from 5 m fixes is noise),
# so run length is what stands in for a direction filter.
DEFAULT_MIN_RUN_M = 30.0

# Overpass can hang. Streamlit renders synchronously, so an unbounded wait is
# an unbounded blank page.
DEFAULT_TIMEOUT_S = 60

_METRES_PER_DEG_LAT = 111_320.0


class StreetDataUnavailable(RuntimeError):
    """No street graph for this area -- fall back to chainage labels."""


@dataclass(frozen=True)
class EdgeHit:
    """One frame's nearest drivable edge."""

    name: str | None
    way_ids: tuple[int, ...]
    u: int | None
    v: int | None
    dist_m: float | None


@dataclass(frozen=True)
class StreetMatch:
    """One frame, and the street it was matched to (if any)."""

    frame: str
    lat: float | None
    lon: float | None
    name: str | None
    way_ids: tuple[int, ...]
    u: int | None
    v: int | None
    dist_m: float | None


@dataclass(frozen=True)
class StreetSegment:
    """A stretch of one named street, scored like a Report segment."""

    name: str
    from_node: int | None
    to_node: int | None
    way_ids: tuple[int, ...]
    length_m: float
    pci: int | None
    pci_exact: float | None
    rating: str | None
    color: str | None
    n_defects: int
    start_m: float
    end_m: float
    frames: tuple[str, ...]


# --------------------------------------------------------------------------
# Pure geometry
# --------------------------------------------------------------------------


def run_bbox(
    coords: Mapping[str, tuple[float | None, float | None]],
    frames: Sequence[str],
    pad_m: float = DEFAULT_BBOX_PAD_M,
) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) in degrees, padded by `pad_m`.

    That tuple order is what osmnx 2.x's `graph_from_bbox` takes; getting it
    wrong fetches a different part of the planet without complaining.
    """
    lats = [lat for f in frames for lat, lon in [coords[f]] if lat is not None]
    lons = [lon for f in frames for lat, lon in [coords[f]] if lon is not None]
    if not lats or not lons:
        raise StreetDataUnavailable("run has no located frames")

    pad_lat = pad_m / _METRES_PER_DEG_LAT
    # A degree of longitude shrinks with latitude; at 43.75 N it is ~80 km, so
    # the naive constant would under-pad east-west by a fifth.
    scale = math.cos(math.radians(sum(lats) / len(lats)))
    pad_lon = pad_m / (_METRES_PER_DEG_LAT * max(scale, 1e-6))

    return (
        min(lons) - pad_lon,
        min(lats) - pad_lat,
        max(lons) + pad_lon,
        max(lats) + pad_lat,
    )


def bbox_key(
    bbox: tuple[float, float, float, float], network_type: str = NETWORK_TYPE
) -> str:
    """Stable cache filename stem for a bbox.

    Rounded to ~1 m before hashing so that two runs over the same stretch of
    road on different days share one cached graph instead of re-querying
    Overpass for a bounding box that differs in the eighth decimal.
    """
    rounded = ",".join(f"{v:.5f}" for v in bbox)
    digest = hashlib.sha256(f"{rounded}|{network_type}".encode()).hexdigest()
    return digest[:16]


# --------------------------------------------------------------------------
# Graph acquisition -- the only three functions that touch osmnx or the network
# --------------------------------------------------------------------------


def _fetch_graph(bbox: tuple[float, float, float, float]) -> MultiDiGraph:
    """Drivable road network for a bbox, from Overpass."""
    # Lazily imported: importing osmnx at module scope would put it on the
    # app's boot path, which tests/test_mapping_imports.py forbids.
    import osmnx as ox

    ox.settings.requests_timeout = DEFAULT_TIMEOUT_S
    # We keep our own graphml cache, so osmnx's raw-response cache would just
    # be a second copy of the same bytes.
    ox.settings.use_cache = False
    return ox.graph.graph_from_bbox(
        bbox,
        network_type=NETWORK_TYPE,
        simplify=True,
        # Keep streets that only clip the box, and keep components that are
        # disconnected inside it -- we are naming roads, not routing over them.
        truncate_by_edge=True,
        retain_all=True,
    )


def _read_graph(path: Path) -> MultiDiGraph:
    import osmnx as ox

    return ox.io.load_graphml(path)


def _write_graph(graph: MultiDiGraph, path: Path) -> None:
    import osmnx as ox

    ox.io.save_graphml(graph, filepath=path)


def _load_graph(
    bbox: tuple[float, float, float, float],
    cache_dir: Path | str,
    allow_network: bool,
) -> MultiDiGraph:
    """Cached graph for a bbox; one Overpass round trip per bbox, ever."""
    path = Path(cache_dir) / f"{bbox_key(bbox)}.graphml"
    if path.exists():
        return _read_graph(path)
    if not allow_network:
        raise StreetDataUnavailable(f"no cached graph for {bbox} and network is off")

    graph = _fetch_graph(bbox)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_graph(graph, path)
    return graph


def _as_way_ids(osmid: Any) -> tuple[int, ...]:
    """Edge `osmid` is an int, or a list once simplify() merges ways."""
    if osmid is None:
        return ()
    values = osmid if isinstance(osmid, (list, tuple, set)) else [osmid]
    out = []
    for v in values:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return tuple(out)


def _as_name(name: Any) -> str | None:
    """Edge `name` is a string, a list where ways merged, or absent."""
    if isinstance(name, (list, tuple)):
        name = next((n for n in name if n), None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


def _match_run(
    graph: MultiDiGraph,
    lats: Sequence[float],
    lons: Sequence[float],
    max_snap_m: float,
) -> list[EdgeHit | None]:
    """Nearest drivable edge per point, or None past `max_snap_m`."""
    import osmnx as ox
    from shapely.geometry import MultiPoint

    if not lats:
        return []

    # Project both graph and points into the local UTM zone first. On an
    # unprojected graph the nearest-edge search minimises degrees, which is
    # not a distance, and `max_snap_m` would mean nothing.
    projected = ox.projection.project_graph(graph)
    points, _ = ox.projection.project_geometry(
        MultiPoint([(lon, lat) for lat, lon in zip(lats, lons)]),
        crs="EPSG:4326",
        to_crs=projected.graph["crs"],
    )
    xs = [p.x for p in points.geoms]
    ys = [p.y for p in points.geoms]

    # Returns numpy arrays of (u, v, key) triples and distances, one row per
    # point, for a single point as much as for a thousand.
    edges, dists = ox.distance.nearest_edges(projected, xs, ys, return_dist=True)

    hits: list[EdgeHit | None] = []
    for (u, v, key), dist in zip(edges, dists):
        if dist is None or dist > max_snap_m:
            hits.append(None)
            continue
        attrs = projected.edges[u, v, key]
        hits.append(
            EdgeHit(
                name=_as_name(attrs.get("name")),
                way_ids=_as_way_ids(attrs.get("osmid")),
                # numpy integers otherwise, which leak into any later export.
                u=int(u),
                v=int(v),
                dist_m=float(dist),
            )
        )
    return hits


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def match_frames(
    coords: Mapping[str, tuple[float | None, float | None]],
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    allow_network: bool = True,
    max_snap_m: float = DEFAULT_MAX_SNAP_M,
    max_gap_m: float = DEFAULT_MAX_GAP_M,
) -> list[StreetMatch]:
    """Match every frame in `coords` to an OSM street.

    `coords` is the app's own `{frame_file: (lat, lon)}` in route order -- the
    same shape `src/reporting/segments.py` consumes.

    Always returns one StreetMatch per frame, in the input order. A frame that
    could not be matched -- no fix, no street graph, nothing within
    `max_snap_m` -- comes back with `name=None`. Never raises.
    """
    hits: dict[str, EdgeHit | None] = {}

    for frames in split_runs(coords, max_gap_m):
        try:
            graph = _load_graph(run_bbox(coords, frames), cache_dir, allow_network)
            run_hits = _match_run(
                graph,
                [coords[f][0] for f in frames],
                [coords[f][1] for f in frames],
                max_snap_m,
            )
        except Exception as exc:  # noqa: BLE001 — any matching failure must fail open
            log.debug("street matching unavailable for a run: %s", exc)
            run_hits = [None] * len(frames)
        hits.update(zip(frames, run_hits))

    return [
        StreetMatch(
            frame=file,
            lat=lat,
            lon=lon,
            name=hit.name if hit else None,
            way_ids=hit.way_ids if hit else (),
            u=hit.u if hit else None,
            v=hit.v if hit else None,
            dist_m=hit.dist_m if hit else None,
        )
        for file, (lat, lon) in coords.items()
        for hit in [hits.get(file)]
    ]


def group_by_street(
    matches: Sequence[StreetMatch],
    chainage: Mapping[str, float],
    min_run_m: float = DEFAULT_MIN_RUN_M,
) -> list[tuple[str, list[StreetMatch]]]:
    """Consecutive matched frames grouped into (street name, frames) runs.

    A run is one street **in one clip**. Grouping the whole match list as a
    single sequence merges the street a clip ends on with the street the next
    clip opens on, however far apart the two are -- on the demo scan that gave
    "Sheppard Ave E 883-1909 m", one row with 891 undriven metres inside it
    under one PCI. A street the drive returns to in a later clip is therefore
    two runs, each carrying its own chainage range.

    Runs shorter than `min_run_m` are absorbed into their neighbour, which is
    what stops one frame catching the cross street at an intersection from
    cutting a block in three -- but only into a neighbour in the same clip.
    """
    clip_of = {
        frame: i
        for i, frames in enumerate(
            split_runs({m.frame: (m.lat, m.lon) for m in matches})
        )
        for frame in frames
    }

    runs: list[list] = []
    for m in matches:
        if m.name is None or m.frame not in chainage:
            continue
        clip = clip_of.get(m.frame)
        if runs and runs[-1][0] == m.name and runs[-1][2] == clip:
            runs[-1][1].append(m)
        else:
            runs.append([m.name, [m], clip])

    return [
        (name, frames)
        for name, frames, _ in _absorb_short_runs(runs, chainage, min_run_m)
    ]


def _span_of(frames: Sequence[StreetMatch], chainage: Mapping[str, float]) -> float:
    return chainage[frames[-1].frame] - chainage[frames[0].frame]


def _coalesce(runs: list[list]) -> list[list]:
    """Merge adjacent runs with the same street name in the same clip."""
    out: list[list] = []
    for name, frames, clip in runs:
        if out and out[-1][0] == name and out[-1][2] == clip:
            out[-1][1].extend(frames)
        else:
            out.append([name, list(frames), clip])
    return out


def _absorb_short_runs(
    runs: list[list], chainage: Mapping[str, float], min_run_m: float
) -> list[list]:
    while len(runs) > 1:
        for i, (_, frames, clip) in enumerate(runs):
            if _span_of(frames, chainage) >= min_run_m:
                continue
            # Absorb into the previous run where there is one, so the frames
            # stay in route order; the first run has only a successor. Either
            # way the neighbour has to be in the same clip: across a seam it is
            # somewhere else entirely, and the demo scan glued three frames of
            # Kennedy onto Lawrence over a 2.7 km jump doing exactly this. A
            # short run with no same-clip neighbour is left alone.
            if i > 0 and runs[i - 1][2] == clip:
                runs[i - 1][1].extend(frames)
            elif i + 1 < len(runs) and runs[i + 1][2] == clip:
                runs[i + 1][1][:0] = frames
            else:
                continue
            del runs[i]
            runs = _coalesce(runs)
            break
        else:
            break
    return _coalesce(runs)


def segments_by_street(
    scan: Mapping[str, Any],
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    allow_network: bool = True,
    max_snap_m: float = DEFAULT_MAX_SNAP_M,
    min_run_m: float = DEFAULT_MIN_RUN_M,
    sample_unit_m: float = TARGET_SAMPLE_UNIT_M,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
    frame_spacing_m: float = DEFAULT_FRAME_SPACING_M,
    extent_scale: float = 1.0,
) -> list[StreetSegment]:
    """Cut the driven route into street-bounded segments and score each one.

    `scan` is a mapping with `defects` (the deduped scan defects) and `coords`
    (`{frame_file: (lat, lon)}` in route order) -- the app's session shape.

    Returns `[]` when no street data is available. That is the documented
    signal to keep today's chainage labels, not an error.
    """
    coords = scan.get("coords") or {}
    defects = scan.get("defects") or []

    chainage = build_chainage(coords)
    if not chainage:
        return []

    runs = group_by_street(
        match_frames(
            coords,
            cache_dir=cache_dir,
            allow_network=allow_network,
            max_snap_m=max_snap_m,
        ),
        chainage,
        min_run_m,
    )
    if not runs:
        return []

    units = score_sample_units(
        defects,
        coords,
        target_m=sample_unit_m,
        lane_width_m=lane_width_m,
        frame_spacing_m=frame_spacing_m,
        extent_scale=extent_scale,
    )
    if not units:
        return []

    # The same interval segment_pci scores, so the two cuts of the route are
    # comparable and the length-weighted network average is unchanged.
    route_end = max(chainage.values())
    route_len = effective_route_len(route_end, frame_spacing_m)
    placed = defect_chainage(defects, coords)

    # Where each clip ends on the chainage axis. A street row runs to the next
    # street's first frame, but never past the end of its own clip: the metres
    # between two clips were not driven, and a row that swallowed them claimed
    # a PCI for road nobody looked at.
    clip_of = run_of_frame(coords)
    clip_start: dict[int, float] = {}
    clip_end: dict[int, float] = {}
    for frame, clip in clip_of.items():
        if frame in chainage:
            pos = chainage[frame]
            clip_start[clip] = min(clip_start.get(clip, pos), pos)
            clip_end[clip] = max(clip_end.get(clip, pos), pos)

    starts = [chainage[frames[0].frame] for _, frames in runs]
    clips = [clip_of.get(frames[0].frame) for _, frames in runs]

    segments: list[StreetSegment] = []
    for i, (name, frames) in enumerate(runs):
        start = starts[i]
        if i == 0 or clips[i - 1] != clips[i]:
            # The first row of a clip reaches back to where the clip began, the
            # mirror of the trailing rule. Without it the frames before a
            # clip's first match belong to no row at all, and a defect on them
            # leaves the street table without anything saying so. Rows now
            # partition every clip end to end, which makes "every placed defect
            # lands in exactly one row" true by construction rather than true
            # of the scans we happened to measure.
            start = clip_start.get(clips[i], start)
        if i + 1 < len(runs) and clips[i + 1] == clips[i]:
            end = starts[i + 1]
        else:
            end = clip_end.get(clips[i], start)
        # The last row of a clip owns the metre mark its clip ends on. Every
        # other row is half-open, so no defect is counted twice; without this
        # the defect photographed on a clip's final frame falls between two
        # rows -- the next clip's row will not take it either, because the
        # frame is not from that clip. Two of the demo scan's 377 vanished
        # exactly there, and a third sat on the end of the route itself.
        last_of_clip = end >= clip_end.get(clips[i], end)
        if end >= route_end:
            # The scorer extends a one-frame route so it still images some
            # road; whichever row reaches the end of the drive carries that
            # extension, as it always has.
            end = max(end, route_len)
        exact = span_pci(start, end, units)
        if exact is None:
            continue  # zero-length sliver; crediting it 100 would be a lie
        score = max(0, min(100, round(exact)))
        rating, color = rating_for(score, PCI_RATINGS_D6433)
        way_ids = sorted({w for m in frames for w in m.way_ids})
        segments.append(
            StreetSegment(
                name=name,
                from_node=frames[0].u,
                to_node=frames[-1].v,
                way_ids=tuple(way_ids),
                length_m=max(end - start, 0.0),
                pci=score,
                pci_exact=exact,
                rating=rating,
                color=color,
                n_defects=sum(
                    1
                    for pos, frame, _ in placed
                    if clip_of.get(frame) == clips[i]
                    and start <= pos
                    and (pos < end or (last_of_clip and pos <= end))
                ),
                start_m=start,
                end_m=end,
                frames=tuple(m.frame for m in frames),
            )
        )
    return segments


# --------------------------------------------------------------------------
# Reading a finished segment list
# --------------------------------------------------------------------------
#
# Both take segments that have already been computed, so neither touches
# osmnx, the cache or the network. They exist so that the Map page, the Report
# page and the GIS export all answer "which street is this?" the same way,
# rather than each rolling its own lookup -- the drift `src/reporting/counts.py`
# was written to stop.


def street_by_frame(segments: Sequence[StreetSegment]) -> dict[str, str]:
    """`{frame_file: street name}` over every frame the segments claim.

    Frames on unmatched stretches are simply absent, so a caller looks a name
    up with `.get()` and shows nothing when there is none.
    """
    return {frame: s.name for s in segments for frame in s.frames}


def label_for_span(
    segments: Sequence[StreetSegment], start_m: float, end_m: float
) -> str | None:
    """The street covering the most of `[start_m, end_m)`, or None.

    Max overlap rather than the span's midpoint: a 100 m reporting segment can
    straddle an intersection, and its midpoint can land on the street it barely
    enters. Ties go to the earlier segment, which is route order.

    Abutting is not overlapping -- a span starting exactly where a street ends
    scores zero against it, so a zero-width touch cannot name a segment.
    """
    best_name: str | None = None
    best_overlap = 0.0
    for s in segments:
        overlap = min(end_m, s.end_m) - max(start_m, s.start_m)
        if overlap > best_overlap:
            best_name, best_overlap = s.name, overlap
    return best_name
