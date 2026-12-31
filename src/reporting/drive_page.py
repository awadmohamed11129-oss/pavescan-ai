"""One phone-friendly page for one drive: the map, then what to look at first."""

from __future__ import annotations

import html
import shutil
from pathlib import Path

import folium

TOP_N = 20
_RANK = {"critical": 0, "urgent": 1, "monitor": 2, "routine": 3}
_COLOR = {
    "critical": "#ff4d4d",
    "urgent": "#ff8a3d",
    "monitor": "#ffd166",
    "routine": "#8b959d",
}
_NAME = {
    "Pothole": "Possible pothole",
    "Alligator_Crack": "Broken patch",
    "Transverse_Crack": "Crack across the road",
    "Longitudinal_Crack": "Crack along the road",
}
_MOTION = {"felt": "Seen and felt", "avoided": "Seen, driver swerved"}
_STYLE = (
    "*{box-sizing:border-box}body{margin:0;background:#14171a;color:#f3f4f5;"
    "font:18px/1.45 system-ui,sans-serif}main{max-width:720px;margin:auto;"
    "padding:20px 16px 60px}h1{font-size:32px;line-height:1.15;margin:4px 0 14px}"
    "h2{font-size:24px;margin:34px 0 8px}iframe{width:100%;height:60vh;border:0;"
    "border-radius:16px}img{width:100%;border-radius:12px;display:block}"
    "article{background:#1f2428;border-radius:16px;padding:12px;margin:14px 0}"
    "h3{margin:10px 4px 2px;font-size:20px}p{margin:2px 4px;color:#c3c9ce}"
    ".tag{color:#37c98b;font-weight:700}a{color:#ffb27d}"
)


def _order(d: dict) -> tuple:
    """What the car backed up comes first, then by priority."""
    return ("motion" not in d, _RANK.get(d["safety_priority"], 9), -d["confidence"])


def _map(frames: list[dict], defects: list[dict], events: list[dict]) -> folium.Map:
    route = [(f["lat"], f["lon"]) for f in frames]
    m = folium.Map(tiles="OpenStreetMap")  # Carto's tiles now need an API key
    folium.PolyLine(route, color="#4a90d9", weight=5, opacity=0.6).add_to(m)
    for d in sorted(defects, key=_order, reverse=True):
        folium.CircleMarker(
            (d["lat"], d["lon"]),
            radius=9 if "motion" in d else 6,
            color="#14171a",
            weight=3 if "motion" in d else 1,
            fill=True,
            fill_color=_COLOR.get(d["safety_priority"], "#8b959d"),
            fill_opacity=0.95,
            tooltip=_NAME.get(d["class_name"], "Crack"),
        ).add_to(m)
    for e in events:
        icon = "arrow-down" if e["kind"] == "bump" else "random"
        folium.Marker(
            (e["lat"], e["lon"]),
            icon=folium.Icon(color="green", icon=icon),
            tooltip="Bump felt" if e["kind"] == "bump" else "Driver swerved",
        ).add_to(m)
    m.fit_bounds([[min(c) for c in zip(*route)], [max(c) for c in zip(*route)]])
    return m


def write_drive_page(
    out: Path,
    scan_dir: Path,
    frames: list[dict],
    defects: list[dict],
    events: list[dict],
) -> Path:
    if not frames:
        raise ValueError("the car never moved in this recording, so there is no road")
    # Utility covers are not damage; the report leaves them out as well.
    shown = sorted((d for d in defects if not d.get("manhole_suspect")), key=_order)
    _map(frames, shown, events).save(str(out / "map.html"))
    pictures = out / "pictures"
    pictures.mkdir(exist_ok=True)
    cards = []
    for d in shown[:TOP_N]:
        name = html.escape(d["best_frame"])
        shutil.copy2(scan_dir / "annotated" / d["best_frame"], pictures)
        what = _NAME.get(d["class_name"], "Crack")
        tag = f'<p class="tag">{_MOTION[d["motion"]]}</p>' if "motion" in d else ""
        cards.append(
            f'<article><img loading="lazy" src="pictures/{name}" alt="{what}">'
            f"<h3>{what}</h3>{tag}<p>{html.escape(d['safety_priority']).title()} &middot; "
            f'<a href="https://www.google.com/maps?q={d["lat"]},{d["lon"]}">map</a></p>'
            "</article>"
        )
    bumps = sum(e["kind"] == "bump" for e in events)
    km = (frames[-1]["cum_dist_m"]) / 1000
    title = f"{km:.1f} km, {len(shown)} things found"
    page = out / "index.html"
    page.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{_STYLE}</style><main><h1>{title}</h1>"
        f"<p>{bumps} bumps felt, {len(events) - bumps} swerves. These are things to "
        "check, not a certified road survey.</p>"
        '<iframe src="map.html" title="Map of the drive"></iframe>'
        f"<h2>Look here first</h2>{''.join(cards)}</main></html>",
        encoding="utf-8",
    )
    return page
