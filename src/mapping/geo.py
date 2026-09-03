"""GPS extraction and geo-mapping utilities for PaveScan AI.

Handles:
- Extracting GPS coordinates from image EXIF data
- Building marker and heatmap data for the Map page

A photo with no GPS gets no position. Until B-Phase 7 it got an invented one:
`generate_demo_coordinates` walked a synthetic path across the University of
Toronto campus so that the map would always have something to draw, and
`build_marker_data` then added an unseeded Gaussian jitter on top so co-located
pins would not overlap. Between them, a report could show a defect at a street
corner in Toronto that the uploader had never been to, to six decimal places,
with the coordinates moving on every rerun. Nothing labelled the number as
fictional once it reached the PDF's Latitude/Longitude columns.

So there is no fallback any more. `lat`/`lon` stay None, the map draws no
marker (`app/map_build.py` already filters unplaceable markers), and the PDF
prints "no location". A missing position is a fact about the photo and reads
as one.
"""

import io

from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

SEVERITY_COLORS = {
    "low": "#00C853",
    "medium": "#FFD600",
    "high": "#FF1744",
}

PRIORITY_COLORS = {
    "critical": "#FF1744",
    "urgent": "#FF9100",
    "monitor": "#FFC400",
    "routine": "#00C853",
}


def _dms_to_decimal(dms: tuple, ref: str) -> float:
    """Convert GPS coordinates from degrees/minutes/seconds to decimal degrees.

    Args:
        dms: Tuple of (degrees, minutes, seconds) as IFDRational values.
        ref: Reference direction ('N', 'S', 'E', 'W').
    """
    degrees = float(dms[0])
    minutes = float(dms[1])
    seconds = float(dms[2])

    decimal = degrees + minutes / 60.0 + seconds / 3600.0

    if ref in ("S", "W"):
        decimal = -decimal

    return decimal


def extract_gps_from_bytes(file_bytes: bytes) -> tuple[float, float] | None:
    """Extract GPS latitude/longitude from image EXIF data.

    Args:
        file_bytes: Raw bytes of the image file.

    Returns:
        (latitude, longitude) as decimal degrees, or None if no GPS data found.
    """
    try:
        img = Image.open(io.BytesIO(file_bytes))
        exif_data = img._getexif()

        if not exif_data:
            return None

        gps_info = {}
        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, tag_id)
            if tag_name == "GPSInfo":
                for gps_tag_id, gps_value in value.items():
                    gps_tag_name = GPSTAGS.get(gps_tag_id, gps_tag_id)
                    gps_info[gps_tag_name] = gps_value
                break

        if not gps_info:
            return None

        if "GPSLatitude" not in gps_info or "GPSLongitude" not in gps_info:
            return None

        lat = _dms_to_decimal(
            gps_info["GPSLatitude"],
            gps_info.get("GPSLatitudeRef", "N"),
        )
        lon = _dms_to_decimal(
            gps_info["GPSLongitude"],
            gps_info.get("GPSLongitudeRef", "W"),
        )

        return (lat, lon)

    except Exception:
        return None


def assign_coordinates_to_results(
    detection_results: list[dict],
    uploaded_files: list,
    coord_overrides: dict[str, tuple[float, float]] | None = None,
) -> tuple[list[dict], bool]:
    """Assign GPS coordinates to detection results.

    Tries to extract GPS from each uploaded image's EXIF data. An image with
    none keeps `lat`/`lon` of None -- there is no fallback and no invention.

    Args:
        detection_results: List of {"filename": str, "result": {...}} from detection page.
        uploaded_files: List of uploaded file objects (with .read() and .name).
        coord_overrides: Optional filename -> (lat, lon) map that wins over EXIF.
            Used by the video-scan path (scan_coords); photo path passes None.

    Returns:
        Tuple of (geo_results, no_location):
        - geo_results: List of {"filename", "result", "lat", "lon"} dicts,
          where lat/lon are None for anything with no known position.
        - no_location: True when not one image had a position. The caller uses
          it to say so on the page; it used to mean "demo coordinates were
          substituted", which is the behaviour B-Phase 7 removed.
    """
    geo_results = []
    has_real_gps = False

    # Build a lookup of filename -> file bytes
    file_bytes_map = {}
    for f in uploaded_files:
        try:
            f.seek(0)
            file_bytes_map[f.name] = f.read()
            f.seek(0)
        except Exception:
            pass

    # Try GPS extraction for each result
    for item in detection_results:
        filename = item["filename"]
        coords = None

        if coord_overrides and filename in coord_overrides:
            coords = coord_overrides[filename]
        elif filename in file_bytes_map:
            coords = extract_gps_from_bytes(file_bytes_map[filename])

        if coords:
            has_real_gps = True
            geo_results.append(
                {
                    "filename": filename,
                    "result": item["result"],
                    "lat": coords[0],
                    "lon": coords[1],
                }
            )
        else:
            # No EXIF fix and no override: this photo has no position, and that
            # is what gets recorded. The map skips it, the PDF says so.
            geo_results.append(
                {
                    "filename": filename,
                    "result": item["result"],
                    "lat": None,
                    "lon": None,
                }
            )

    return geo_results, not has_real_gps


def build_marker_data(geo_results: list[dict]) -> list[dict]:
    """Flatten geo results into individual marker records for the map.

    Each detection in each image becomes one marker.

    Returns:
        List of dicts with keys: lat, lon, class_name, confidence, severity, filename, area_pixels.
    """
    markers = []

    for item in geo_results:
        lat = item["lat"]
        lon = item["lon"]
        filename = item["filename"]
        detections = item["result"]["detections"]

        if not detections:
            # Still place a marker for images with no detections
            markers.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "class_name": "No defects",
                    "confidence": 0.0,
                    "severity": "low",
                    "filename": filename,
                    "area_pixels": 0,
                }
            )
        else:
            for det in detections:
                # No jitter. Every defect found in one photo shares that
                # photo's position, because that is all that is known about
                # where they are. The offset this used to add was unseeded, so
                # a defect moved by a few metres on every rerun, and it made
                # co-located pins look like separately located ones.
                markers.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "class_name": det["class_name"],
                        "confidence": det["confidence"],
                        "severity": det.get("severity", "low"),
                        "filename": filename,
                        "area_pixels": det.get("area_pixels", 0),
                        "safety_priority": det.get("safety_priority", "routine"),
                        "recommended_action": det.get("recommended_action", ""),
                        "severity_score": det.get("severity_score", 0.0),
                        "width_pixels": det.get("width_pixels", 0.0),
                    }
                )

    return markers


def compute_heatmap_data(markers: list[dict]) -> list[list[float]]:
    """Convert marker data into [lat, lon, weight] triples for Folium HeatMap.

    Weight is based on confidence score — higher confidence = hotter spot.
    """
    return [
        [m["lat"], m["lon"], m["confidence"]] for m in markers if m["confidence"] > 0
    ]
