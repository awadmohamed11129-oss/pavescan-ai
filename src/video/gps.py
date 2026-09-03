"""LIGOGPSINFO GPS track extraction from DELLFY M95 dashcam .TS clips.

Cipher inference ported from exiftool's LigoGPS.pm (v1.06), record layout
adapted to the M95 firmware (single-digit month, digit field-prefix before
latitude, unrolled hours, H: longitude field). Validated 241/241 records
across 4 sample clips (2026-08-16 dashcam validation).

M95 firmware quirks this module normalizes:
- speed is stored in knots despite the "km/h" label -> converted to km/h
- longitude is zeroed in every record -> reported as None (real longitude
  lives in the burned-in OSD strip; see src.video.osd)
- hours can exceed 23 (unrolled) -> wrapped to a 24 h clock
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

KNOTS_TO_KMH = 1.852
# OSD-read latitude must agree with the LIGO record this closely for the
# strip's longitude to be trusted.
LAT_AGREE_DEG = 0.001
# An OSD longitude jumping more than this (~80 m) plus the motion
# allowance against BOTH neighboring readings is a misread digit, not
# motion (~0.0005 deg/s covers highway speed at Toronto's latitude).
LON_SPIKE_DEG = 0.001
LON_MOTION_DEG_PER_S = 0.0005


@dataclass
class GpsFix:
    t: float  # seconds from clip start (1 Hz record index)
    lat: float
    lon: float | None  # None when the firmware zeroes it
    speed_kmh: float
    clock: str  # camera wall clock "HH:MM:SS" (hours-off from local; internal use only)
    lon_source: str = "none"  # "osd" | "interp" | "none"


def _dump_data_stream(ts_path: Path) -> bytes:
    """Dump the MPEG-TS data stream that carries LIGOGPSINFO records."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type",
            "-of",
            "csv=p=0",
            str(ts_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data_idx = [
        line.split(",")[0]
        for line in probe.stdout.splitlines()
        if line.endswith("data")
    ]
    for idx in data_idx:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "s.bin"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(ts_path),
                    "-map",
                    f"0:{idx}",
                    "-c",
                    "copy",
                    "-f",
                    "data",
                    str(out),
                ],
                capture_output=True,
                check=False,
            )
            blob = out.read_bytes() if out.exists() else b""
        if b"LIGOGPSINFO" in blob:
            return blob
    return b""


def _split_records(blob: bytes) -> list[bytes]:
    recs = []
    for chunk in blob.split(b"LIGOGPSINFO")[1:]:
        p = chunk.find(b"####")
        if p >= 0:
            recs.append(chunk[p:].rstrip(b"\x00"))
    return recs


# date: YYYY/M(M)/DD, time: HH:MM:SS with matching cipher-colons; enciphered
# chars live in 0x30-0x5f. Final capture = ones digit of seconds.
_HDR = re.compile(
    rb"^####.{4}([0-_])[0-_]{3}/[0-_]{1,2}/[0-_]{2} ..([0-_])..([0-_]).([0-_]) ",
    re.DOTALL,
)


def _infer_cipher(records: list[bytes]) -> dict[bytes, str]:
    """Digit substitution from the advancing ones-digit of seconds,
    anchored by the millennium digit '2'."""
    nxt: dict[bytes, list[bytes]] = {}
    prev = None
    millennium = colon = None
    for rec in records:
        m = _HDR.match(rec)
        if not m or m.group(2) != m.group(3):
            continue
        millennium, colon = m.group(1), m.group(2)
        ch = m.group(4)
        if prev is not None and prev != ch and ch not in nxt.setdefault(prev, []):
            nxt[prev].append(ch)
        prev = ch
    if len(nxt) < 10:
        raise ValueError(
            f"only {len(nxt)} distinct seconds-digit transitions; need more records"
        )

    def walk(ch, order, did):
        while ch in nxt:
            if len(order) < 10:
                if ch in did:
                    break
            else:
                return len(order) == 10 and ch == order[0]
            order.append(ch)
            did = {**did, ch: 1}
            if len(nxt[ch]) == 1:
                ch = nxt[ch][0]
                continue
            n = len(order)
            for c2 in nxt[ch]:
                if walk(c2, order, did):
                    return True
                del order[n:]
            break
        return False

    order: list[bytes] = []
    if not walk(prev, order, {}):
        raise ValueError("could not order cipher digits")
    two = order.index(millennium)
    table = {colon[0]: ":"}
    for i in range(10):
        table[order[(i + two - 2) % 10][0]] = chr(i + 0x30)
    return table


def _decipher(rec: bytes, table: dict) -> str:
    return "".join(table.get(b, "¿") if 0x30 <= b <= 0x5F else chr(b) for b in rec[8:])


# e.g. "2026/8/15 25:16:12 7:4345.960938 H:0.000000 0 km/h x:-0.02 ... M:168"
_PARSE = re.compile(
    r"^(\d{4})/(\d{1,2})/(\d{1,2}) (\d{1,2}):(\d{1,2}):(\d{1,2}) "
    r"(.):(-?[.\d]+) (.):(-?[.\d]+) ([.\d]+) km/h"
)


def _nmea(v: float) -> float:
    deg = int(v / 100)
    return deg + (v - deg * 100) / 60


def parse_record_text(txt: str, index: int) -> GpsFix | None:
    """Parse one deciphered record into a GpsFix, or None if unparseable."""
    m = _PARSE.match(txt)
    if not m:
        return None
    hh, mm, ss = (int(x) for x in m.groups()[3:6])
    if hh >= 24:
        hh -= 24
    v1, v2 = float(m.group(8)), float(m.group(10))
    lat = _nmea(v1) if v1 >= 100 else v1
    lon = None if v2 == 0.0 else (_nmea(v2) if v2 >= 100 else v2)
    return GpsFix(
        t=float(index),
        lat=lat,
        lon=lon,
        speed_kmh=float(m.group(11)) * KNOTS_TO_KMH,
        clock=f"{hh:02d}:{mm:02d}:{ss:02d}",
    )


def extract_ligo_track(clip_path: Path | str) -> list[GpsFix]:
    """Extract the 1 Hz GPS track from a clip. Unparseable records are skipped,
    so fix.t (record index) stays aligned with media seconds."""
    blob = _dump_data_stream(Path(clip_path))
    recs = _split_records(blob)
    if not recs:
        return []
    table = _infer_cipher(recs)
    fixes = []
    for i, rec in enumerate(recs):
        fix = parse_record_text(_decipher(rec, table), i)
        if fix is not None:
            fixes.append(fix)
    return fixes


def merge_osd_longitude(track: list[GpsFix], readings: dict[int, dict]) -> None:
    """Fill track longitudes from per-second OSD readings, in place.

    A reading is trusted only when its latitude agrees with the LIGO record
    (catches misreads and misalignment) and its longitude doesn't spike away
    from neighboring readings (catches misread longitude digits, which the
    latitude gate can't see). Untrusted/missing seconds get linear
    interpolation between trusted neighbors (nearest at the edges).
    """
    candidates: dict[int, float] = {}
    for i, fix in enumerate(track):
        r = readings.get(int(fix.t))
        if (
            r
            and r["ok"]
            and r["lon"] is not None
            and abs(r["lat"] - fix.lat) <= LAT_AGREE_DEG
        ):
            candidates[i] = r["lon"]

    def is_spike(i: int, j: int) -> bool:
        return abs(candidates[i] - candidates[j]) > (
            LON_SPIKE_DEG + LON_MOTION_DEG_PER_S * abs(i - j)
        )

    idxs = sorted(candidates)
    known: dict[int, float] = {}
    for pos, i in enumerate(idxs):
        neighbors = [
            idxs[p] for p in (pos - 1, pos + 1) if 0 <= p < len(idxs) and p != pos
        ]
        if neighbors and all(is_spike(i, j) for j in neighbors):
            continue  # deviates from every neighbor it has -> misread digit
        known[i] = candidates[i]
    for i, lon in known.items():
        track[i].lon = lon
        track[i].lon_source = "osd"
    if not known:
        return
    idxs = sorted(known)
    for i, fix in enumerate(track):
        if fix.lon_source == "osd":
            continue
        lo = max((j for j in idxs if j < i), default=None)
        hi = min((j for j in idxs if j > i), default=None)
        if lo is None:
            fix.lon = known[hi]
        elif hi is None:
            fix.lon = known[lo]
        else:
            fix.lon = known[lo] + (i - lo) / (hi - lo) * (known[hi] - known[lo])
        fix.lon_source = "interp"


def build_track(clip_path: Path | str, osd_dir: Path | str) -> list[GpsFix]:
    """Full track for a clip: LIGO lat/speed + OSD longitude (strips are
    extracted into osd_dir). The pluggable seam for future sources — an
    SD-card original with complete embedded GPS would skip the OSD step."""
    import cv2

    from src.video.osd import read_osd_strip
    from src.video.sampling import extract_osd_strips

    fixes = extract_ligo_track(clip_path)
    if not fixes:
        return fixes
    osd_dir = Path(osd_dir)
    extract_osd_strips(clip_path, osd_dir)
    readings = {}
    for f in osd_dir.glob("[0-9][0-9][0-9].jpg"):
        img = cv2.imread(str(f))
        if img is not None:
            readings[int(f.stem)] = read_osd_strip(img)
    merge_osd_longitude(fixes, readings)
    return fixes
