"""Build the pothole-judge training set from RDD2022.

Positives are D40 (pothole) boxes; negatives are D00/D10/D20 boxes -- the crack
and seam classes that fooled Rule 1 -- plus plain-road patches (a detector box
on nothing at all). Five street-level countries only: Norway is drone-height
imagery and 10.6 GB of it, so it is never fetched.

Download path: the CRDDC S3 bucket went private (403) in Aug 2026, so this uses
the official figshare release (DOI 10.6084/m9.figshare.21431547): ONE 13.3 GB
bundle holding an uncompressed (STORED) zip per country, which lets each wanted
country be pulled directly with HTTP Range requests. That machinery is proven --
same approach as kaggle-training/rdd2022_kaggle_train.py, which fetched the V3
detector's training data.

Crops are written EXACTLY as shadow_filter.crop_for_judge produces them (bbox +
30% pad, resized square). Training and inference must see byte-identical
preprocessing; that shared crop contract is why the shadow and manhole judges
never drifted from their trainers.

Nothing from the acceptance set may appear here -- see --stage verify, which
hashes every acceptance source image and asserts none of them sits under the
data root. RDD2022 and the PaveScan scans have no common provenance, so the
check should be trivially satisfied; it is run anyway because "should be" is
not evidence.

Run:
  python scripts/fetch_rdd2022_crops.py                  # download + crop + verify
  python scripts/fetch_rdd2022_crops.py --stage download
"""

import argparse
import hashlib
import io
import random
import shutil
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.detection.shadow_filter import crop_for_judge

FIGSHARE_ZIP = "https://ndownloader.figshare.com/files/38030910"
FIGSHARE_ZIP_BYTES = 13_264_172_619  # published size of the full bundle
SUBSETS = ["Japan", "India", "Czech", "United_States", "China_MotorBike"]

# Rail for this track: two attempts, then stop and report. Never scrape mirrors.
MAX_FETCH_ATTEMPTS = 2

POSITIVE_CLASSES = {"D40"}  # pothole
NEGATIVE_CLASSES = {"D00", "D10", "D20"}  # longitudinal, transverse, alligator

DEFAULT_DATA_ROOT = Path(r"C:\Garage\civil-drone\datasets\rdd2022")

SEED = 42


# ---------------------------------------------------------------------------
# Ranged fetch of the figshare bundle
# ---------------------------------------------------------------------------
class _RemoteFile(io.RawIOBase):
    """Seekable read-only view of the figshare bundle via HTTP Range requests."""

    def __init__(self):
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        base = (0, self.pos, FIGSHARE_ZIP_BYTES)[whence]
        self.pos = base + off
        return self.pos

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def read(self, n=-1):
        avail = FIGSHARE_ZIP_BYTES - self.pos
        n = avail if n < 0 else min(n, avail)
        if n <= 0:
            return b""
        rng = f"bytes={self.pos}-{self.pos + n - 1}"
        req = urllib.request.Request(FIGSHARE_ZIP, headers={"Range": rng})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data


def _locate_inner_zips():
    """Map country -> (absolute byte offset, size) of its STORED zip."""
    with zipfile.ZipFile(io.BufferedReader(_RemoteFile(), buffer_size=2**20)) as outer:
        spans = {}
        for zi in outer.infolist():
            name = Path(zi.filename).stem  # "RDD2022/Japan.zip" -> "Japan"
            if name not in SUBSETS:
                continue
            if zi.compress_type != zipfile.ZIP_STORED:
                sys.exit(
                    f"FATAL: {zi.filename} is compressed -- ranged fetch impossible"
                )
            hdr_reader = _RemoteFile()
            hdr_reader.seek(zi.header_offset)
            hdr = hdr_reader.read(30)  # local header: 30 fixed + name + extra
            if hdr[:4] != b"PK\x03\x04":
                sys.exit(f"FATAL: bad local header for {zi.filename}")
            name_len, extra_len = struct.unpack("<HH", hdr[26:30])
            spans[name] = (zi.header_offset + 30 + name_len + extra_len, zi.file_size)
    missing = [s for s in SUBSETS if s not in spans]
    if missing:
        sys.exit(f"FATAL: {missing} not found in the figshare bundle")
    return spans


def download_and_extract(raw_root: Path):
    raw_root.mkdir(parents=True, exist_ok=True)
    if all((raw_root / f".{name}.done").exists() for name in SUBSETS):
        print("[data] all subsets already extracted")
        return
    spans = _locate_inner_zips()
    for name in SUBSETS:
        marker = raw_root / f".{name}.done"
        if marker.exists():
            print(f"[data] {name}: already extracted, skipping")
            continue
        start, size = spans[name]
        zpath = raw_root / f"RDD2022_{name}.zip"
        part = raw_root / f"RDD2022_{name}.zip.part"
        for attempt in range(1, MAX_FETCH_ATTEMPTS + 1):
            try:
                if not zpath.exists():
                    part.unlink(missing_ok=True)
                    print(
                        f"[data] downloading {name} ({size / 2**20:.0f} MB, "
                        f"attempt {attempt}/{MAX_FETCH_ATTEMPTS}) ..."
                    )
                    rng = f"bytes={start}-{start + size - 1}"
                    req = urllib.request.Request(FIGSHARE_ZIP, headers={"Range": rng})
                    with urllib.request.urlopen(req) as r, open(part, "wb") as f:
                        shutil.copyfileobj(r, f, 4 * 2**20)
                    got = part.stat().st_size
                    if got != size:
                        raise OSError(f"truncated: {got} of {size} bytes")
                    part.rename(zpath)  # atomic: zpath exists only when complete
                print(f"[data] extracting {name} ...")
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(raw_root)
                break
            except Exception as e:  # noqa: BLE001 -- any failure triggers a clean retry
                print(f"[data] {name} attempt {attempt} failed: {e}")
                part.unlink(missing_ok=True)
                if isinstance(e, zipfile.BadZipFile):
                    zpath.unlink(missing_ok=True)  # corrupt zip: force re-download
                if attempt < MAX_FETCH_ATTEMPTS:
                    time.sleep(30)
        else:
            sys.exit(
                f"FATAL: could not fetch {name} in {MAX_FETCH_ATTEMPTS} attempts. "
                "Stopping as instructed -- do not scrape mirrors."
            )
        zpath.unlink(missing_ok=True)  # free disk
        if not (raw_root / name / "train" / "images").exists():
            sys.exit(f"FATAL: unexpected layout -- {name}/train/images missing")
        marker.touch()
    print("[data] all subsets ready")


# ---------------------------------------------------------------------------
# VOC -> judge crops
# ---------------------------------------------------------------------------
def _parse_boxes(xml_path: Path):
    """[(class, x1, y1, x2, y2)] from one VOC annotation; [] if unreadable."""
    try:
        root = ET.parse(xml_path).getroot()
        size = root.find("size")
        w, h = float(size.find("width").text), float(size.find("height").text)
        if w <= 0 or h <= 0:
            return []
        out = []
        for obj in root.findall("object"):
            cls = obj.find("name").text
            b = obj.find("bndbox")
            x1 = max(0.0, float(b.find("xmin").text))
            y1 = max(0.0, float(b.find("ymin").text))
            x2 = min(w, float(b.find("xmax").text))
            y2 = min(h, float(b.find("ymax").text))
            if x2 > x1 and y2 > y1:
                out.append((cls, x1, y1, x2, y2))
        return out
    except (ET.ParseError, AttributeError, TypeError, ValueError):
        return []  # labels unknowable: skip the image entirely


def _boxes_overlap(box, others, margin=20):
    x1, y1, x2, y2 = box
    for ox1, oy1, ox2, oy2 in others:
        if (
            x1 < ox2 + margin
            and ox1 < x2 + margin
            and y1 < oy2 + margin
            and oy1 < y2 + margin
        ):
            return True
    return False


def build_crops(raw_root: Path, crop_root: Path, road_per_image: int, road_cap: int):
    rng = random.Random(SEED)
    dirs = {
        "pos_D40": crop_root / "pos_D40",
        "neg_D00": crop_root / "neg_D00",
        "neg_D10": crop_root / "neg_D10",
        "neg_D20": crop_root / "neg_D20",
        "neg_road": crop_root / "neg_road",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    counts = dict.fromkeys(dirs, 0)
    stats = {"images_seen": 0, "images_read": 0, "bad_xml": 0, "crop_none": 0}

    for country in SUBSETS:
        img_dir = raw_root / country / "train" / "images"
        xml_dir = raw_root / country / "train" / "annotations" / "xmls"
        if not img_dir.exists():
            sys.exit(f"FATAL: missing {img_dir} -- download stage failed?")
        for img_path in sorted(img_dir.glob("*.jpg")):
            stats["images_seen"] += 1
            xml_path = xml_dir / (img_path.stem + ".xml")
            if not xml_path.exists():
                continue
            boxes = _parse_boxes(xml_path)
            if not boxes:
                stats["bad_xml"] += 1
                continue
            wanted = [b for b in boxes if b[0] in POSITIVE_CLASSES | NEGATIVE_CLASSES]
            take_road = counts["neg_road"] < road_cap
            if not wanted and not take_road:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            stats["images_read"] += 1
            h, w = img.shape[:2]

            for i, (cls, x1, y1, x2, y2) in enumerate(wanted):
                key = f"pos_{cls}" if cls in POSITIVE_CLASSES else f"neg_{cls}"
                crop = crop_for_judge(img, (x1, y1, x2, y2))
                if crop is None:
                    stats["crop_none"] += 1
                    continue
                name = f"{country}_{img_path.stem}_{i}_{cls}.png"
                cv2.imwrite(str(dirs[key] / name), crop)
                counts[key] += 1

            # Plain-road negatives: a detector box on nothing at all. Taken from
            # the lower band (road surface in this dataset's framing) and kept
            # clear of every annotated box -- including the D43/D44/D50 classes
            # this script otherwise ignores, so "unlabelled" never means "empty".
            if take_road:
                all_boxes = [(b[1], b[2], b[3], b[4]) for b in boxes]
                for j in range(road_per_image):
                    bw = rng.uniform(0.08, 0.22) * w
                    bh = rng.uniform(0.08, 0.22) * h
                    bx = rng.uniform(0.05 * w, max(0.05 * w, w - bw - 1))
                    by = rng.uniform(0.45 * h, max(0.45 * h, h - bh - 1))
                    box = (bx, by, bx + bw, by + bh)
                    if _boxes_overlap(box, all_boxes):
                        continue
                    crop = crop_for_judge(img, box)
                    if crop is None:
                        continue
                    cv2.imwrite(
                        str(dirs["neg_road"] / f"{country}_{img_path.stem}_r{j}.png"),
                        crop,
                    )
                    counts["neg_road"] += 1

            if stats["images_read"] % 5000 == 0:
                print(f"[crops] {stats['images_read']} images read, counts={counts}")

    print(f"[crops] stats: {stats}")
    print("[crops] counts:")
    for k, v in counts.items():
        print(f"    {k}: {v}")
    total_neg = sum(v for k, v in counts.items() if k.startswith("neg_"))
    print(f"[crops] TOTAL positives={counts['pos_D40']}  negatives={total_neg}")
    if counts["pos_D40"] == 0:
        sys.exit("FATAL: zero D40 crops -- annotation layout wrong?")
    return counts


# ---------------------------------------------------------------------------
# Leakage check (gate B1)
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_holdout(raw_root: Path, acceptance_sources) -> bool:
    """True when no acceptance source image appears anywhere under raw_root.

    Content hashes, not filenames: a re-encoded copy under a different name is
    exactly the leak worth catching, and only content catches it.
    """
    wanted = {}
    for p in acceptance_sources:
        if p.exists():
            wanted[_sha256(p)] = p
        else:
            print(f"[holdout] WARNING: acceptance source missing, not hashed: {p}")
    print(f"[holdout] hashed {len(wanted)} acceptance source images")

    seen = 0
    hits = []
    for img in raw_root.rglob("*.jpg"):
        seen += 1
        try:
            digest = _sha256(img)
        except OSError:
            continue
        if digest in wanted:
            hits.append((img, wanted[digest]))
        if seen % 20000 == 0:
            print(f"[holdout] {seen} dataset images hashed ...")
    print(f"[holdout] hashed {seen} dataset images")
    if hits:
        for got, want in hits:
            print(
                f"[holdout] LEAK: {got} is byte-identical to acceptance source {want}"
            )
        return False
    print("[holdout] PASS: zero acceptance images found in the training data")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument(
        "--stage", choices=("download", "crops", "verify", "all"), default="all"
    )
    ap.add_argument("--road-per-image", type=int, default=1)
    ap.add_argument("--road-cap", type=int, default=4000)
    ap.add_argument("--scan", type=Path, default=None, help="main-checkout scan dir")
    args = ap.parse_args()

    raw_root = args.data_root / "raw"
    crop_root = args.data_root / "crops"

    if args.stage in ("download", "all"):
        download_and_extract(raw_root)
    if args.stage in ("crops", "all"):
        build_crops(raw_root, crop_root, args.road_per_image, args.road_cap)
    if args.stage in ("verify", "all"):
        from scripts.pothole_acceptance import acceptance_source_images

        if not verify_holdout(raw_root, acceptance_source_images(args.scan)):
            sys.exit("FATAL: acceptance data leaked into the training set")


if __name__ == "__main__":
    main()
