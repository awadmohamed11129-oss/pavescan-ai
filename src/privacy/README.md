# Local publishing-image redaction

This is a separate post-export step. It does not change PaveScan inference, dedup,
PCI, reports, or the data exporter. **Human recall review is required before any
publication.** A detector report proves which pixels were processed; it cannot
prove there are no undetected faces or plates.

## Run

From the repository root, in an environment built with `uv venv` and
`uv pip install -r requirements.txt` (never `uv sync`):

```powershell
uv pip install -r requirements-privacy.txt
uv pip install pytest==9.1.1
uv run python -m src.privacy.models
uv run python scripts/redact_site_data.py IN_DIR OUT_DIR --report out/privacy-report.json --contact-sheet out/redaction-review/sheet.jpg
uv run pytest tests/test_privacy.py
```

The download command fetches public model binaries only and checks SHA-256 before
installing them. Inference never downloads anything or sends images anywhere.
Missing/corrupt weights stop the job. A standalone redaction environment needs only
`requirements-privacy.txt`; the real-face test also uses the Matplotlib sample
photograph included with the full application requirements.

`OUT_DIR` must be new and disjoint from the input. Contact sheets must be in a new
or empty, separate directory, **outside the publishing tree**: their BEFORE tiles
contain private originals. Never deploy those sheets. Outputs are staged in a
temporary directory and become `OUT_DIR` only after successful processing.

The command recursively redacts every JPEG by file signature, plus all files with
`.jpg`/`.jpeg`/`.jpe`/`.jfif` extensions (case insensitive), including
`frames/`, `stages/`, `samples/`, `crops/`, `wrong/`, and root montages such as
`CONTACT.jpg`. It also accepts a flat directory of JPEG frames. Filenames are
preserved; EXIF orientation is normalized before inference (a 90-degree rotation
swaps stored width/height). Every other file is copied byte-for-byte as requested.
**Other image/video formats and images embedded in sidecars are not redacted.**
Do not treat this as an arbitrary-media anonymizer. Copied export checksums and
size/hash fields still describe the original export; use this step's `report.json`
for redacted JPEG hashes.

## Detector choice and licences

All assets are pinned to OpenCV Zoo revision
`47534e27c9851bb1128ccc0102f1145e27f23f98`. File SHA-256 values live in `models.py`
and every run's report. The model-specific licence files are retained in `licenses/`.

| Use | Model | Licence | Primary source |
|---|---|---|---|
| Faces | `face_detection_yunet_2023mar.onnx` | **MIT**, copyright Shiqi Yu (not Apache-2.0 as the session brief assumed) | [licence](https://github.com/opencv/opencv_zoo/blob/47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_detection_yunet/LICENSE) |
| Plates | `license_plate_detection_lpd_yunet_2023mar.onnx` | **Apache-2.0** | [model card](https://huggingface.co/opencv/license_plate_detection_yunet), [licence](https://github.com/opencv/opencv_zoo/blob/47534e27c9851bb1128ccc0102f1145e27f23f98/models/license_plate_detection_yunet/LICENSE) |
| Conservative fallback | `object_detection_yolox_2022nov.onnx` (YOLOX-S) | **Apache-2.0** | [licence](https://github.com/opencv/opencv_zoo/blob/47534e27c9851bb1128ccc0102f1145e27f23f98/models/object_detection_yolox/LICENSE) |

LPD-YuNet's authors explicitly warn that it was trained on Chinese plates. A local
probe on Toronto exports confirmed missed plates at both reduced and native
resolution. Using that detector alone would not meet the privacy intent. Therefore
YOLOX-S runs on every image, even when the plate detector returns a box: it covers
full COCO car, motorcycle, bus and truck boxes. For people it covers the upper 45%
of the detected body box, in addition to direct face detections. This deliberately
trades appearance for coverage; it can blur sky, trees, signage, and pavement on
false positives. In the actual export, some early frames have large false plate
boxes spanning sky/trees (for example `f00189.jpg` and `f00194.jpg`). These are
explicitly unsuitable for automatic release even if the technical gates pass.
Occluded/profile heads, reflections, tiny distant vehicles and cropped fragments
can still be missed. Inspect the output, including samples/stages/wrong images.
Both NanoDet (the initial candidate) and YOLOX can classify the dashcam hood as a
vehicle and overblur pavement. YOLOX detected a distant pedestrian missed by NanoDet
in the local probe, so it was selected for coverage. No geometry rule suppresses
large uncertain detections merely to improve appearance. Such frames need human
review and may require manually verified boxes before they are suitable for the site.

The existing road ensemble has damage classes, not a reliable vehicle detector.
YOLOX avoids introducing the AGPL stock YOLO fallback into this standalone step.
The application's existing Ultralytics dependencies retain their own licences;
this component does not import them. LPD/YOLOX decoding was adapted from the
same pinned OpenCV Zoo revision under Apache-2.0. Unlike the upstream LPD wrapper,
NMS receives bounding rectangles in OpenCV's required `x,y,width,height` format.

Research decision (quick mode): licence provenance, local CPU integration, and
recall were the three lenses. A permissive model label is not evidence of Toronto
recall. Strongest evidence here is the model-specific upstream licence plus the
local image probe. The selected fallback is conservative, not recall-calibrated.
Revisit this choice when an Ontario-labelled evaluation set and a demonstrably
better permissive plate model are available.

## Semantics and evidence

`find_regions(image_bgr)` returns `Region(kind, bbox, score, source)` where boxes are
integer `(x1,y1,x2,y2)` with exclusive right/bottom. Scores are detector outputs,
not calibrated privacy confidence. Sources are `yunet`, `lpd_yunet`,
`vehicle_fallback`, and `person_head_fallback`. Thus report `plates` and `faces`
include fallback redaction regions; `totals.by_source` distinguishes them from
direct detections. Overlapping same-source detections are merged by union.

Inference uses a 960-pixel overview and overlapping native-resolution tiles of at
most 960 pixels with 720-pixel steps. Face/plate inputs are padded to at least
320x320 and multiples of 32. The full-corpus determinism gate exposed unstable,
sometimes non-finite LPD output on narrow 96-pixel crops at smaller input shapes;
the 320-pixel floor removed variation in a 300-inference probe. Non-finite outputs
or invalid class probabilities now abort publication. This retains small objects without loading an
unbounded image tensor into a network. DNNs run on CPU with two OpenCV threads and
OpenCL disabled. Networks are cached and intended for a sequential process; do not
share these instances across inference threads.

`redact(image_bgr, regions, mode="blur")` returns a new array. Each box expands by
12% **per side**, rounded up and clipped. Its original patch is area-reduced to at
most 64 pixels on the long side, Gaussian blurred with sigma `max(8,long_side/3)`,
and interpolated back. There are no black bars. Overlaps have a stable order.
Pixels outside all padded boxes are byte-identical **in the returned array**.
Saving a JPEG is lossy, so exact outside-pixel identity does not extend to the
encoded JPEG. All JPEGs use quality 92, no progressive/optimized encoding, and
fresh encoding drops source EXIF metadata.

The report contains every JPEG's input/output SHA-256, dimensions, original and
padded boxes, source and score, counts, copied-file list, model pins, and review
selection. Timing is printed to stdout, not stored in deterministic outputs.
Source inventory and file hashes are checked before final promotion; additions,
removals, and content changes abort publication. Output byte determinism is verified
within the pinned local runtime; cross-version
OpenCV/JPEG implementations may produce different bytes.

Contact sheets show every region's original and **delivered JPEG** patch, 24 tiles
per sheet, each at most 4,000,000 bytes. `sheet.json` maps every tile to its file,
region index, page and padded box. They include all fallback regions and false
positives; they do not hide low-confidence detections.

`OUT_DIR/review/INDEX.html` lists the 40 frames with greatest union vehicle area,
breaking ties by region count and filename. It retains full-resolution copies with
phone-friendly previews and tap-to-zoom links. With a flat input folder, all JPEGs
are eligible. This is a prioritised recall check, not an exhaustive certification.

## Tests

The synthetic scene pastes a plate-like text block alongside Matplotlib's bundled
US Navy photograph of Grace Hopper. Real detectors must find both, and the plate's
Laplacian edge energy after blur must be below 15% of the original. This is the
brief's non-OCR strength proxy; it is not proof against all recognition attacks.
Additional gates cover padding, overlap determinism, input immutability, every
export folder plus root montages, private contact-sheet coverage, corrupt input,
and refusal to overwrite existing or nested outputs.
