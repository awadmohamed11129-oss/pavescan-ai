# PaveScan AI

**Automated pavement-defect inspection from phone or dashcam footage. YOLO11 ensemble, ASTM D6433-informed PCI scoring, printable PDF reports.**

**[Live demo →](https://pavescan-ai-kctjew6jj8tccs79an5dcd.streamlit.app/)** · [Source on GitHub](https://github.com/awadmohamed11129-oss/pavescan-ai) · [Example report (PDF)](docs/example-report.pdf)

_Live demo runs on Streamlit Community Cloud's free tier. Recruiters: one-time Google or GitHub sign-in is the platform's anti-abuse gate, not a paywall._

![Three clicks from a cold start to a scored engineering report](assets/readme/three-clicks.gif)

**Three clicks, 1.3 seconds, no upload.** A finished 3.6 km Toronto dashcam drive ships with the
app: open it, see 353 scored defects on the map, read the PCI report. Nothing to install, nothing
to wait for.

A unified civil engineering platform that ingests pavement imagery from phones or dashcams, runs an ensemble of YOLO11 models for crack and pothole detection, scores severity via a multi-factor system informed by ASTM D6433, and produces interactive maps and engineering-grade PDF reports.

---

## At a glance

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#242220','primaryTextColor':'#EDEAE4','primaryBorderColor':'#4A463F','lineColor':'#8A857A','secondaryColor':'#242220','tertiaryColor':'#1A1917','fontFamily':'IBM Plex Sans, system-ui, sans-serif','fontSize':'14px'}}}%%
flowchart TD
  P["Phone photos"] --> D
  V["Dashcam .TS clips"] --> W["Background worker<br/>GPS from telemetry, OCR the<br/>on-screen display, sample every 5 m"]
  W --> D["Ensemble detection<br/>YOLO11 seg + det, SAHI, TTA, WBF"]
  D --> G["Road-surface gating<br/>SegFormer-b2 — anything off the<br/>pavement is dropped"]
  G --> J["Trained judges<br/>utility covers,<br/>suspected potholes"]
  J --> S["Severity + safety priority<br/>D6433-informed, inspector-overridable"]
  S --> C["Dedup: 584 raw sightings<br/>to 361 unique defects"]
  C --> M["Interactive map"]
  C --> R["PCI + PDF report"]
```

---

## What it looks like

| | |
|---|---|
| ![Overview](assets/readme/overview.png) | ![Inspection map](assets/readme/map.png) |
| **Overview** — every figure measured from the drive that ships with the app. | **Map** — 353 scored defects, sized by safety priority, on a dark basemap. |
| ![Report](assets/readme/report.png) | ![Detection](assets/readme/detection.png) |
| **Report** — network PCI, the four priority counts, worst segments by chainage. | **Detection** — four controls by default; twelve behind an Expert toggle. |

---

## Module 1 — pavement inspection (built)

**Six pages, plus an archived flight-planning module in the codebase:**

1. **Upload:** drag-and-drop images (JPG/PNG/TIF), plus four bundled road photos so you can try it without going to find one. `maxUploadSize = 2000` raises Streamlit's 200 MB default to 2 GB, because a multi-clip dashcam batch runs ~800 MB.
2. **Detection:** ensemble inference with three optional controls:
   - **SAHI** tiled inference for high-resolution photos
   - **TTA** (test-time augmentation) for harder cases
   - **WBF** (Weighted Box Fusion) for ensemble fusion: averages overlapping cross-model boxes weighted by confidence rather than dropping the loser
   - Inference resolution slider (640 / 960 / 1280 / 1600)
3. **Map:** Folium interactive map with priority-sized markers, a confidence-weighted defect heatmap, and multi-style basemaps. The default dark layer is keyless Esri World Dark Gray. For an opened video scan, marker popups use the same OpenStreetMap street match as the Report. Falls back to Toronto demo coords when EXIF GPS is absent (clearly signposted in UI).
4. **Report:** xhtml2pdf PDF with safety assessment, network PCI from distress density, fixed-length and per-street PCI rows, defect inventory, maintenance plan grouped by urgency, and methodology. The page can export located, scored defects as GeoJSON points or CSV rows, or package defects, segment lines, and metadata as a GeoPackage. The PDF records whether each severity call was AI-suggested or inspector-reviewed.
5. **Scans:** upload dashcam `.TS` clips and a detached background worker pulls GPS from the dashcam's own telemetry, OCRs the burned-in on-screen display for longitude, samples a frame every 5 m, runs detection headless, and merges repeat sightings of one defect into a single record. Crash-resumable and it survives a browser refresh. A finished 3,571 m scored (3.6 km) Toronto drive ships with the app.
6. **Evidence & limits:** renders committed blind-rating, PCI-sensitivity, and model-card figures without rerunning the analyses. The page reads the artifacts through `app/evidence.py`; it does not type or recompute the displayed numbers.
7. **Flight planning module** _(archived at `app/_archive/_5_Mission.py`; logic in `src/mission/`)_: built during the original drone-hardware iteration. The drone build was shelved in favour of phone and dashcam capture; the module stays in the repo as a record of the engineering pivot. It sat in `app/pages/` until 2026-08-23 on the mistaken assumption that an underscore prefix hides a page from Streamlit's navigation — it does not, and the page had been showing in the sidebar the whole time.

Street attribution is implemented in `src/mapping/streets.py`. It lazily loads OSMnx, matches each located frame to the nearest plausible drivable OpenStreetMap edge, and cuts the route at street changes and recording breaks. Six GraphML graphs under `data/osm_cache/` cover the bundled demo; other routes may fetch and cache their own graphs from Overpass. If matching or the network is unavailable, Map and Report retain chainage labels instead of failing.

### Multi-factor severity (ASTM D6433-informed)

The severity classifier is **not** a single area threshold — it composes four signals:

| Factor          | Weight (seg path) | Weight (det path) | What it captures                                  |
| --------------- | ----------------- | ----------------- | ------------------------------------------------- |
| Defect type     | 25%               | 35%               | D40/Pothole = 1.0, D20/Alligator = 0.90, etc.     |
| Area ratio      | 45%               | 65%               | Continuous curve, not bins                        |
| Estimated width | 30%               | —                 | From cv2.minAreaRect on segmentation mask         |
| Confidence      | 15% (penalty)     | 15% (penalty)     | Down-weights uncertain detections                 |

Plus density bonus (3+ defects → 1.08×, 5+ → 1.15×) and a **safety floor**: structural failures (potholes, alligator cracking) at confidence ≥ 0.20 always score ≥ medium, regardless of size, because a small pothole is still a tire blowout.

### Safety priority (separate from severity)

Severity asks "how bad is this defect?" Priority asks "what gets fixed FIRST?" Four levels:

- **CRITICAL:** emergency repair, 24–48 hr (e.g., high-severity pothole)
- **URGENT:** within 1–2 weeks (e.g., severe alligator cracking, systemic failure cluster)
- **ROUTINE:** within 1–3 months (typical preventive maintenance)
- **MONITOR:** track at next scheduled inspection

PDF reports group recommended fixes by these urgency timelines.

### PCI calculation

Video scans are scored on **distress density over a fixed sample-unit grid** (~224 m² units), the D6433 chain of density → deduct → corrected deduct value → PCI, with the curves digitised from TM 5-623. Because the grid is derived from route length alone, the headline PCI does not move when you change the reporting segment length: on the demo drive it reads **83 "Satisfactory" at every length from 25 m to 500 m**.

The previous scorer summed **type-weighted deduct values** with corrected deduct values (`CDV = max(1.0 − 0.08·i, 0.20)` for the i-th highest deduct; pothole high = 25, alligator high = 20, longitudinal high = 12, transverse high = 10). It is still available as `method="legacy"` and is what produced every PCI figure recorded before 2026-08-23 — including the 68 "Fair" in older screenshots. It was replaced because the same drive read 89 at 25 m and 37 at 300 m: a 52-point swing from a display control.

This is **D6433-informed, not a certified D6433 survey**. Distress extent per detection is estimated from detection geometry rather than measured on the ground; halving or doubling that assumption moves the score from 90 to 78.

---

## Model evaluation

### Blind-rating result

On 31 blind-rated 100 m segments from one drive, Spearman +0.41 with a single model-vision rater (95% CI −0.04 to +0.71); did not meet the pre-registered bar. Rank agreement, not PCI accuracy.

The protocol is implemented in `src/validation/blind_rating.py`, and the recorded Phase 1 result is committed at `data/validation/blind_rating/result_phase1.json`. The Evidence page reads this artifact; it does not rerun the statistic.

### Model lineup

| Slot                  | v1 (current `models/`)              | v2 (after Colab training)                |
| --------------------- | ----------------------------------- | ---------------------------------------- |
| Crack segmentation    | `pavescan_crack_seg.pt`             | `pavescan_crack_seg_v2.pt`               |
| Architecture          | YOLOv8n-seg (3.26M params, 640px)   | YOLO11l-seg (A100), 1280px               |
| Training              | 50 epochs, default aug              | 200 epochs, multi-scale, aggressive aug  |
| Road damage detection | `pavescan_rdd2022.pt`               | `pavescan_rdd2022_v2.pt`                 |
| Architecture          | YOLOv8n (640px, 30 epochs trained)  | YOLO11l, 1280px, 200 epochs, fl_gamma=1.5 |

### Crack-Seg val (200 imgs, 249 instances)

| Metric             | v1 (YOLOv8n-seg, 640px) | v2 (YOLO11l, 1280px)        |
| ------------------ | ----------------------- | --------------------------- |
| Box mAP50          | **0.818**               | **0.816** _(≈ V1)_          |
| Box mAP50-95       | **0.636**               | _pending_                   |
| Seg mAP50          | **0.658**               | **0.395**                   |
| Seg mAP50-95       | **0.226**               | _pending_                   |
| Box Precision      | 0.861                   | _pending_                   |
| Box Recall         | 0.744                   | _pending_                   |

v1 numbers were generated locally on CPU using `ultralytics` 8.4.36 with default confidence threshold; raw output is in `models/metrics_v1_seg.json`. V2 numbers come from the YOLO11l 1280-pixel run on 2026-05-03 (see `notebooks/train_crack_detector.ipynb` for the full training record). No `metrics_v2_seg.json` is currently committed; values are reported from the training console output. Box detection held steady from V1 to V2. Segmentation mAP50 dropped from V1's 0.658 to V2's 0.395, meaning the larger model on 1280px inputs did not converge on the mask head within 200 epochs. Next training round: AMP-off baseline, longer schedule, lighter augmentation. The full incident write-up (including the AMP/EMA checkpoint corruption that ate the first V2 run) is on the portfolio site at https://mohamadawad.vercel.app/projects/pavescan-ai.

### How v2 metrics are produced

The training notebook (`notebooks/train_crack_detector.ipynb`) includes a **v1-vs-v2 comparison cell** for each option. After training:

1. Loads the trained v2 model, runs `.val()` on the same val split
2. If you upload your v1 weights to `/content/`, also runs `.val()` on v1 with identical settings
3. Prints a delta table and writes `metrics_v2_seg.json` (or `_det.json`)
4. Auto-downloads both the `.pt` and the `.json` to your machine

This comparison keeps the validation split fixed so the model weights are the intended difference between runs.

---

## Architecture

```
pavescan-ai/
├── app/
│   ├── dashboard.py              # Streamlit entry point — ALWAYS launch from here
│   ├── nav.py                    # Sidebar navigation (the built-in pages/ nav is off)
│   ├── ui.py                     # Asphalt chrome: shared header, priority tiles, PCI card
│   ├── viewer.py                 # Zoom / pan / fullscreen / side-by-side image compare
│   ├── _archive/
│   │   └── _5_Mission.py         # Flight planning, archived after the drone pivot
│   └── pages/
│       ├── 1_Upload.py
│       ├── 2_Detection.py        # Simple/Expert controls; ensemble + SAHI + TTA + WBF
│       ├── 3_Map.py              # Folium with priority-sized markers
│       ├── 4_Report.py           # PDF, per-street PCI, and GIS exports
│       ├── 5_Scans.py            # Dashcam pipeline: upload, worker, library, gallery
│       └── 6_Evidence.py         # Committed evidence artifacts, rendered without recomputing
├── src/
│   ├── detection/                # 9 modules
│   │   ├── model.py              # Multi-factor severity, safety priority, ensemble fusion
│   │   ├── clustering.py         # Defect-cluster grouping for the inspector view
│   │   ├── road_gating.py        # SegFormer-B2 ONNX road-surface mask (fail-open)
│   │   ├── manhole_filter.py     # Trained judge: utility covers, excluded from PCI
│   │   ├── shadow_filter.py      # Shadow judge (flagging off by default since 2026-12-31)
│   │   ├── hood_calibration.py   # Auto-detects the car hood across a dashcam batch
│   │   ├── calibration.py        # Confidence calibration
│   │   └── presets.py            # Named bundles of the inference knobs
│   ├── video/                    # 8 modules — the dashcam pipeline
│   │   ├── pipeline.py           # Headless per-frame ensemble, crash-resumable
│   │   ├── gps.py                # LIGOGPSINFO telemetry decrypt from the .TS container
│   │   ├── osd.py                # Template-matched OCR of the burned-in display
│   │   ├── sampling.py           # Distance-based frame planning (one frame per N m)
│   │   ├── dedup.py              # Union-find merge of repeat sightings into defects
│   │   ├── scan_store.py         # On-disk scan layout, atomic writes, status
│   │   └── jobs.py               # Upload, launch detached worker, rehydrate results
│   ├── demo/
│   │   └── samples.py            # Bundled sample photos + the precomputed demo scan
│   ├── validation/               # Proxy matching, blind-rating protocol, and statistics
│   ├── mapping/
│   │   ├── geo.py                # EXIF GPS extraction, demo fallback
│   │   ├── streets.py            # OSMnx matching and street-bounded PCI rows
│   │   └── street_cache.py       # Shared Map/Report lookup cache
│   ├── reporting/
│   │   ├── generator.py          # Report HTML + xhtml2pdf (imports matplotlib — 698 ms)
│   │   ├── gis_export.py         # GeoJSON, CSV, and GeoPackage export builders
│   │   ├── pci.py                # Density scorer + deducts + CDV — stdlib only, 1 ms import
│   │   └── segments.py           # Chainage, sample-unit grid, network average
│   └── mission/
│       └── planner.py            # Haversine, FOV geometry, battery check, .waypoints export
├── notebooks/
│   └── train_crack_detector.ipynb  # YOLO11 training, v1-vs-v2 comparison, metrics save
├── scripts/
│   ├── fetch_weights.py          # Downloads model weights from the GitHub release on first start
│   ├── smoke_test_safety.py      # End-to-end pipeline regression test
│   ├── smoke_test_report.py      # PDF generation regression test
│   └── smoke_test_clustering.py  # Cluster-grouping regression test
├── tests/                        # 32 files, 346 tests
├── models/                       # .pt/.onnx (gitignored) + metrics_v*.json (committed)
├── data/
│   ├── demo/                     # Bundled photos + the precomputed 361-defect scan
│   ├── osm_cache/                # Six committed OpenStreetMap graphs for the demo
│   ├── validation/               # Committed blind-rating inputs and result artifact
│   └── sample/                   # Sample pavement images
├── deploy/vps/                   # Ubuntu install, systemd, Caddy, dry-run, and smoke checks
├── packages.txt                  # apt packages for Streamlit Cloud build
├── requirements.txt              # Pinned (==) for cloud reproducibility
└── requirements.lock.txt         # Full transitive snapshot (human reference)
```

---

## Install & run

### Try it online

The live dashboard at https://pavescan-ai-kctjew6jj8tccs79an5dcd.streamlit.app/ runs the full pipeline. Upload a pavement photo, walk Detection → Map → Report, download the PDF. No install needed.

### Local install

**Requires:** Python 3.14, ~5 GB disk for models + datasets.

```bash
git clone https://github.com/awadmohamed11129-oss/pavescan-ai
cd pavescan-ai

python -m venv .venv
source .venv/Scripts/activate    # Windows Git Bash
# or .venv\Scripts\activate.bat for cmd

pip install -r requirements.txt

# First launch of dashboard.py downloads model weights from the GitHub release
# (232.5 MB across five files, sha256-verified). Or fetch them upfront:
python scripts/fetch_weights.py    # idempotent; safe to skip if running dashboard.py directly

# Launch dashboard — ALWAYS from dashboard.py, never individual pages
streamlit run app/dashboard.py
```

Open http://localhost:8501. Upload a pavement image, click through Detection → Map → Report.

### Tests

The suite needs the runtime dependencies *and* a test runner, and they live in two
different files on purpose — Streamlit Cloud installs `requirements.txt` and has no
business carrying pytest.

```bash
uv venv                                   # honours .python-version (>= 3.12)
uv pip install -r requirements.txt        # or requirements.lock.txt for the exact freeze
uv pip install -r requirements-dev.txt    # pytest
uv run pytest                             # 651 passed, 1 skipped on master 460c4f1
```

**Do not run `uv sync` in this repository.** `pyproject.toml` carries only the Ruff
configuration — there is no `[project]` table and the dependencies are declared in the
requirements files — so `uv sync` reads the project as having no dependencies at all and
**uninstalls everything in `.venv`**. Measured, not theorised: it removed a marker package
in one call. `uv run` is safe and does not touch installed packages.

### Smoke tests

```bash
python scripts/smoke_test_safety.py     # exits 0 if pipeline is healthy
python scripts/smoke_test_report.py     # exits 0 if PDF generation works
python scripts/smoke_test_clustering.py # exits 0 if cluster grouping is wired
python scripts/smoke_test_calibration.py # exits 0 if confidence calibration is sound
```

### Training v2 models (Google Colab)

1. Open `notebooks/train_crack_detector.ipynb` in Colab
2. **Runtime → Change runtime type → A100 GPU** (Pro recommended) or **T4** (free)
3. **(Optional)** Drag your existing v1 `.pt` files into `/content/` so the notebook can produce a v1-vs-v2 comparison table
4. In the `TRAINING_OPTION` cell, set to `"A"` (crack segmentation) or `"C"` (RDD2022 detection, US+Czech), or `"B"` (RDD2022 all 6 countries — Pro only)
5. **Runtime → Run All**, walk away (~45 min – 4 hr depending on option and GPU)
6. The trained `.pt` and a `metrics_v2_*.json` auto-download — drop the `.pt` in `models/` and the JSON in repo root

The detection code in `src/detection/model.py` already auto-prefers v2 weights with v1 as fallback.

Confidence calibration also runs outside Colab, against any weights and val split:

```bash
python scripts/calibrate_confidence.py \
  --weights models/pavescan_crack_seg_v2.pt \
  --val-images ../datasets/crack-seg/images/val \
  --val-labels ../datasets/crack-seg/labels/val \
  --out models/calibration_v2_seg.json
```

---

## Deployment

The public URL currently runs on Streamlit Community Cloud. It does not automatically pick up the current repository state: a push webhook is not a deploy, and the running free-tier instance requires an explicit console reboot to load a new commit.

An Ubuntu 24.04 VPS kit is implemented under [`deploy/vps/`](deploy/vps/README.md). `install.sh` sets up a CPU-only environment, verified model downloads, Caddy HTTPS, and the included `pavescan.service` systemd unit. `dryrun.sh` checks repository paths, pins, file agreement, and optional external downloads before a server exists; `smoke.sh` is the post-install gate. The kit is dry-run checked but has not yet passed `smoke.sh` or a reboot test on a real server.

- `requirements.txt`: pinned (`==`) for cloud reproducibility. The local `requirements.lock.txt` captures the full transitive snapshot for human reference.
- `packages.txt`: apt packages Streamlit Cloud installs at build time (`libgl1`, `libglib2.0-0t64`, `libcairo2-dev`, `pkg-config`).
- `scripts/fetch_weights.py`: downloads the five model weights (232.5 MB) from the `weights-v1.0` GitHub release on first start; sha256-verified against pinned hashes.

See the GitHub release at https://github.com/awadmohamed11129-oss/pavescan-ai/releases/tag/weights-v1.0 if you want to verify hashes or grab the weights directly.

---

## Methodology

- **Detection:** YOLO11 ensemble — a 1-class crack segmentation model (pixel masks) + a 4-class road damage detection model (Longitudinal / Transverse / Alligator / Pothole). The two models contribute complementary information; SAHI handles small cracks in high-resolution photos; TTA is an optional inference path for hard cases.
- **Ensemble fusion:** Two strategies. **IoU-dedup** (default) keeps the highest-confidence box and merges metadata. **WBF** averages overlapping boxes weighted by confidence. WBF pre-harmonizes generic "crack" labels to specific classes (Pothole/Alligator/etc.) so the fusion can merge across-model agreements rather than producing duplicates.
- **Severity:** multi-factor scoring described above, calibrated to the ASTM D6433 distress identification manual.
- **Safety priority:** orthogonal axis to severity — encodes "what must be fixed first" so a small pothole doesn't get triaged as routine despite its low area ratio.
- **PCI:** distress density per fixed sample unit, run through the D6433 density → deduct → corrected-deduct-value chain. The older `100 − sum of deduct values` scorer is still reachable as `method="legacy"`.

**[`docs/example-report.pdf`](docs/example-report.pdf)** is what all of the above produces: the 22-page report for the bundled 3.6 km drive, generated by the app's own report page with no hand editing.

---

## Known limitations

- **Width estimation is in pixels, not millimeters.** A 25-pixel-wide crack scored at one mounting height vs another is the same defect at very different real-world widths. The current severity score is calibrated for phone-from-windshield or dashcam mounting height (~1.5 m, wide-angle FoV); deploy at radically different capture geometries and severity will drift. Roadmap: add a manual reference-length calibration UI (click two endpoints on a known-length object once per session, mm/px persists in session state).
- **Blind rating is not field PCI ground truth.** On 31 blind-rated 100 m segments from one drive, Spearman +0.41 with a single model-vision rater (95% CI −0.04 to +0.71); did not meet the pre-registered bar. Rank agreement, not PCI accuracy. A real 3,571 m scored (3.6 km) Toronto dashcam drive now ships with the app: 7 clips, 693 GPS-sampled frames, 613 raw sightings deduplicated to 385 unique defects, 377 scored as damage once utility covers are excluded, network PCI 85 'Good' over 38 reporting segments and a 55-unit sample grid. The dashcam's speed-integrated odometer reads 3,489 m over the same drive; that 3.7% length difference is worth 0.30 PCI points. A direct field or consultant PCI comparison is still absent.
- **Custom drone build shelved.** The original roadmap included a custom F450 build for aerial capture; the project pivoted to dashcam and phone capture, which is cheaper, faster to iterate, and matches the cost-of-survey problem better than dedicated drone time per kilometre. The flight-planning module is preserved in `src/mission/` as a record of the pivot.
- **Historical site-mapping scope is not built or on the current roadmap.** The current product scope is pavement inspection from phone and dashcam imagery.
- **Distress extent is estimated from detection geometry, and that assumption moves the score.** This is the honest successor to a worse problem. The previous scorer made network PCI depend on a *display* control: the same drive read 89 at 25 m segments and 37 at 300 m, a 52-point swing from a dropdown. Density scoring removed that — the demo drive now reads 85 at every length from 25 m to 500 m, spread 0. What remains is a real modelling assumption rather than an artefact: extent per detection is inferred from bounding geometry, not measured in the field. Halving it reads **90 'Good'**, doubling it reads **78 'Satisfactory'** — measured on the demo drive via `segment_pci(..., extent_scale=)`. A rating change across that band is the honest uncertainty on the headline number, and it is the gap a field calibration would close.

---

## Historical scope

An earlier roadmap proposed a second site-mapping and surveying module. It was never built and is not part of the current roadmap; the archived flight-planning code remains only as a record of the project's pivot to phone and dashcam pavement inspection.

---

## Tech stack

- **Python** 3.14, **Streamlit** 1.56.0, **Ultralytics** 8.4.36, **PyTorch** 2.11.0, **OpenCV** 4.11.0.86 — all hard-pinned (`==`), not floors
- **SAHI** for tiled inference, **ensemble-boxes** for WBF
- **Folium** + **streamlit-folium** for maps
- **xhtml2pdf** for PDF reports
- **Plotly** for charts
- **Streamlit Community Cloud** for the current public URL; an Ubuntu/systemd/Caddy VPS kit is committed but has not yet been proved on a real server.

---

## License

See [LICENSE](LICENSE).
