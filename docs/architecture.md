# Architecture

PaveScan has two entry paths. A photo batch stays in the Streamlit session. A video scan is written to disk and processed by a background worker. Both paths converge on the same detection, classification, mapping, and reporting code. (Source: `app/pages/1_Upload.py:20-39`; `app/pages/5_Scans.py:55-80`; `src/video/pipeline.py:1-6`.)

```mermaid
flowchart LR
    A[Ingest] --> B[GPS and OSD recovery]
    B --> C[Distance sampling]
    C --> D[Ensemble detection]
    D --> E[Road gate and FP judges]
    E --> F[Cross-frame deduplication]
    F --> G[Route segmentation]
    G --> H[Severity and PCI scoring]
    H --> I[OSM street matching]
    I --> J[Map, PDF, and GIS export]
```

## Video path

### Ingest and position recovery

The camera is a DELLFY M95 and the working input is its MPEG transport-stream output. `gps.py` extracts `LIGOGPSINFO` records. The records arrive once per second. The firmware stores speed in knots despite its label, so the decoder converts it to kilometres per hour. It also wraps the camera's unrolled clock. That clock is hours away from local time and is used only for internal alignment. (Source: `src/video/gps.py:1-12,23,36-40,197-200`.)

The embedded records do not provide usable longitude. The field is zero in the tested firmware. Latitude and speed therefore come from telemetry, while longitude comes from the text burned into the image. (Source: `src/video/gps.py:8-12,186-193,267-286`.)

`osd.py` reads that text with slot-based grayscale template matching. Each glyph is re-anchored so the reader does not assume a monospace font. A strip is rejected unless its clock, latitude, and longitude all read confidently. Missing seconds are filled by interpolation only after latitude-agreement and longitude-spike checks. (Source: `src/video/osd.py:1-15,33-41,122-164`; `src/video/gps.py:213-264`.)

On the reference scan, 97.7% of frame longitudes came directly from the OSD. The rest used interpolation. That measurement covers the full seven-clip scan, including grille-texture and dusk footage. (Source: `August 2026 dashcam evidence record`, dated 2026-08-18.)

### Distance sampling

Sampling is based on travelled distance, not elapsed time. The planner integrates the speed track and emits a frame whenever cumulative distance crosses the next spacing mark. The shipped default is one frame per 5 m. A stopped vehicle produces no frames. (Source: `src/video/sampling.py:1-7,18,57-96`.)

Frame extraction uses a sequential decode pass because seeking in the HEVC transport streams is unreliable. OSD strips are extracted with ffmpeg. (Source: `src/video/sampling.py:99-112,146-165`.)

### Detection and recovery after interruption

`run_scan` loads the ensemble once, then processes frames with the app defaults. The current worker uses confidence 0.15, input size 1280, IoU deduplication, road gating, hood masking, and both false-positive judges. (Source: `src/video/pipeline.py:20-29,102-148`.)

Each completed frame is appended to `detections.jsonl`. A rerun skips finished frames, and a torn final line is repaired. For frames with detections, the annotated image is written before the JSON record. Zero-detection records intentionally have no annotated image. After the last frame, the worker writes deduplicated `results.json`. (Source: `src/video/pipeline.py:1-6,64-80,105-116,129-191`.)

### Road gate and judges

The road gate is applied before severity classification. It keeps damage only when the road mask is trustworthy. Missing models, inference errors, weak road coverage, and non-scene close-ups fail open. Enclosed holes are filled because damaged pavement may be segmented as non-road. A hood mask is estimated from the clip and removed after hole filling. (Source: `src/detection/road_gating.py:1-15,24-56`; `src/detection/model.py:1238-1256`.)

The manhole judge then tags individual detections. It does not delete them; it halves the displayed confidence while preserving `confidence_raw`. The shadow judge still records a score, but its flagging has been off by default since 2026-12-31. Reports later exclude manhole suspects because a utility cover is infrastructure. Shadow suspects remain reviewable and remain in PCI. (Source: `src/detection/shadow_filter.py:3-13,62-63`; `src/detection/manhole_filter.py:3-23,117-118`; `src/reporting/generator.py:445-450,481-493`.)

### Cross-frame deduplication

The video detector produces sightings, not unique defects. `dedup_detections` joins same-class sightings whose frame coordinates fall within the merge radius. It uses union-find, so chains merge transitively. The current default radius is 2.5 m. (Source: `src/video/dedup.py:1-15,34-64`.)

The representative sighting is selected by raw detector confidence, before a judge downgrade. Severity and safety priority take the worst value across the cluster. Shadow and manhole flags are ORed across members. This prevents a flagged view from being lost because another view won the representative election. (Source: `src/video/dedup.py:17-31,66-106`.)

### Segmentation, scoring, and reporting

The ordered GPS fixes are converted to route chainage. Jumps over 50 m are treated as recording breaks and contribute no travelled distance. The default segment length is 100 m. A defect is placed by its best frame, with a nearest-coordinate fallback when needed. Network PCI is the length-weighted mean of segment scores. (Source: `src/reporting/segments.py:16-44,54-122`.)

`generator.py` computes severity summaries, PCI, maintenance tables, charts, and a printable report. It constructs the HTML directly and converts it with `xhtml2pdf.pisa`. The current reporting path does not use WeasyPrint or a Jinja template layer. (Source: `src/reporting/generator.py:13-17,458-506,916-919`.)

### Street matching and municipal outputs

`src/mapping/streets.py` splits the located route into contiguous recording runs, loads a drivable OpenStreetMap graph for each run, and uses OSMnx nearest-edge matching in a projected coordinate system. Matches farther than 25 m are left unnamed. Short cross-street runs are absorbed only within the same recording run. OSMnx is imported lazily, and any graph, cache, Overpass, or matching failure returns no street data instead of taking down the page. (Source: `src/mapping/streets.py:1-29,65-92,193-246,272-317,325-413`.)

The default cache directory is anchored to `data/osm_cache/`. Six GraphML graphs for the bundled demo are committed there, so its normal street lookup does not require a network fetch. A different route may fetch one graph per recording run from Overpass and save it under the same cache directory. The shared Streamlit cache in `src/mapping/street_cache.py` gives Map and Report the same result and retains chainage labels when no match is available. (Source: `src/mapping/streets.py:65-70,231-246`; `src/mapping/street_cache.py:1-28,44-100`.)

Street-bounded rows are scored against the same fixed sample-unit grid as the fixed-length Report rows; changing the cut does not recompute or move the network PCI. The Report page displays one row per street per recording run and includes street labels in the PDF. (Source: `src/mapping/streets.py:458-588`; `app/pages/4_Report.py:227-290,397-405`; `src/reporting/generator.py:414-455,573-636`.)

The Report page prepares GIS output only for an opened scan with segments, defects, and coordinates. Its visible downloads are GeoJSON points and a CSV table for located, scored defects, plus a GeoPackage containing defects, segment lines, and a metadata row. When street matches exist, the defect attributes and segment layer carry street names; otherwise the segment layer uses fixed-length reporting segments. (Source: `app/pages/4_Report.py:292-371`; `src/reporting/gis_export.py`.)

## Photo path

The photo workflow is Upload to Detection to Map to Report. Upload stores image-like objects in Streamlit session state. Detection decodes them, runs either one model or an ensemble, and stores canonical `detection_results`. Map and Report read those results. (Source: `app/pages/1_Upload.py:20-39,64,98-103`; `app/pages/2_Detection.py:315-324,356-376,432-437`; `app/pages/3_Map.py:1-24`; `app/pages/4_Report.py:73-124`.)

This path has no persistent scan manifest or cross-frame deduplication. GPS may come from image metadata. Where it is unavailable, the map layer handles that separately from the detection model. The report uses the same severity and PCI functions as the video path. (Source: `src/mapping/geo.py:1-20`; `app/pages/4_Report.py:98-124`.)

## Video app surface

The Scans page accepts clips and starts a detached worker. Progress is read from disk. Failed work can resume from the last processed frame. Opening a finished scan rehydrates `detection_results`, `scan_coords`, and `scan_defects`, which lets the existing Map and Report pages consume the scan. (Source: `app/pages/5_Scans.py:55-80,122-168,180-207`; `src/video/jobs.py:1-15,71-132`.)

## Evidence app surface

`app/pages/6_Evidence.py` is a read-only presentation layer over committed artifacts. The page loads blind-rating, PCI-sensitivity, and curated model-card material through `app/evidence.py`; it does not import the analysis modules or recompute their statistics. The blind-rating protocol and constants are implemented in `src/validation/blind_rating.py`, while the recorded Phase 1 output is committed at `data/validation/blind_rating/result_phase1.json`. (Source: `app/pages/6_Evidence.py:1-10`; `app/evidence.py`; `src/validation/blind_rating.py`; `data/validation/blind_rating/result_phase1.json`.)

On 31 blind-rated 100 m segments from one drive, Spearman +0.41 with a single model-vision rater (95% CI −0.04 to +0.71); did not meet the pre-registered bar. Rank agreement, not PCI accuracy.

## Deployment surface

The current public URL is hosted on Streamlit Community Cloud, but it does not automatically serve the current checkout. Separately, `deploy/vps/` contains an Ubuntu 24.04 installation path that uses uv, CPU-only PyTorch, Caddy, and the included `pavescan.service` systemd unit. The service runs `app/dashboard.py` on loopback, restarts after failure, and is enabled for boot. `dryrun.sh` checks paths, pins, service/install agreement, and optional downloads before a server exists; `smoke.sh` is the post-install gate. The kit has passed repository dry-run checks, not a real-server smoke and reboot test. (Source: `deploy/vps/README.md`; `deploy/vps/pavescan.service`; `deploy/vps/dryrun.sh`; `deploy/vps/smoke.sh`.)

## Ensemble routing

Four ensemble versions are defined. V1 pairs both original models. V2 replaces only the segmentation model. V3 pairs the newer segmentation model with the newer RDD detector. V4, labelled "Best of Both" in the code comments, combines the newer segmentation model with both RDD detectors. Overlapping detections use highest-confidence IoU deduplication by default. `auto` resolves to V4 and skips missing slots; it falls back to the older segmentation model when needed. (Source: `src/detection/model.py:28-43,209-231,1167-1232`.)

Inference can enable SAHI tiling for small objects and TTA through the model's augmented inference path. Weighted Box Fusion is an alternative to default IoU deduplication; it averages overlapping boxes by confidence and then recovers metadata from the closest original detection. (Source: `src/detection/model.py:820-965,1167-1232`.)

The COCO-pretrained `FALLBACK_MODEL`, `yolov8n-seg.pt`, belongs only to the single-model `load_model` path. That loader checks an explicit path and then all four `CUSTOM_MODELS` entries, including both RDD detectors. It reaches the fallback only when none of those custom artifacts is present. It uses a local fallback file if available or asks Ultralytics to load it by name, which can trigger a runtime download. (Source: `src/detection/model.py:20-46,156-176`.)

`load_ensemble_models(version="auto")` never uses `FALLBACK_MODEL`. It starts from the V4 slot map, substitutes the V1 segmentation artifact if V2 segmentation is absent, and skips any remaining missing slots. The COCO fallback is also absent from the pinned fetch manifest. (Source: `src/detection/model.py:226-252`; `scripts/fetch_weights.py:19-40`.)
