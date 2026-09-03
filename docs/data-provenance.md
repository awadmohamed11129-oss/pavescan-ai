# Data provenance

## Training sources

The crack segmentation models use the single-class Crack-Seg dataset. The committed V1 metric record names the dataset and records a validation set of 200 images containing 249 instances. The exact training-split count is unavailable in the permitted local evidence. (Source: `models/metrics_v1_seg.json:1-20`.)

The road-damage detectors use RDD2022. The newer detector was trained on Kaggle from the Japan, India, Czech, United States, and China motorcycle street-level subsets. The exact training-image and class-instance counts are unavailable in the permitted local evidence. (Source: `August 2 RDD2022 training handoff`, dated 2026-08-02.)

Road-surface gating is an ONNX export of NVIDIA's SegFormer-b2 Cityscapes checkpoint. PaveScan did not train that base model. The export uses the checkpoint's road semantic. (Source: `scripts/roadseg_export.py:1-26`; `src/detection/road_gating.py:38-45`.)

The shadow and manhole judges use real detection crops plus synthetic examples rendered onto road imagery. Their cards separate the real labels, held-out data, synthetics, and unrecorded post-augmentation counts. See [Shadow judge](model-cards/shadow-judge.md) and [Manhole judge](model-cards/manhole-judge.md).

## Real capture

The current reference scan uses seven DELLFY M95 `.TS` clips. Earlier planning text said six, but the dated validation handoff and the shipped demo manifest both enumerate seven. This document follows the current evidence. (Source: `August 2026 dashcam evidence record`, dated 2026-08-18; `data/demo/demo_scan/manifest.json:10-81`.)

The controller inventory records five local scan directories. Two are known housekeeping artifacts: one broken scan and one large duplicate. The count is therefore not five independent survey drives. (Source: `August 23 repository-truth audit`, dated 2026-08-23; `August 2026 project handoff`, dated 2026-08-23.)

The shipped demo represents a Toronto drive sampled into 693 frames over 3,571 m of scored route (3.6 km), divided into 38 reporting segments at the 100 m default and 55 fixed sample units. No sample unit crosses a clip seam. Its longitude was recovered primarily from burned-in OSD text. (Source: `goals/active/2026-08-28-lane-b-LEDGER.md`, B-Phase 5 before/after table; commit `8fc0858`, dated 2026-09-01; merged on master at `a1a3dc1`.)

The public demo manifest contains real latitude and longitude values for this route. (Source: `data/demo/demo_scan/manifest.json:82-93`.)

## Validation ground truth and open evidence

The repository includes a pre-registered blind-rating protocol in `src/validation/blind_rating.py` and its recorded Phase 1 result at `data/validation/blind_rating/result_phase1.json`. The Evidence & limits page reads that committed artifact rather than rerunning the analysis. The rater used the same frames as the pipeline, so this is a comparison with a blind second opinion on imagery, not a physical survey of the pavement.

On 31 blind-rated 100 m segments from one drive, Spearman +0.41 with a single model-vision rater (95% CI −0.04 to +0.71); did not meet the pre-registered bar. Rank agreement, not PCI accuracy.

Toronto does not publish segment PCI in its open-data catalogue. PaveScan therefore treats the Road Resurfacing Program and Road Reconstruction Program as condition proxies, not direct PCI truth. The logic asks whether renewed blocks rank above scheduled blocks. (Source: `src/validation/ground_truth.py:1-17`; `src/validation/stats.py:1-22`.)

The cached pull contained 1,978 road blocks covering 436.5 km. The pull included 1,644 resurfacing blocks and 334 reconstruction blocks. (Source: `August 23 correlation-test evidence record`, dated 2026-08-23.)

Neither CKAN package declares its own licence. Both returned `license_id: "notspecified"`. The provenance writer records that fact separately from the portal-wide Open Data Licence. The terms should be confirmed with the City before publishing derived data or results. (Source: `August 23 correlation-test evidence record`, dated 2026-08-23; `src/validation/ground_truth.py:19-24,70-74,174-211`.)

Toronto computes PCI on an ASTM D6433 basis and manages it in StreetSaver, but its CKAN search returned zero datasets for "pavement condition." Ontario Regulation 588/17 requires a network-average PCI, not segment-level publication. These facts explain why the capital-plan proxy is being used. They do not make the proxy equivalent to measured PCI. (Source: `August 23 repository-truth plan`, dated 2026-08-23; `src/validation/ground_truth.py:1-8`.)

The current 3,571 m scored (3.6 km) reference drive has been captured and analysed into 693 frames. The dashcam's speed-integrated odometer records 3,489 m for the same drive, about 3.7% below the scored polyline. The route intersects too little capital-plan proxy data to produce a real validation verdict, and no direct segment-PCI labels are available for it. Separately, the repository contains no labelled real potholes at the deployment dashcam geometry, so the trained pothole-judge candidates were rejected rather than shipped. (Source: `goals/active/2026-08-28-lane-b-LEDGER.md`, B-Phase 5 before/after table; commit `8fc0858`, dated 2026-09-01; merged on master at `a1a3dc1`; `August 23 correlation-test evidence record`; [Pothole judge](model-cards/pothole-judge.md).)

## OpenStreetMap cache

Street attribution reads OpenStreetMap road graphs through OSMnx. Six GraphML files under `data/osm_cache/` are committed for the bundled demo route. Each filename is derived from a rounded run bounding box and the `drive` network type. New routes may add locally fetched Overpass graphs to the same cache. Street names and way identifiers therefore inherit OpenStreetMap's coverage and labelling; they are not municipal centreline records. (Source: `src/mapping/streets.py:65-88,179-246`; `data/osm_cache/`.)

## Privacy decision

The bundled samples are full public-road dashcam frames. They are shipped as captured rather than cropped or blurred. They may contain identifiable faces and licence plates. Mohamad was told that the app and repository are public and chose to keep the frames as-is. This is a documented publishing decision. (Source: `August 22 demo-sample publishing decision`, dated 2026-08-22.)

The full frames and real route create an unresolved privacy risk. PIPEDA is a candidate regime if personal information is handled during commercial activity; the Office of the Privacy Commissioner describes that scope in its [privacy-law guidance](https://www.priv.gc.ca/en/privacy-topics/privacy-laws-in-canada/02_05_d_15/). MFIPPA governs municipal institutions; the Information and Privacy Commissioner of Ontario describes that institutional scope in its [FIPPA and MFIPPA guidance](https://www.ipc.on.ca/en/fippa-mfippa-privacy-organizations). MFIPPA does not automatically apply to this private student repository. Applicability, redaction, route precision, retention, consent, and legal basis require legal or privacy review. This document is not legal advice. (Source: local publishing decision at `August 22 demo-sample publishing decision`, dated 2026-08-22; route evidence at `data/demo/demo_scan/manifest.json:82-93`.)
