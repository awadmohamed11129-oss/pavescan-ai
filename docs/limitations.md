# Limitations

## PCI is not validated yet

PaveScan has no validated correlation against ground-truth segment PCI. The matching and statistics tooling exists under `src/validation/`, and `scripts/correlate_scan.py` runs end to end. The current real scan produced no usable class pairs. The blocker is new footage through the planned route, not missing correlation code. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:133-151,159-163`, dated 2026-08-23.)

The planned drive covers 50 selected blocks and remains undriven. Until it is captured and compared, the central claim that PaveScan ranks pavement condition usefully is open. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:238-242`, dated 2026-08-23.)

## PCI changes with segment scale

The current scorer sums unnormalised per-defect deducts. It does not normalise distress by sample-unit area. The same demo detections produced PCI 88 at 25 m, PCI 66 at 100 m, and PCI 20 at 500 m. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:176-183`, dated 2026-08-23.)

See [Methodology](methodology.md) for the exact departure from ASTM D6433. A density-based replacement is in progress, but no result is claimed here. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:64-69`, dated 2026-08-23.)

## Width is not a physical measurement

Crack width is estimated in pixels from a segmentation mask. There is no reference-length calibration that converts the value to millimetres. Camera height, field of view, and distance to the pavement can therefore change severity for the same physical crack. (Source: `src/detection/model.py:278-301`; `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:128`, dated 2026-08-23.)

## Manhole recall is limited

The frozen manhole benchmark flagged 8 of 14 verified cover sightings. Six benchmark sightings were below the operating threshold. A later review identified a fifteenth known sighting that had been misfiled as a non-cover; it scored 0.775, below the 0.80 threshold. The historical 8/14 result is therefore not the full current known-sighting inventory. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:18-20,31-60`, dated 2026-08-23.)

Some missed covers can still count as pavement damage. When another frame of the same physical cover is flagged, current deduplication propagates the flag across the cluster and the report excludes it. That transport behavior does not improve the judge's per-sighting recall. (Source: `src/video/dedup.py:66-106`; `src/reporting/generator.py:445-450`.)

The measured zero-damage-false-positive frontier remained 8/14 in the formal retraining round. This is treated as a ceiling for the shipped crop and data, not an untried threshold tweak. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:159-189`, dated 2026-08-23.)

## Distress coverage is narrow

The RDD detectors distinguish four road-damage classes: longitudinal crack, transverse crack, alligator crack, and pothole. The segmentation models add a generic crack class, not new ASTM distress categories. The statement that this covers about four of roughly nineteen ASTM asphalt distress types is an **UNVERIFIED PLANNING ESTIMATE**, not a measured inventory in the permitted evidence. (Source: `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\2026-08-02-B2-LEDGER.md:50-53`, dated 2026-08-02; planning estimate: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:134`, dated 2026-08-23.)

## Capture domain is narrow

The current evidence is a small set of Toronto dashcam clips. Snow, rain, night scenes, extreme close-ups, and different mounting geometry are not comprehensively validated. The roughly five-month Ontario winter capture constraint is an **UNVERIFIED PLANNING ESTIMATE**, not a measured operating window in the permitted evidence. (Source: `C:\Garage\civil-drone\HANDOFF-dashcam.md:89-91`, dated 2026-08-16; planning estimate: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:135`, dated 2026-08-23.)

## False-positive controls fail open

Road gating and the judges are designed to keep detections when their supporting model is absent or unreliable. This avoids silent deletion of possible damage, but it also means off-road objects, shadows, and utility covers can return to the damage stream when a support model cannot run. (Source: `src/detection/road_gating.py:7-14`; `src/detection/manhole_filter.py:145-164`; `src/detection/shadow_filter.py:108-134`.)

## Safety priority can overstate urgency

Every Pothole or D40 detection is classified CRITICAL before any confidence condition is considered. This protects recall for genuine hazards, but it can inflate the critical count when the detector produces a pothole false positive. (Source: `src/detection/model.py:545-573`.)

## Planned scope is not implemented scope

Module 2 remains unbuilt. It includes orthomosaic processing, click-to-measure tools, and before-and-after comparison. The custom drone build is shelved; capture shifted to phone and dashcam imagery. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:136-137`, dated 2026-08-23.)

PaveScan should therefore be read as a pavement-imagery prototype with an operating evidence trail. It is not a calibrated survey instrument and should not replace a qualified pavement engineer's field inspection.
