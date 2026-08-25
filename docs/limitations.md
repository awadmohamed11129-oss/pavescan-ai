# Limitations

## PCI is not validated yet

PaveScan has no validated correlation against ground-truth segment PCI. The matching and statistics tooling exists under `src/validation/`, and `scripts/correlate_scan.py` runs end to end. The current real scan produced no usable class pairs. The blocker is new footage through the planned route, not missing correlation code. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:133-151,159-163`, dated 2026-08-23.)

The planned drive covers 50 selected blocks and remains undriven. Until it is captured and compared, the central claim that PaveScan ranks pavement condition usefully is open. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:238-242`, dated 2026-08-23.)

## PCI depends on an estimated distress extent

This limitation replaced an earlier one. Until 2026-08-23 the scorer summed unnormalised per-defect deducts, so the score moved with the reporting segment length: the same demo detections read 89 at 25 m, 68 at 100 m and 37 at 300 m -- a 52-point swing from a display control. The density scorer, now the default, scores a fixed sample-unit grid and reads 85 "Good" at every length from 25 m to 500 m, spread 0. (Source: measured 2026-08-23 against the current demo assets.)

What remains is a real and smaller dependency. Distress extent per detection is estimated from detection geometry rather than measured on the ground. Varying that assumption between half and double moves network PCI from 90 to 78, a 12-point range. Sample-unit length across the whole ASTM band moves it 1 point; assumed lane width from 3.0 to 4.0 m moves it 3. That assumption is stated rather than hidden, which the segment-length control was not.

The extents were not calibrated to reproduce the previous number, so the level shift from 68 to 85 is a real change of method and not a tuning result. Older reports, screenshots and any figure recorded before 2026-08-23 came from the legacy scorer, which is still reachable as `method="legacy"`.

See [Methodology](methodology.md) for the exact departure from ASTM D6433. This is D6433-informed, not a certified D6433 survey.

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

## Pothole priority is a suspicion, not a finding

A pothole detection no classifier has confirmed is reported as URGENT, worded as a suspected pothole needing field verification, rather than as a CRITICAL emergency. Nothing sets `pothole_confirmed` yet, so on current builds the confirmed-pothole count is zero and every pothole on a scan is a suspicion. The tier still overstates nothing, but it also cannot tell a real pothole from a transverse crack: measured on the bundled demo scan, pothole-class confidence ran 0.064 to 0.295, and the two genuine potholes available for comparison scored 0.220 and 0.248 - inside the same band, so no confidence or aspect-ratio threshold separates them. Recall is preserved deliberately: nothing is dropped, it is queued for a person to look at. (Source: `src/detection/model.py:522-606`.)

## Planned scope is not implemented scope

Module 2 remains unbuilt. It includes orthomosaic processing, click-to-measure tools, and before-and-after comparison. The custom drone build is shelved; capture shifted to phone and dashcam imagery. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:136-137`, dated 2026-08-23.)

PaveScan should therefore be read as a pavement-imagery prototype with an operating evidence trail. It is not a calibrated survey instrument and should not replace a qualified pavement engineer's field inspection.
