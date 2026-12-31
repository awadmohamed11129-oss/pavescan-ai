# Methodology

PaveScan produces a pavement score from model detections. The result is ASTM D6433-informed. It is not a compliant ASTM D6433 survey. (Source: `src/reporting/generator.py:33-35,76-119`; `src/validation/stats.py:45-51`.)

## From detections to severity

Each detection receives a severity score from several signals: detected area, mask-derived width when a mask exists, defect-class risk, and confidence. Detection-only models omit the width term. Structural classes receive a minimum-severity floor when confidence is high enough. (Source: `src/detection/model.py:412-506`.)

Width is estimated from the shorter side of the largest contour's rotated rectangle. The value is in pixels. It is not a physical crack-width measurement. (Source: `src/detection/model.py:278-301`.)

Safety priority is a separate rule set. Rule 1 puts potholes at the head of the ladder, but splits on evidence. A detection the trained pothole classifier confirms (`pothole_confirmed`) is CRITICAL. Any other Pothole or D40 detection is URGENT and is reported as a suspected pothole for field verification within 48 hours, because detector confidence for this class is low and a transverse crack or sealed seam reads like one. A detection the cover classifier flags as a manhole or utility cover skips the pothole rule and is graded on severity like any other defect. Rules 2 to 7 are unchanged. (Source: `src/detection/model.py:522-606`.)

## Deduplication and false-positive controls

Road-surface gating runs before classification. It can remove detections outside a trustworthy road mask. It fails open when the scene is unsuitable. (Source: `src/detection/road_gating.py:1-15,138-181`.)

The shadow judge records a score but has flagged nothing by default since 2026-12-31, because it was calling real cracks shadows. The manhole judge also flags rather than deletes, but the report removes manhole suspects before summaries and PCI because covers are infrastructure. (Source: `src/detection/shadow_filter.py:3-13,405-434`; `src/detection/manhole_filter.py:3-23`; `src/reporting/generator.py:445-450,481-493`.)

For video, union-find deduplication collapses nearby same-class sightings into unique defects. Judge flags are propagated across all sightings in a cluster. (Source: `src/video/dedup.py:1-7,45-106`.)

## Current PCI calculation

Since 2026-08-23 the default scorer is density-based. `segment_pci(..., method="density")` tiles the driven route into fixed sample units of roughly 224 m2, computes distress density per unit, converts density to deduct values and a Corrected Deduct Value using curves digitised from the ASTM D6433 / TM 5-623 chain, and reports each reporting segment as the overlap-weighted mean of the units it covers. (Source: `src/reporting/pci.py`, `src/reporting/segments.py:108-233`.)

Because the sample-unit grid is derived from route length alone, it does not depend on the reporting segment length. Measured on the demo scan, network PCI reads 83 "Satisfactory" at every segment length from 25 m to 500 m: a spread of 0 points. (Source: measured 2026-08-23 against the current demo assets.)

### The previous scorer, and why it was replaced

`compute_pci_score` maps each class and severity to a fixed deduct, sorts those deducts and applies a diminishing factor that starts at full value and declines by 0.08 per additional defect with a floor of 0.20. PCI is then `100 - total_deduct`, clipped to its valid range. (Source: `src/reporting/pci.py:77-118`.)

This resembles the language of deduct values and corrected deduct values, but it departs from ASTM D6433 in a load-bearing way. It does not compute distress quantity or density over a fixed sample-unit area; it sums a per-defect penalty. More detections in a longer segment therefore create more deduct, even when the underlying road data is unchanged. (Source: `src/validation/stats.py:43-51`.)

The effect was measured on the demo scan: 89 "Good" at 25 m, 68 "Fair" at 100 m, 37 "Very Poor" at 300 m, 22 at 500 m. That is a 52-point swing across 25-300 m and 67 across 25-500 m, on identical detections. An earlier version of this file quoted 88 / 66 / 20; those figures predated the demo rescan and were already stale when written. (Source: measured 2026-08-23 against the current demo assets.)

The legacy scorer is still present and unchanged, reachable as `method="legacy"`. It is what the numbers in older reports and screenshots came from.

### What the new number costs

Density trades a 52-point arbitrary control for a disclosed assumption. Distress extent per detection is estimated from detection geometry, not measured on the ground; varying that assumption between half and double moves network PCI from 90 to 78, a 12-point range. Sample-unit length across the whole ASTM band moves it 1 point, and assumed lane width from 3.0 to 4.0 m moves it 3.

The extents were deliberately **not** calibrated to reproduce the old 68. That number is not a measurement -- the same scorer returns 89 at 25 m and 37 at 300 m -- so tuning the new scorer to match it would anchor it to noise and would look like tuning to a target.

## Route segmentation

Video scans are scored in fixed-length route bins. The default is 100 m. The Report control allows 25 m through 1000 m. (Source: `src/reporting/segments.py:16`; `app/pages/4_Report.py:56-64`.)

Chainage follows the ordered frame coordinates. A consecutive-frame jump greater than 50 m is treated as a break between clips and adds no road length. This is called a gap stitch in the project records. (Source: `src/reporting/segments.py:18-44`.)

The stitch matters. Before it existed, naive Haversine accumulation read 25.2 km on a drive whose speed-integrated dashcam odometer was 3,489 m. The corrected path scores 3,571 m as 38 reporting segments at the 100 m default and 55 fixed sample units, with no sample unit crossing a clip seam. (Source: `goals/active/2026-08-28-lane-b-LEDGER.md`, B-Phase 5 before/after table; commit `8fc0858`, dated 2026-09-01; merged on master at `a1a3dc1`.)

Defects are assigned from their representative frame's chainage. If that frame cannot be found, the nearest located frame is used. A defect with no usable coordinate is left unplaced rather than assigned to an invented location. Network PCI is the length-weighted mean of the segment scores. (Source: `src/reporting/segments.py:54-124`.)

## Pre-registered validation length

The validation module fixes `PROTOCOL_SEGMENT_LEN_M` at 100.0. The value was recorded on 2026-08-23 before any ground-truth pair existed. (Source: `src/validation/stats.py:43-64`.)

That pre-registration closes a researcher degree of freedom. The Report knob can materially change the score. Choosing a length after seeing the ground truth would let the analyst select the most favourable correlation. The validation script instead fixes the primary analysis length in advance and exposes other lengths only as sensitivity checks. (Source: `src/validation/stats.py:45-64`.)

## Interpretation

PCI values no longer depend on the reporting configuration, but they do depend on the extent assumption described above. They should not be treated as ASTM D6433-equivalent condition measurements: distress quantities are estimated from imagery, not measured by a walking survey. No validated correlation against a consultant or municipal segment PCI exists yet. See [Limitations](limitations.md) and [Data provenance](data-provenance.md). (Source: `August 23 correlation-test evidence record`, dated 2026-08-23.)
