# Methodology

PaveScan produces a pavement score from model detections. The result is ASTM D6433-informed. It is not a compliant ASTM D6433 survey. (Source: `src/reporting/generator.py:33-35,76-119`; `src/validation/stats.py:45-51`.)

## From detections to severity

Each detection receives a severity score from several signals: detected area, mask-derived width when a mask exists, defect-class risk, and confidence. Detection-only models omit the width term. Structural classes receive a minimum-severity floor when confidence is high enough. (Source: `src/detection/model.py:412-506`.)

Width is estimated from the shorter side of the largest contour's rotated rectangle. The value is in pixels. It is not a physical crack-width measurement. (Source: `src/detection/model.py:278-301`.)

Safety priority is a separate rule set. Rule 1 sends every Pothole or D40 detection to CRITICAL. It has no confidence gate. This is deliberately conservative, but it can promote a low-confidence false positive to the highest repair priority. (Source: `src/detection/model.py:545-573`.)

## Deduplication and false-positive controls

Road-surface gating runs before classification. It can remove detections outside a trustworthy road mask. It fails open when the scene is unsuitable. (Source: `src/detection/road_gating.py:1-15,138-181`.)

The shadow judge flags and downgrades detections but does not remove them. Shadow suspects remain part of scoring. The manhole judge also flags rather than deletes, but the report removes manhole suspects before summaries and PCI because covers are infrastructure. (Source: `src/detection/shadow_filter.py:3-13,405-434`; `src/detection/manhole_filter.py:3-23`; `src/reporting/generator.py:445-450,481-493`.)

For video, union-find deduplication collapses nearby same-class sightings into unique defects. Judge flags are propagated across all sightings in a cluster. (Source: `src/video/dedup.py:1-7,45-106`.)

## Current PCI calculation

`compute_pci_score` maps each class and severity to a fixed deduct. It sorts those deducts and applies a simple diminishing factor. The factor starts at full value and declines by 0.08 per additional defect, with a floor of 0.20. PCI is then `100 - total_deduct`, clipped to its valid range. (Source: `src/reporting/generator.py:33-60,76-121`.)

This resembles the language of deduct values and corrected deduct values, but it departs from ASTM D6433 in a load-bearing way. It does not compute distress quantity or density over a fixed sample-unit area. It sums a per-defect penalty. More detections in a longer segment therefore create more deduct, even when the underlying road data is unchanged. (Source: `src/validation/stats.py:43-51`.)

The effect has been measured on the demo scan. A 25 m segment setting produced PCI 88, rated Good. A 100 m setting produced PCI 66, rated Fair. A 500 m setting produced PCI 20, rated Very Poor. That is a 68-point swing on identical detections. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:176-183`, dated 2026-08-23.)

A density-based scorer is in progress in a separate workstream. This document describes the scorer currently present in `generator.py`. It makes no claim about the replacement's result. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:64-69`, dated 2026-08-23.)

## Route segmentation

Video scans are scored in fixed-length route bins. The default is 100 m. The Report control allows 25 m through 1000 m. (Source: `src/reporting/segments.py:16`; `app/pages/4_Report.py:56-64`.)

Chainage follows the ordered frame coordinates. A consecutive-frame jump greater than 50 m is treated as a break between clips and adds no road length. This is called a gap stitch in the project records. (Source: `src/reporting/segments.py:18-44`.)

The stitch matters. Before it existed, naive Haversine accumulation read 25.2 km on a drive whose integrated length was 3.5 km. The corrected path produced 36 nominal 100 m segments, approximately 3.6 km. (Source: `C:\Garage\civil-drone\HANDOFF-dashcam.md:265-268`, dated 2026-08-19.)

Defects are assigned from their representative frame's chainage. If that frame cannot be found, the nearest located frame is used. A defect with no usable coordinate is left unplaced rather than assigned to an invented location. Network PCI is the length-weighted mean of the segment scores. (Source: `src/reporting/segments.py:54-124`.)

## Pre-registered validation length

The validation module fixes `PROTOCOL_SEGMENT_LEN_M` at 100.0. The value was recorded on 2026-08-23 before any ground-truth pair existed. (Source: `src/validation/stats.py:43-64`.)

That pre-registration closes a researcher degree of freedom. The Report knob can materially change the score. Choosing a length after seeing the ground truth would let the analyst select the most favourable correlation. The validation script instead fixes the primary analysis length in advance and exposes other lengths only as sensitivity checks. (Source: `src/validation/stats.py:45-64`.)

## Interpretation

Current PCI values can rank sections only under a fixed configuration. They should not be treated as ASTM D6433-equivalent condition measurements. No validated correlation against a consultant or municipal segment PCI exists yet. See [Limitations](limitations.md) and [Data provenance](data-provenance.md). (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:133-163`, dated 2026-08-23.)
