# Pothole judge

## Status: NOT SHIPPED

No `models/pothole_judge.pt` exists in this repository. `judge_status()` returns `"absent"`, the Detection page renders its toggle disabled, and nothing ever sets `pothole_confirmed`. Every Pothole-class detection therefore reports as suspected, never confirmed. (Source: `src/detection/pothole_filter.py:97-104`; `app/pages/2_Detection.py:69-76`.)

This card documents a measured negative result. The code path ships; the weights do not. Three trained candidates failed the pre-registered ship rule on every clause, and the failure is large, not marginal. (Source: `August 24 pothole-judge evaluation record`, dated 2026-08-24.)

## Purpose

Before tiering shipped, `classify_safety_priority` Rule 1 sent every Pothole-class detection to CRITICAL with no gate on confidence, severity or size; on the bundled demo scan, that produced 18 CRITICALs and printed "Emergency repair: pothole poses immediate danger to all road users" eighteen times even though none was a pothole. Current Rule 1 sends only `pothole_confirmed is True` to CRITICAL; an unconfirmed detection is URGENT as "Suspected pothole — field-verify within 48 h", and nothing sets `pothole_confirmed` while no judge ships. The judge was intended to earn the emergency sentence back by confirming which Pothole detections are actually potholes. (Source: `src/detection/model.py:556-575`; `August 23 pothole false-positive audit`, dated 2026-08-23.)

## Architecture and crop contract

`JudgeNet` -- three convolution stages, adaptive average pooling, binary head -- is shared with the shadow and manhole judges. Input is a padded square 64x64 BGR crop cut by `shadow_filter.crop_for_judge`, the same function used at training and inference so the two cannot drift. No pothole artifact ships. The rejected experiment candidates were saved as `state_dict` checkpoints, not TorchScript archives. (Source: `src/detection/judge_net.py:28-79`; `src/detection/pothole_filter.py:74-78`; `scripts/train_pothole_judge.py:210-217`.)

The network ends in `AdaptiveAvgPool2d(1)` and so accepts either crop shape, which means a crop/weights mismatch fails silently with plausible scores. `POTHOLE_JUDGE_CROP` records which crop the installed weights expect and must always move with the weights file. (Source: `src/detection/pothole_filter.py:74-78`; `tests/test_pothole_filter.py:207-212`.)

## Polarity: this judge promotes, the other two suppress

`shadow_filter` and `manhole_filter` flag a detection and multiply its confidence by 0.5, so a wrong flag hides real damage. This module never deletes a detection, never touches `confidence`, and only ever reads Pothole/D40 detections. Its silence costs nothing, because an unconfirmed pothole still reports as "suspected pothole -- field-verify". Confirming is the only power it has, so confirming is the only thing it can get wrong. (Source: `src/detection/pothole_filter.py:180-206`; `src/detection/manhole_filter.py:328-358`.)

There is no heuristic fallback and no elongation pre-gate, both deliberate. T6 measured the two obvious hand-built gates as non-separating: the potholes then believed real scored confidence 0.220 and 0.248 with box aspect 1.44 and 2.67, inside the false-positive band on both axes (0.064-0.295, aspect 1.48-3.59). A sliver gate like the manhole judge's would reject exactly what this module exists to confirm. (Source: `August 23 pothole false-positive audit`, dated 2026-08-23; `tests/test_pothole_filter.py:149-157`.)

## Training data

RDD2022, five street-level countries (Japan, India, Czech, United_States, China_MotorBike), fetched by HTTP Range from the figshare release DOI 10.6084/m9.figshare.21431547. D40 boxes are positives; D00, D10 and D20 boxes plus plain-road patches are negatives. 5,993 positive crops and 38,680 negative crops were cut. (Source: `scripts/fetch_rdd2022_crops.py:51-60`; ledger gate B1.)

Not one crop came from the demo scan, the built-in samples, or the 113-image evaluation set. Those are the acceptance set. A SHA256 sweep of 24 acceptance source images against 34,818 dataset images found zero matches. (Source: `scripts/fetch_rdd2022_crops.py:317-352`; ledger gate B1.)

Splits are a hash of the crop filename, fixed before the first training run: 3/5 train, 1/5 validation (chooses the operating threshold), 1/5 holdout (reporting only). (Source: `scripts/pothole_acceptance.py:219-249`.)

## The acceptance set, and why the original ship rule could not be passed

The campaign nominated 7 crops as real potholes: 2 built-in samples and the 5 Pothole-class detections in `reports/eval_old_vs_new_20260817_010353`. All 7 were re-cut and viewed by hand before any model existed. None of the 7 is a pothole. Four are cracks, one is a utility cover, one is block cracking beside an actual pothole the detector never boxed, and one is a duplicate of that last image. (Source: `scripts/pothole_acceptance.py:106-215`; ledger gate B0.)

Two structural defects sit underneath that. `img_street_pothole.png` and `01_street_pothole.jpg` are the same photograph, so the 7 crops cover 6 objects. And `02_dashcam_pothole_manhole.jpg` is byte-identical to the demo scan's `frames/f00172.jpg`, so its box was nominated as a real pothole and simultaneously counted among the 18 false positives; the manhole judge's own hand-label table calls that object a manhole and scores it 0.832. (Source: `scripts/pothole_acceptance.py:23-44`; `scripts/train_manhole_judge.py:69-84`.)

The five evaluation crops were never confirmed potholes. That report states its images "have no ground-truth labels, so level 1 measures detector DISAGREEMENT, not accuracy". (Source: `reports/eval_old_vs_new_20260817_010353/report.md`, dated 2026-08-17.)

## Evaluation

Everything is scored through the deployed path, `pothole_filter.score_pothole`, so the numbers are the numbers the app would produce. T is the smallest cut keeping validation false-confirms at or under 2%, chosen on validation negatives alone. (Source: `scripts/eval_pothole_judge.py:189-200`.)

| judge | T | demo FP@T | worst FP | holdout recall@T | holdout FC@T | nominated@T | zero-FP thr | holdout recall@zeroFP | ship |
|---|---|---|---|---|---|---|---|---|---|
| seed 42 | 0.460 | 14/18 | 0.992 | 0.795 | 0.055 | 4/7 | 0.993 | 0.000 | NO |
| seed 43 | 0.457 | 11/18 | 0.992 | 0.762 | 0.045 | 5/7 | 0.993 | 0.000 | NO |
| seed 44 | 0.515 | 14/18 | 0.998 | 0.757 | 0.030 | 5/7 | 0.999 | 0.000 | NO |

**The zero-false-positive frontier is 0.000 recall on all three seeds.** Pushing the threshold high enough that no demo false positive confirms requires 0.993 to 0.999, and at that cut the judge confirms no real pothole at all. There is no operating point that is both safe and useful. (Source: ledger gate B2.)

At its own operating threshold the judge confirms 11 to 14 of the 18 demo false positives, with worst-case scores of 0.992 to 0.998 -- near-total confidence that a utility cover or transverse crack is a pothole. Running seed 42 over the whole scan confirms 8 Pothole detections, including `f00446` at 0.959 and `f00479` at 0.938, both hand-labelled grates. (Source: ledger gates B2 and B3.)

## Why it failed: domain gap, not a training bug

In its own domain the judge is a reasonable classifier -- 0.757 to 0.795 recall on held-out RDD2022 potholes at 3.0 to 5.5% false-confirm. It collapses on the deployment domain. RDD2022 is roughly 600x600 street-level imagery where a pothole is a compact dark cavity; the demo scan is 2560x1440 forward dashcam where every road feature is compressed into a wide thin grazing-angle smear. The judge learned "dark irregular patch on asphalt", which at that viewing geometry describes a grate, a sealed seam and a transverse crack equally well. More RDD2022 data will not close this. (Source: ledger gate B3.)

## Clause (d): no collateral

Measured, not asserted, over all 693 frames and 613 detections: **0 non-pothole detections were modified**. `confirm_potholes` skips any class outside `{D40, Pothole}` before scoring, so no other class can move priority. (Source: `scripts/eval_pothole_judge.py:365-400`; `src/detection/pothole_filter.py:180-206`; `tests/test_pothole_filter.py:65-74`.)

## What "confirmed" would mean if weights ever ship

Verbatim requirement from the amended ship rule, to appear in this card and in the Detection-page caption: **"confirmed" means appearance-verified against RDD2022 potholes, and dashcam-domain recall is UNMEASURED**, because no labelled dashcam pothole exists to measure it against. (Source: `app/pages/2_Detection.py:371-395`.)

Shipping weights also requires adding `!models/pothole_judge.pt` to `.gitignore`. `models/*.pt` is ignored with explicit escapes for only `shadow_judge.pt` and `manhole_judge.pt`, so without that line the weights would silently never commit. (Source: `.gitignore:11-15`.)

## Known limits

- No labelled dashcam pothole exists anywhere in this repository, so dashcam-domain recall cannot be measured at all. This is the binding blocker for the whole track -- it is a data problem, not a modelling one.
- The demo scan contains no real pothole. A judge that confirms nothing on it is behaving correctly, so the scan can falsify a judge but can never validate one.
- The holdout numbers are capped at 400 crops per arm for runtime. (Source: `scripts/eval_pothole_judge.py:412`.)
- `sample_01_street` contains a genuine pothole that the detector never boxed as Pothole. That is a detector-recall gap, not a judge item, and no judge can fix it.
