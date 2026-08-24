# RDD2022 detector V1

## Purpose

`pavescan_rdd2022.pt` is the original four-class road-damage detector. Its classes are Longitudinal_Crack, Transverse_Crack, Alligator_Crack, and Pothole. It contributes class-specific boxes to V1, V2, and V4. (Source: `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\2026-08-02-B2-LEDGER.md:50-53`, dated 2026-08-02; `src/detection/model.py:34-42`.)

## Artifact and architecture

The pinned artifact is 6,247,914 bytes, approximately 6.2 MB in decimal units. Direct artifact inspection identifies a YOLOv8n detector with 3,011,628 parameters. Its checkpoint arguments record 30 configured epochs and a 640-pixel input. (Source: `scripts/fetch_weights.py:29-32`; `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-LEDGER.md:107-108`, dated 2026-08-23.)

## Training data

The artifact is the project's original RDD2022 detector. Its checkpoint data argument is `rdd2022_us_czech.yaml`. That argument does not establish exact image, validation, or class-instance counts, so those values remain unavailable. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-LEDGER.md:107-108`, dated 2026-08-23.)

## Evaluation

No committed mAP, precision, or recall artifact was found for this model. Unlabelled old-versus-new comparisons measure disagreement, not accuracy, and are not reported here as detector quality. The project's evaluation design makes that distinction explicitly. (Source: `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\2026-08-02-B2-LEDGER.md:67-72`, dated 2026-08-02.)

## Operating threshold

PaveScan's shared production confidence threshold is 0.15. No model-specific calibration record was found for V1. The app can change the threshold, input resolution, TTA, and SAHI settings. (Source: `src/detection/model.py:48,58-61,1167-1218`.)

## Known limits

On one real 1200 by 1600 Phase A photo, the V1 RDD detector returned no boxes at the tested input sizes except 1600, where it returned one. That is a single-image diagnostic, not a general recall estimate, but it shows a real inactive path at common settings. (Source: `C:\Garage\civil-drone\goals\archive\2026-07-15-task-board\2026-07-15-task5-LEDGER.md:58-64`, dated 2026-07-15.)

The model has boxes but no masks. Severity therefore uses area and class risk without the mask-width term. (Source: `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\2026-08-02-B2-LEDGER.md:57-58`, dated 2026-08-02; `src/detection/model.py:458-470`.)

## Ensemble role

The model remains in V4 because project testing found it stronger on distant dashcam-perspective damage than the newer detector. When both detectors overlap, the default IoU deduplicator keeps the higher-confidence detection. (Source: `src/detection/model.py:28-43,771-798`.)
