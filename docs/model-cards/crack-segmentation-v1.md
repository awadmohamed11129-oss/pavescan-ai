# Crack segmentation V1

## Purpose

`pavescan_crack_seg.pt` is the original one-class crack segmentation model. It supplies a generic `crack` box and pixel mask to the V1 ensemble. The mask is also used for pixel-width and area estimates in severity classification. (Source: `src/detection/model.py:20-25,34-36,278-301`.)

## Artifact and architecture

The pinned artifact is 6,782,260 bytes. It is a YOLOv8n-seg model with 3.26 million parameters. Training used 640-pixel inputs for 50 epochs. (Source: `scripts/fetch_weights.py:19-24`; `models/metrics_v1_seg.json:1-7`.)

## Training data

The dataset is recorded as Crack-Seg. The exact V1 training-split count is unavailable. The committed metric file records a validation set of 200 images and 249 labelled instances. (Source: `models/metrics_v1_seg.json:7-11`.)

## Evaluation

The committed validation results are:

| Metric | Result |
|---|---:|
| Box mAP50 | 0.818 |
| Box mAP50-95 | 0.636 |
| Segmentation mAP50 | 0.658 |
| Segmentation mAP50-95 | 0.226 |
| Box precision | 0.861 |
| Box recall | 0.744 |
| Segmentation precision | 0.773 |
| Segmentation recall | 0.663 |

All values above come from `models/metrics_v1_seg.json:10-18`. The record says evaluation ran on an AMD Ryzen 5 3600 CPU with Ultralytics 8.4.36 on 2026-04-30, using the evaluator's default confidence setting. (Source: `models/metrics_v1_seg.json:19-20`.)

## Operating threshold

PaveScan's shared production confidence threshold is 0.15. It is an application setting, not a model-specific threshold justified by the committed V1 validation record. The app can override it. (Source: `src/detection/model.py:48,1167-1194`.)

## Known limits

- The output class is generic `crack`. It does not identify longitudinal, transverse, or alligator cracking on its own. (Source: `src/detection/model.py:20-25,76-81`.)
- Width remains a pixel estimate. The model has no physical scale calibration. (Source: `src/detection/model.py:278-301`.)
- The documented metrics are dataset validation metrics. No model-specific correlation with field PCI is available. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-correlation-LEDGER.md:159-163`, dated 2026-08-23.)

## Ensemble role

V1 pairs this model with the original RDD2022 detector. If the V2 segmentation artifact is missing, `auto` also falls back to this segmentation model. (Source: `src/detection/model.py:34-43,226-231`.)
