# Crack segmentation V2

## Purpose

`pavescan_crack_seg_v2.pt` is the newer one-class segmentation model. It supplies generic crack masks to the V2, V3, and V4 ensembles. (Source: `src/detection/model.py:20-23,34-42`.)

## Artifact and architecture

The pinned artifact is 55,993,569 bytes, approximately 56 MB in decimal units. Direct artifact inspection identifies a YOLO11l-seg model with 27,617,459 parameters. Its checkpoint arguments record 50 configured epochs and a 1280-pixel training input. (Source: `scripts/fetch_weights.py:25-28`; `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-LEDGER.md:101-106`, dated 2026-08-23.)

## Training data

The model was trained on Crack-Seg. The exact training-set size is unavailable. A later local validation run paired the V2 weights with the 200-image, 249-instance Crack-Seg validation split. (Source: `C:\Garage\civil-drone\goals\archive\calibration\2026-07-26-calibration-fix-LEDGER.md:15,41`, dated 2026-07-26; `models/metrics_v1_seg.json:8-11`.)

## Evaluation and regression

Box mAP50 was 0.816. Segmentation mAP50 was 0.395. The mask metric regressed from V1's 0.658 to 0.395, a decrease of 0.263 on the reported validation setup. Box performance stayed close to V1's 0.818. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:97`, dated 2026-08-23; V1 source: `models/metrics_v1_seg.json:12,14`.)

There is no committed `metrics_v2_seg.json`. The V2 values were copied from training console output. Box mAP50-95, mask mAP50-95, precision, and recall are unavailable in the committed evidence. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:97`, dated 2026-08-23.)

A later local CPU evaluation used 200 images and 249 instances. It produced box mAP50 0.793 and mask mAP50 0.391. This rerun confirms the weights and dataset pairing. It does not replace the console record of 0.816 and 0.395; the ledger reports the two measurements separately and notes the different execution environment. (Source: `C:\Garage\civil-drone\goals\archive\calibration\2026-07-26-calibration-fix-LEDGER.md:41`, dated 2026-07-26.)

The regression is material. The larger model improved neither the reported box mAP50 nor the mask mAP50. No new experiment is claimed here. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:97`, dated 2026-08-23.)

## Operating threshold

PaveScan's shared production confidence threshold is 0.15. The committed V2 metric record needed to justify a separate operating point does not exist. The app can change the threshold. (Source: `src/detection/model.py:48,1167-1194`; `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:97`, dated 2026-08-23.)

## Known limits

- Segmentation mAP50 is lower than V1's measured value. This is a measured regression, not a formatting issue. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:97`, dated 2026-08-23.)
- Several common validation fields remain unavailable because the V2 JSON artifact is not committed. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-PLAN.md:97`, dated 2026-08-23.)
- The model produces a generic crack class. Specific distress names come from the RDD detectors. (Source: `src/detection/model.py:20-25,76-81`.)
- Width remains a pixel measurement with no reference scale. (Source: `src/detection/model.py:278-301`.)

## Ensemble role

V2 pairs this model with the original RDD detector. V3 pairs it with the newer RDD detector. V4 runs it with both detectors and is the target of `auto`. (Source: `src/detection/model.py:28-43,209-231`.)
