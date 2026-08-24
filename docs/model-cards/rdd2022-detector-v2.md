# RDD2022 detector V2

## Purpose

`pavescan_rdd2022_v2.pt` is the newer four-class road-damage detector. It supplies Longitudinal_Crack, Transverse_Crack, Alligator_Crack, and Pothole boxes to V3 and V4. (Source: `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\2026-08-02-B2-LEDGER.md:50-53`, dated 2026-08-02; `src/detection/model.py:34-42`.)

## Artifact and architecture

The pinned artifact is 51,193,369 bytes, approximately 51 MB in decimal units. It is a YOLO11-large detection model. The training specification used 640-pixel inputs. (Source: `scripts/fetch_weights.py:33-36`; `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\HANDOFF-B2.md:10-14`, dated 2026-08-02.)

## Training data

Training ran on Kaggle using the RDD2022 Japan, India, Czech, United States, and China motorcycle street-level subsets. The exact training-image and class-instance counts are unavailable in the permitted local evidence. (Source: `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\HANDOFF-B2.md:10-14`, dated 2026-08-02.)

## Evaluation

Training completed 50 of 50 epochs. The reported validation mAP50 was 0.398. This is a training-run validation metric, not a Toronto field-accuracy estimate. (Source: `C:\Garage\civil-drone\HANDOFF-dashcam.md:4-6`, dated 2026-08-23.)

No per-class final metric artifact was found in the committed repository. Per-class precision, recall, and AP are unavailable.

## Operating threshold

PaveScan uses the shared application threshold of 0.15. The evidence does not show a detector-specific calibration of that operating point. Low-threshold experiments on real imagery increased detections but also flooded false positives, so low confidence remains an exploration setting. (Source: `src/detection/model.py:48,1167-1218`; `C:\Garage\civil-drone\HANDOFF-dashcam.md:47-49`, dated 2026-08-16.)

## Known limits

- The 0.398 mAP50 is modest and comes from the RDD2022 validation domain. Cross-domain accuracy on Toronto roads is unmeasured. (Source: `C:\Garage\civil-drone\HANDOFF-dashcam.md:4-6`, dated 2026-08-23.)
- At epoch 31, water-filled potholes produced zero detections across the tested configurations. That result describes the development checkpoint, not a re-evaluation of the final epoch-50 weights. (Source: `C:\Garage\civil-drone\HANDOFF-dashcam.md:55-60,89-93`, dated 2026-08-16.)
- The model is detection-only. It cannot provide crack masks or a mask-derived width term. (Source: `C:\Garage\civil-drone\goals\archive\rdd2022-landing-pad\HANDOFF-B2.md:10-14`, dated 2026-08-02; `src/detection/model.py:458-470`.)

## Ensemble role

V3 combines this detector with Crack Segmentation V2. V4 combines it with that segmentation model and the original RDD detector. V4 is the `auto` target. (Source: `src/detection/model.py:28-43,209-231`.)
