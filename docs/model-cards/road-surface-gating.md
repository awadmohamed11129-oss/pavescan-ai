# Road-surface gating

## Purpose

`roadseg_segformer_b2.onnx` identifies drivable road pixels before defect severity is computed. It suppresses detections on vehicles, sidewalks, curbs, the camera hood, and other off-road regions. It is a gate around the defect models, not a defect detector. (Source: `src/detection/road_gating.py:1-15`; `src/detection/model.py:1238-1246`.)

## Artifact and architecture

The pinned artifact is 112,332,718 bytes, approximately 107 MiB. It is an ONNX export of `nvidia/segformer-b2-finetuned-cityscapes-1024-1024`. PaveScan supplies a fixed 512 by 512 input and reads the Cityscapes road class. (Source: `scripts/fetch_weights.py:37-40`; `scripts/roadseg_export.py:1-26`; `src/detection/road_gating.py:38-45`.)

## Training data

The base checkpoint was trained for Cityscapes semantic segmentation by its upstream publisher. PaveScan did not retrain it. The upstream training-image count is not recorded in this repository and is reported as unavailable here.

## Operating rules and calibration

Gating runs only when the road mask covers more than 10% of the non-hood area. A detection survives when at least 30% of its mask or box overlaps the road. A scene must also contain at least 2% sky; otherwise the gate fails open. These thresholds were measured on the reference dashcam frames and the phone-image evaluation set. (Source: `src/detection/road_gating.py:24-56`.)

The hood mask is auto-calibrated from each clip using persistent horizontal edges. Static scenes, mixed-size batches, and inputs without a trustworthy contour return no hood mask. (Source: `src/detection/hood_calibration.py:1-20,66-71,135-176`.)

## Evaluation

The final phone-image acceptance test kept every legitimate detection on 113 of 113 images. This is a zero-loss gating test. It is not an IoU or semantic-segmentation accuracy metric. (Source: `C:\Garage\civil-drone\goals\archive\road-gating\2026-08-17-road-gating-LEDGER.md:150-173,197-199`, dated 2026-08-17.)

On the reference dashcam work, the chosen SegFormer-b2 model covered 23% to 56% of tested driving frames and 5.4% on the parked-at-building case, which correctly failed open under the then-current full-frame rule. The shipped rule was later expressed as 10% of non-hood area. (Source: `C:\Garage\civil-drone\goals\archive\road-gating\2026-08-17-road-gating-LEDGER.md:126-142,150-160`, dated 2026-08-17; `src/detection/road_gating.py:24-31`.)

## Known limits

- Close-up pavement images can be hallucinated as fragmented road. Before the sky guard, nine detections were removed across eight of 113 evaluation images. Audit found eight real-crack detections across seven close-up images. The remaining `img_street_pothole` removal was correct because its box was beyond the road. The guard now fails open on this close-up domain. (Source: `src/detection/road_gating.py:49-56`; `C:\Garage\civil-drone\goals\archive\road-gating\2026-08-17-road-gating-LEDGER.md:149-161`, dated 2026-08-17.)
- The base model is Cityscapes-derived. Snow, rain, and night coverage are not comprehensively validated. (Source: `C:\Garage\civil-drone\HANDOFF-dashcam.md:89-91`, dated 2026-08-16.)
- The road model can classify the hood and windshield reflection as road. Auto-calibration is therefore required, and one recorded clip retained a small unmasked hood notch. (Source: `C:\Garage\civil-drone\goals\archive\road-gating\2026-08-17-road-gating-LEDGER.md:78-92,135-142`, dated 2026-08-17.)
- Fail-open behavior protects real damage from deletion, but it also restores off-road false positives when the gate cannot establish a trustworthy scene. (Source: `src/detection/road_gating.py:7-14`.)
