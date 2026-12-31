# Shadow judge

> **Switched off by default since 2026-12-31.** The six "real shadows" this judge was trained and graded on turned out, looked at up close, to be real longitudinal cracks. In a blind check by eye of 60 demo findings it had flagged, 41 were clear cracks and 1 was a shadow. Scores are still recorded, nothing is flagged, and the numbers below describe the old evaluation, not proven shadow detection. (Source: `SHADOW_FLAG_THRESHOLD` in `src/detection/shadow_filter.py`.)

## Purpose

`shadow_judge.pt` classifies individual detections as likely cast-shadow false positives. A suspect remains visible with a "possible shadow - review" label. Its original confidence is preserved and its displayed confidence is multiplied by 0.5. Shadow suspects are not excluded from PCI. (Source: `src/detection/shadow_filter.py:3-13,62-63,405-434`; `August 23 repository-truth plan`, dated 2026-08-23.)

## Artifact and architecture

The shipped `state_dict` artifact is 113,267 bytes. The app rebuilds the shared `JudgeNet` architecture and loads those weights for inference; no TorchScript archive ships. It operates on padded 64 by 64 detection crops using three convolution stages, adaptive average pooling, and a binary head. (Source: direct inspection of `models/shadow_judge.pt`; `src/detection/judge_net.py`; `src/detection/shadow_filter.py`; `scripts/train_shadow_judge.py`.)

## Training data

Negative examples came from Crack-Seg training-split detection crops. Additional negatives placed synthetic shadows over real damage so the model would not learn that all shadowed damage is a shadow false positive. Positive examples combined synthetic cast shadows over crack-free road patches with four of six graded real shadow detections. Two real examples were held out. The exact post-augmentation training-item count was not preserved in the ledger and is unavailable. (Source: `scripts/train_shadow_judge.py:6-18`; `August 17 shadow-judge evaluation record`, dated 2026-08-17.)

The untouched evaluation cache contained 659 detections from 113 Crack-Seg test images. Those detections were not used for training. (Source: `August 17 shadow-judge evaluation record`, dated 2026-08-17.)

## Evaluation and threshold

The shipped threshold is 0.95. After the final darkness-gate-first rerun, all six graded real shadows flagged, including both held-out examples. One of 659 evaluation detections also flagged and was manually judged to be a real transverse crack. That is a 0.15% evaluation flag rate, and the flagged crack remained visible for review. (Source: `August 17 shadow-judge evaluation record`, dated 2026-08-17.)

A threshold of 0.997 produced zero flags on the 659-detection evaluation cache, but left only a 0.001 margin over the real-shadow scores. The project chose 0.95 for headroom. (Source: `August 17 shadow-judge evaluation record`, dated 2026-08-17.)

## Known limits

- The real positive set contains six detections from five frames and only two physical shadow scenes in one clip. Generalization to other lighting, roads, and cameras is unmeasured. (Source: `August 17 shadow-judge evaluation record`, dated 2026-08-17.)
- The shipped threshold produced one known real-crack flag in the final evaluation. Flag-only behavior limits the damage, but the reduced confidence can still change severity and priority. (Source: `August 17 shadow-judge evaluation record`, dated 2026-08-17; `src/detection/model.py:1247-1252`.)
- Shadow suspects remain in PCI by design. This avoids suppressing real damage but does not remove shadow false positives from the score. (Source: `August 23 repository-truth plan`, dated 2026-08-23.)
- If the `state_dict` judge is absent or cannot load, `_judge_probability` returns `None` and `score_shadow` continues into the heuristic scorer. The heuristic uses its 0.60 threshold through `flag_suspected_shadows`. An unloadable file also emits a runtime warning. Shadow flagging therefore degrades to heuristics rather than becoming a no-op. (Source: `src/detection/shadow_filter.py:108-160,243-258,405-434`.)

## Evidence discrepancy — RESOLVED 2026-08-23

This card used to note that `src/detection/shadow_filter.py` said two of 659 evaluation detections flagged while the final dated ledger recorded one of 659 after the darkness-gate-first rerun. The card took the ledger's later figure; the code comment was never corrected.

The ledger is right and the comment was stale. Re-measured 2026-08-23 on the merged state (`scripts/eval_shadow_filter.py --evalset`, 113 images, no limit): **659 detections, 1 flagged**, the same image at p=0.996. The comment now reads 1/659 (0.15%), and its "0.002 margin" at 0.997 was stale too — the ledger's 0.001 is correct.

One thing the corrected comment now says that neither source said plainly: that single flag is a **real transverse crack, not a shadow**. It was reviewed on 2026-08-18 and accepted deliberately, because the letter-strict 0/659 at 0.997 leaves only a 0.001 margin over real shadows. So the honest statement of this judge's eval-set behaviour is "reproduces the accepted baseline exactly", not "never fires on real damage" — it fires once, by design, visibly, with confidence halved and the detection never deleted. (Sources: `goals/archive/shadow-fp/2026-08-17-shadow-fp-LEDGER.md:48-55`; re-run 2026-08-23.)
