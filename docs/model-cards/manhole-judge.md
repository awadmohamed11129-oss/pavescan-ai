# Manhole judge

## Purpose

`manhole_judge.pt` classifies detections that may be manholes, grates, or utility covers. A suspect remains visible with a "possible manhole" label. Its original confidence is preserved and its displayed confidence is multiplied by 0.5. Reports exclude suspects from PCI because a cover is infrastructure, not pavement damage. (Source: `src/detection/manhole_filter.py:1-23,117-118`; `src/reporting/generator.py:445-450`.)

## Artifact and architecture

The TorchScript artifact is 139,820 bytes. The installed model uses padded 64 by 64 crops. It is a small binary CNN with three convolution stages, adaptive average pooling, and a binary head. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-TC-codex-LEDGER.md:112-113`, dated 2026-08-23; `src/detection/manhole_filter.py:72-88`; `scripts/train_manhole_judge.py:335-355`.)

## Training data

The frozen benchmark contains 14 hand-labelled cover sightings from the reference scan. Two were held out in the original recipe. The broader training review covered 434 real detection crops and added synthetic covers, cracks, blobs, shadows, and plain-road negatives rendered on the scan's own road imagery. The exact post-augmentation item count is not preserved and is unavailable. (Source: `C:\Garage\civil-drone\HANDOFF.md:40-44`, dated 2026-08-20; `scripts/train_manhole_judge.py:9-25,66-90,440-577`.)

## Evaluation and threshold

The operating threshold is 0.80. On the frozen full-scan benchmark, the shipped judge flagged 8 of 14 verified cover sightings. It flagged zero among the 598 detections then treated as non-covers. The worst real-damage score was 0.731. The later fifteenth-sighting reclassification is documented separately below and does not silently rewrite this frozen result. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:18-20,26-60`, dated 2026-08-23.)

The 8/14 result is a measured ceiling for the shipped data and crop, not an untried tuning gap. Formal G2 covered E0 through E8, each evaluated across seeds 42, 43, and 44. It failed the ship gate, so no new weights were released. The zero-damage-false-positive frontier remained 8/14 for the reproducible candidates. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:14-22,113-131,159-189`, dated 2026-08-23.)

Mirror TTA and the later E9 and E10 checks were auxiliary to formal G2. The mirror check preserved recall but reduced margin, and the later wide-crop work did not clear the zero-false-positive ship gate. The ledger's E10 summary and later frontier table use different seed scopes, so this card does not assert an exact E10 seed count. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:129-144,167-180,191-199`, dated 2026-08-23.)

## Current known-sighting inventory

The frozen benchmark is not the full current inventory. A later frame-by-frame review identified a fifteenth known sighting at score 0.775. It had been misfiled as a cast-shadow false positive. It is the same physical hatched cover seen one frame before a benchmark sighting that scored 0.957 and flagged. The 0.80 threshold basis is unchanged because the 0.775 item was already excluded from the real-damage denominator. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:47-60`, dated 2026-08-23.)

Current deduplication propagates a cover flag across all sightings of one clustered object. That transport fix prevents the flagged later view from being lost in reporting. It does not turn the 0.775 sighting into a model hit and does not raise per-sighting recall. (Source: `src/video/dedup.py:17-31,66-106`; `C:\Garage\civil-drone\HANDOFF.md:61-66`, dated 2026-08-23.)

## Why the heuristic is not a fallback

The heuristic-only blend was measured as non-separating. A real crack scored 0.88 while a confirmed manhole scored 0.80, so no threshold orders those examples correctly. The heuristic remains a candidate proposer, but flagging requires the CNN. (Source: `src/detection/manhole_filter.py:14-28`; `C:\Garage\civil-drone\HANDOFF.md:26-29`, dated 2026-08-23.)

## Known limits

- The six frozen-benchmark misses are grazing-angle covers with aspect ratios from 4:1 to 10:1. At the installed crop size, their mottled interiors resemble faint transverse cracks. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:62-74,182-186`, dated 2026-08-23.)
- One frozen-benchmark cover is rejected by the physical elongation pre-gate before the CNN runs. Relaxing that guard would also admit thin cracks, so it remains. The training-only ceiling was therefore 13/14. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:64-68`, dated 2026-08-23.)
- The frozen result is 8/14, but the current known inventory contains the later fifteenth sighting described above. These denominators must not be merged silently. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:31-60`, dated 2026-08-23.)
- A missed cover can still count in PCI unless another sighting of the same physical object is flagged and merged. (Source: `src/video/dedup.py:78-91`; `src/reporting/generator.py:445-450`.)
- More synthetic tuning did not improve the zero-false-positive frontier. The recorded next data lever is more real labelled covers from other clips. (Source: `C:\Garage\civil-drone\goals\active\2026-08-23-manhole-v2-LEDGER.md:176-189`, dated 2026-08-23.)
