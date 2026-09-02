# Technical documentation

These documents describe the current implementation and its measured limits. They are not a product brief.

- [Architecture](architecture.md): end-to-end photo and dashcam pipelines, including GPS recovery, inference, deduplication, OpenStreetMap street matching, scoring, reporting, and GIS export.
- [Methodology](methodology.md): how PaveScan currently produces severity, segment PCI, and network PCI, including its departure from ASTM D6433.
- [Data provenance](data-provenance.md): training sources, real capture, blind-rating and proxy evidence, licensing, and privacy decisions.
- [Limitations](limitations.md): measurements that are not field PCI ground truth, known failure modes, and unbuilt scope.
- [City data request](city-data-request.md): draft request for segment-level municipal condition data needed for validation.
- [VPS deployment](../deploy/vps/README.md): the Ubuntu 24.04 install kit, systemd unit, dry-run preflight, and post-install smoke gate. The kit has not yet passed its smoke and reboot gates on a real server.

## Current output surfaces

- For an opened video scan, OSMnx matches located frames to drivable OpenStreetMap edges. Six committed GraphML files under `data/osm_cache/` let the bundled demo resolve its streets without an Overpass fetch. Matching failures fall back to chainage labels.
- The Report page displays per-street PCI rows cut at street changes and recording breaks. It exposes GeoJSON point, CSV table, and GeoPackage downloads after the user prepares a GIS export.
- The Evidence & limits page at `app/pages/6_Evidence.py` renders numbers from committed artifacts only; it does not rerun the analyses. Its blind-rating protocol is in `src/validation/blind_rating.py`, and the Phase 1 result is in `data/validation/blind_rating/result_phase1.json`.

On 31 blind-rated 100 m segments from one drive, Spearman +0.41 with a single model-vision rater (95% CI −0.04 to +0.71); did not meet the pre-registered bar. Rank agreement, not PCI accuracy.

## Model cards

- [Crack segmentation V1](model-cards/crack-segmentation-v1.md)
- [Crack segmentation V2](model-cards/crack-segmentation-v2.md)
- [RDD2022 detector V1](model-cards/rdd2022-detector-v1.md)
- [RDD2022 detector V2](model-cards/rdd2022-detector-v2.md)
- [Road-surface gating](model-cards/road-surface-gating.md)
- [Shadow judge](model-cards/shadow-judge.md)
- [Manhole judge](model-cards/manhole-judge.md)
- [Pothole judge](model-cards/pothole-judge.md): trained and evaluated, then rejected for domain-transfer failure; no weights ship, so detections remain "suspected pothole," never confirmed.

