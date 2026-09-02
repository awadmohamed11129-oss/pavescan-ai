# Technical documentation

These documents describe the current implementation and its measured limits. They are not a product brief.

- [Architecture](architecture.md): end-to-end photo and dashcam pipelines, including GPS recovery, inference, deduplication, scoring, and reporting.
- [Methodology](methodology.md): how PaveScan currently produces severity, segment PCI, and network PCI, including its departure from ASTM D6433.
- [Data provenance](data-provenance.md): training sources, real capture, validation proxy data, licensing, and privacy decisions.
- [Limitations](limitations.md): unvalidated claims, known failure modes, and unbuilt scope.
- [City data request](city-data-request.md): draft request for segment-level municipal condition data needed for validation.

## Model cards

- [Crack segmentation V1](model-cards/crack-segmentation-v1.md)
- [Crack segmentation V2](model-cards/crack-segmentation-v2.md)
- [RDD2022 detector V1](model-cards/rdd2022-detector-v1.md)
- [RDD2022 detector V2](model-cards/rdd2022-detector-v2.md)
- [Road-surface gating](model-cards/road-surface-gating.md)
- [Shadow judge](model-cards/shadow-judge.md)
- [Manhole judge](model-cards/manhole-judge.md)
- [Pothole judge](model-cards/pothole-judge.md): trained and evaluated, then rejected for domain-transfer failure; no weights ship, so detections remain "suspected pothole," never confirmed.

