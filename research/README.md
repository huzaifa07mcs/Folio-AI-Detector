# Research archive

The public beta runs with the English model in [model](../model). The research names 3.5 and 3.7 identify earlier local experiments and do not follow the public release numbering.

- [Legacy notes](legacy.md) describe the 3.5 multilingual stack. Its optional importer requires an existing trusted model archive. The importer populates legacy artifact paths and does not change the beta's active scorer.
- [Legacy scoring service](legacy_service.py) records the previous inference path. The current frontend is designed for the public English backend.
- [Training experiment](train37.py) and [supplement](supplement.py) show additional classifiers and score adjustment. They depend on private prepared splits, previous numeric files and the original workspace layout. They are included for code review.
- [Preview audit](preview-audit.md) records results and limitations of that experiment. None of those rates describe the beta.

The private workspace, datasets, pretrained research weights and generated caches are excluded. Only the [public training path](../docs/MODEL_CARD.md) is supported from a fresh checkout.
