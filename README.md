# Pose Estimation From Scratch

A 28-day project: a lightweight 17-keypoint (COCO) top-down human pose estimator, trained from random
initialization in PyTorch and deployed offline on iPhone via Core ML.

Pipeline: `RGB image -> person crop -> custom CNN backbone -> pose head -> heatmaps -> decoding -> skeleton`

- Status and next step: [docs/PROGRESS.md](docs/PROGRESS.md)
- Curriculum: [docs/ROADMAP.md](docs/ROADMAP.md)
- Engineering decisions: [docs/DECISIONS.md](docs/DECISIONS.md)

Setup, training, and evaluation instructions will be added as each component is built (finalized Day 28).
