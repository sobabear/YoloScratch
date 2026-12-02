# ROADMAP — 28-Day YOLO-Pose-From-Scratch Bootcamp (revised 2026-12-02, D-004)

Legend: **[U]** = user implements personally (code ownership). **[C]** = Claude may scaffold/automate.
Priority: **P0** must implement, **P1** must explain, **P2** deferred until core is done.
Each day: acceptance criteria are binding; once met, stop and move on.

Target system (YOLOv8-pose-style, single class = person, multi-person, user-implemented):
`RGB frame -> letterbox -> backbone (P3/P4/P5) -> neck (FPN/PAN) -> decoupled head -> grid decode -> NMS -> inverse letterbox -> skeletons`
Per grid cell the head predicts: box (4), person score (1), 17 keypoints x (x, y, visibility).
Engineering targets (NOT guaranteed): <5 MB model, ~30 FPS pipeline on iPhone, 17 COCO keypoints, fully offline.
Initial input candidate: 320x320 (final value set from measured throughput, Day 2 / Day 13).

Model versions: **v1** = center-based assignment + IoU-family box loss + BCE score + masked L1 keypoint loss + BCE visibility.
**v2 (Week 3 ablation candidates, pick 1-2)** = OKS keypoint loss (first candidate), TAL assigner, CIoU.
**P2 (deferred):** DFL, mosaic, multi-scale training, multi-person tracking, transformers, distillation.

Priority map:
- P0: tensor shapes, conv, letterbox + box/keypoint coordinate transforms, grid decoding, NMS, label assignment, detection losses, training/validation, overfitting, OKS + COCO keypoint AP, deployment.
- P1: receptive field, BN, residuals, FPN/PAN, LR scheduling, depthwise separable conv, IoU variants (GIoU/CIoU), heatmap vs direct regression (explain-only), domain shift, quantization.

---

## Week 1 — Data pipeline, output encoding/decoding, CV fundamentals
Goal: know exactly how raw images + annotations become training inputs/targets, and how raw predictions become detections.

| Day | Topic | Deliverable | Acceptance criteria |
|---|---|---|---|
| 1 | Landscape: classification vs detection vs segmentation vs pose; top-down vs bottom-up vs single-stage; heatmap vs direct regression (explain-only); COCO-17; YOLO-pose output tensor anatomy; training vs inference pipeline | Hand-drawn end-to-end architecture + output tensor anatomy -> `docs/architecture.md` | Explain pipeline unaided; compute #grid cells and per-cell channels for a given input size; explain why NMS is needed and why no person crop is needed |
| 2 | Env + hardware benchmark: tensors, CPU/MPS/CUDA, placement, GPU sync timing | Env configured; CPU vs MPS benchmark of a small CNN **[C]** | MPS fwd+bwd works; CPU/MPS throughput measured; device selectable (also settles D-002) |
| 3 | COCO: JSON, boxes, keypoints, visibility 0/1/2, person-only subset, splits/leakage | Subset downloaded, parsed, visualized **[C]** | >=20 multi-person examples visualized (boxes + skeletons); explain visibility -> supervision; train/val disjoint; persons-per-image stats |
| 4 | Letterbox + coordinate transforms; Dataset/DataLoader; variable-length targets + collate **[U transforms]** | Custom COCO pose Dataset | Image `3xSxS`, boxes `(N,4)`, keypoints `(N,17,3)` documented; forward/inverse round-trip tests pass; GT aligned after letterbox |
| 5 | Augmentation: flip (+ L/R swap, box flip), scale/translate, color; out-of-frame policy for boxes/keypoints | Synchronized aug | Image, boxes, keypoints stay aligned; L/R swapped; clipping policy consistent |
| 6 | Output encoding/decoding: strides, grid centers, box/keypoint parameterization, NMS from scratch **[U]** | Decode + NMS modules | Synthetic "perfect prediction" built from GT decodes back to GT within tolerance; NMS matches `torchvision.ops.nms` (oracle in tests only) |
| 7 | Review: unit tests, random-batch visualization, failure cases, data-pipeline doc; cumulative review | Tests + doc | **WEEK 1 GATE** |

**Week 1 gate:** pipeline demonstrably correct; user can explain every tensor shape, coordinate system (original / letterboxed / grid / stride), annotation, target and prediction representation.

## Week 2 — Build and train a model from scratch
Goal: design, implement, and train a functional YOLO-pose-style network without pretrained weights.

| Day | Topic | Deliverable | Acceptance criteria |
|---|---|---|---|
| 8 | CNN architecture design: conv, channels, stride, receptive field, P3/P4/P5, why a neck | Paper design | Feature-map dims for 320 input (40/20/10 grids at strides 8/16/32) and param estimates computed by hand |
| 9 | Backbone **[U]**: Conv-BN-SiLU, residual/CSP-style blocks, downsampling | Backbone | Forward passes; P3/P4/P5 shapes match spec; params reported |
| 10 | Neck + decoupled head **[U]**: top-down + bottom-up fusion; box / score / keypoint branches | Neck + head | Per-scale output shapes match spec; early Core ML op-support smoke test of the untrained model (D-002) |
| 11 | Label assignment v1 **[U]**: center-based positives, scale/ambiguity handling | Assigner + overlay visualization | Each GT gets >=1 positive; overlay shows sensible cells; synthetic unit tests pass |
| 12 | Losses v1 **[U]**: box IoU-family, score BCE, masked keypoint L1, visibility BCE, weighting, background dominance | Loss module + gradient tests | Invisible keypoints contribute 0; gradients finite; params update |
| 13 | Training pipeline **[U core loop]** (AdamW, scheduler, checkpoint, seeds, logging [C]) + **overfit test** on 16-32 images, no aug | Train script + overfit run | Decoded + NMS predictions match GT on training images. **No large training until this passes** |
| 14 | Baseline training on a subset sized from measured throughput | Logged run | Record losses, throughput, memory, qualitative skeletons, failure cases, checkpoint info |

**Week 2 gate:** random-init model produces meaningful boxes + skeletons on unseen images. If not, debug/improve the baseline before advanced optimization. Days 15-16 act as buffer if this slips.

## Week 3 — Evaluation, optimization, experimentation
Goal: scientifically improve a detection-pose model.

| Day | Topic | Deliverable |
|---|---|---|
| 15 | Metrics: box IoU, OKS **[U]** cross-checked against pycocotools; official COCO keypoint AP on a stated image subset; precision/recall. Report subset size; do not present subset AP as official val2017 AP | Metrics + tests |
| 16 | Baseline evaluation + categorized failure analysis (occlusion, small/medium/large people, crowds/NMS suppression, L/R confusion, low light, background, domain shift) | `docs/failure_analysis.md` |
| 17 | Lightweight backbone **[U]**: depthwise/pointwise/separable conv, FLOPs/MACs, params vs real latency | Lightweight backbone |
| 18 | Controlled comparison: standard vs depthwise-separable (same split, resolution, budget, aug, eval). Record params, size, compute, train time, AP, latency | Comparison table |
| 19 | Ablation (1-2 only; predict first): OKS keypoint loss (first candidate), TAL assigner, CIoU, input res, aug, LR. One variable at a time; no grid search | Ablation write-up |
| 20 | Larger-scale training: decide MPS vs cloud GPU from measured throughput (estimate throughput, steps, duration, memory, cost first); reproducible config, checkpoint recovery, fixed split | Documented training budget |
| 21 | Final evaluation vs original baseline, lightweight model, optional pretrained YOLOv8n-pose as a clearly separate baseline (document data, resolution, preprocessing, protocol, hardware differences) | Final results |

**Week 3 gate:** user defends the final architecture with experimental evidence, not assumptions.

## Week 4 — Mobile ML deployment and portfolio
Goal: deploy to a real iPhone app and validate end to end.

| Day | Topic | Acceptance / deliverable |
|---|---|---|
| 22 | Core ML conversion: static shapes, supported ops, what lives in the model (raw head outputs) vs Swift (decode + NMS) | Conversion succeeds; raw-output diffs and decoded-detection diffs measured on equivalent inputs |
| 23 | Optimization: FP32 vs FP16, weight compression, quantization where supported; choose by device measurements | Accuracy/latency trade-off table |
| 24 | iOS pipeline: AVFoundation, orientation, letterbox in Swift (mirror of Python), Core ML inference, async frames, backpressure/frame dropping | Working capture -> inference loop |
| 25 | Swift decode + NMS **[U port of Python]**, coordinate mapping back to the camera frame, multi-person skeleton rendering, confidence thresholds | Skeletons align with camera; orientation/mirroring correct; low-confidence joints hideable |
| 26 | Temporal smoothing: raw vs EMA vs One Euro. Multi-person smoothing needs ID association: scope to the most confident/largest person or simple IoU matching (full tracking is P2) | Jitter/lag/responsiveness comparison |
| 27 | Real-device benchmark: model/pre/post/end-to-end latency, P50/P95, FPS, memory, sustained thermal, accuracy across lighting/clothing/background/poses/occlusion | Benchmark report |
| 28 | Portfolio: README, architecture diagram, reproducible training instructions, results, model card, failure analysis, device benchmark, demo video, interview notes, roadmap; **final English technical interview** | User explains project without AI-generated answers |

## Mandatory deliverables
Correct data pipeline · user-written YOLO-pose-style model from random init · decode + NMS · quantitative validation (COCO keypoint AP on a stated protocol) · >=1 controlled architecture comparison · reproducible training · Core ML conversion · working iPhone demo · technical docs.

## Optional (never at the expense of mandatory)
DFL · mosaic · multi-scale training · TAL (if not chosen as the ablation) · tracking · transformers · knowledge distillation · exercise classification · advanced quantization · App Store distribution.

## Daily interview + cumulative review
Each day ends with 3 English interview questions (conceptual, debugging, trade-off). Days 7, 14, 21, 28 include a cumulative review.

## Target mastery at completion
Tensor ops 4 · CNN architecture 3 · Coordinate transforms (letterbox/box/keypoints) 4 · Detection decode + NMS 4 · Label assignment + detection losses 3 ·
Backprop 3 · Training pipeline 4 · Model debugging 4 · Eval metrics (OKS/AP) 3 · Lightweight CNN 3 · Experimental design 4 · Core ML deployment 4 ·
Heatmap regression (explain-only) 2. Perfect mastery is not required to advance; gaps are tracked.

## Reference policy
CS231n · official PyTorch docs · COCO docs/API · Core ML Tools docs · *YOLO-Pose* (Maji et al., 2022) · FCOS (center sampling) · TOOD/TAL · MobileNets · *Simple Baselines* (for the heatmap comparison). Details of YOLOv8 internals are verified against papers/official docs before implementation. Per paper extract only: problem, key idea, architecture, relevant math, findings, relevance to us. Ultralytics code may be read to understand engineering practice, never copied; importing it is allowed only for a separately documented baseline.
