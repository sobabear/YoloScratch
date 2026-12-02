# PROGRESS

## Current position
- **Week 1, Day 1** (revised, YOLO-pose) — Status: **~85% done, not closed.** Concepts covered (see LEARNING_NOTES). `docs/architecture.md` written by Claude at the user's request (deviation: the assignment asked the user to draw it); pipeline blanks (1/3/4/5) were given by Claude. Training-path sketch done ((a) derived by the user after a direction correction; (c), (d) explained by Claude). Pending: unaided recall check, answers to Q-1..Q-3.
- Last updated: 2026-12-02

## Session log
| Session | Date | Day | Learner time | Notes |
|---|---|---|---|---|
| 0 | 2026-12-02 | setup | not reported | Repo scaffolding, environment inspection, roadmap, calibration questions asked |
| 1 | 2026-12-02 | plan review + Day 1 | not reported | Plan revised to YOLO-pose-style (D-004); Day 1 concepts covered; user got tired near the end ("귀찮아"), so session stopped before the recap |

## Completed objectives
- [x] Inspected project directory, hardware, Python environment (read-only)
- [x] Created persistent state files (CLAUDE.md, ROADMAP, PROGRESS, LEARNING_NOTES, DECISIONS, QUESTIONS), .gitignore, README stub
- [x] Verified dependency availability from PyPI metadata + one official-docs search (see D-002)
- [x] Calibration (partial): Q1 answered — Mealligram used an Apple-provided Core ML model, so raw-output decoding / NMS / coordinate mapping were likely abstracted away by the framework (hypothesis). Treat decode/NMS as Level 1 until demonstrated. Q2 (conv shape/param arithmetic) and Q3 (heatmap-MSE all-zero collapse) were deferred at the user's request -> unassessed; re-probe in context later.
- [ ] Day 1 acceptance criteria

## Environment snapshot (measured 2026-12-02, this machine only)
- Apple M4, 10 CPU cores (4 perf + 6 efficiency), 32 GB RAM, macOS 26.2 (arm64 shell).
- Xcode 26.3, Swift 6.2.4. `uv` 0.11.7, `pyenv`, Homebrew, `gh` present. No conda.
- Pythons (all arm64): Homebrew 3.12.13 / 3.13.5 / 3.14.8, python.org 3.14.6 (first on PATH), pyenv 3.11.13. No Rosetta risk.
- Installed ML packages in system python: none of torch/opencv/coremltools/pycocotools. (numpy 2.5.5, pillow only.)
- Disk: ~110 GB free of 926 GB (88% used). Full COCO train2017 (~18 GB images) is possible but not free; use subsets.
- Intel i9 Mac: **not inspected** (not this machine).
- Nothing heavy installed or downloaded. No GPU/cloud use.

## Blockers / risks
0. ~~Goal vs. plan mismatch~~ **RESOLVED 2026-12-02.** User approved D-004 (YOLOv8-pose-style, user-implemented). ROADMAP.md and CLAUDE.md revised.
1. **torch <-> coremltools compatibility (OPEN).** PyPI latest torch = 2.15.0; coremltools latest = 9.0, whose release notes list PyTorch 2.7.
   Community reports on newer torch are mixed. Proposed pin: Python 3.12 + torch 2.7.x + coremltools 9.0 (D-002, awaiting your approval).
2. opencv-python latest is a new major (5.1.x); prefer 4.x unless needed — decide on Day 3.
3. Disk headroom (110 GB) — fine for subsets; revisit before any full-COCO download.
4. **Open item:** numeric "production-usable" criteria (e.g. P95 latency, model size, success rate on a fixed real-scene set) are undefined; set them after Day 2/Day 13 measurements. Priorities: learning > production quality > portfolio.

## Next action
1. ~~Training-path blanks~~ done (a: user; c, d: Claude; recorded in `docs/architecture.md`).
2. Start of next session: (a) **recall check** — user reproduces the 5-step inference pipeline from memory without looking (the blanks were given by Claude, so unaided explanation is not yet demonstrated); (b) answer Q-1..Q-3 in English.
3. Close Day 1 only after step 2; Day 2 only on request.

## Mastery tracker (0-4; unassessed until calibration/evidence)
| Topic | Current | Target |
|---|---|---|
| Tensor operations | 1 (CHW now understood; conv output size derived once with heavy scaffolding; re-test unprompted on Day 8) | 4 |
| CNN architecture | ? | 3 |
| Coordinate transformations (letterbox/box/keypoints) | 1 (forward letterbox of one keypoint computed correctly after a direction correction; the inverse was calculated by Claude) | 4 |
| Detection decode + NMS | 1 (NMS / IoU-threshold trade-off traced by hand after an explanation; letterbox inverse was calculated by Claude; nothing implemented yet) | 4 |
| Label assignment + detection losses | ? | 3 |
| Heatmap regression (explain-only) | ? | 2 |
| Backpropagation | ? | 3 |
| Loss functions | ? | 3 |
| Training pipeline | ? | 4 |
| Model debugging | ? | 4 |
| Evaluation metrics | ? | 3 |
| Lightweight CNN | ? | 3 |
| Experimental design | ? | 4 |
| Core ML deployment | ? | 4 |

## Teaching-style observations (for future sessions)
- Works: fill-in-the-blank, small concrete numbers traced by hand, a first worked step given, short messages.
- Stalls: open-ended design questions ("design an output format"), multi-part questions, abstract definitions. Use "just tell me" after one failed hint.
- Gaps seen: ML shape notation, reading layer-call arguments precisely, separating similar terms (score vs IoU threshold). Strength: spots flaws in heuristics by example (cell-count rule, neighbor-check rule).
- Energy drops after ~1.5 h of Socratic dialogue; end with a recap and defer interview answers to the next session.

## Topics intentionally deferred (P2)
Transformer pose models, distributed training, novel architectures, custom GPU kernels, multi-person tracking, production MLOps.
