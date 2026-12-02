# PROGRESS

## Current position
- **Week 1, Day 2 closed with user approval.** The repo-local `.venv` uses Homebrew Python 3.12.13 and PyTorch 2.7.1. MPS passed the tensor smoke check and the CNN forward/backward benchmark. Independent explanations of batch size, synchronization, and representative timing remain review items.
- **Next: Week 1, Day 3.** COCO annotation and subset work will begin when the user asks to continue.
- **Day 1 closed with user approval.** The architecture document and training-path sketch were completed with guidance. The user skipped memorized recitation of the five inference steps and practiced Q-1 through Q-3 in English (see QUESTIONS). Independent explanation of post-processing and the NMS threshold trade-off remains a review item.
- Last updated: 2026-12-03

## Session log
| Session | Date | Day | Learner time | Notes |
|---|---|---|---|---|
| 0 | 2026-12-02 | setup | not reported | Repo scaffolding, environment inspection, roadmap, calibration questions asked |
| 1 | 2026-12-02 | plan review + Day 1 | not reported | Plan revised to YOLO-pose-style (D-004); Day 1 concepts covered; user got tired near the end ("귀찮아"), so session stopped before the recap |
| 2 | 2026-12-02 | Day 1 interview | not reported | User computed a forward and inverse letterbox example with a supplied test setup. Confidence filtering and NMS threshold examples were answered after hints. Tests and training were not run. Benchmarks were not measured. |
| 3 | 2026-12-02 | Day 2 start | not reported | User approved the Day 1 transition. Checked the local Python environment and prepared `scripts/benchmark_device.py`. Python syntax, CLI help, and invalid step count checks passed. |
| 4 | 2026-12-02 | Day 2 environment | not reported | Installed PyTorch 2.7.1 with user approval. Lockfile check and MPS tensor forward/backward smoke check passed. PyTorch emitted an optional NumPy warning. |
| 5 | 2026-12-03 | Day 2 benchmark | not reported | Discussed batch size and MPS. Recorded the learner's prediction and measured CNN forward/backward throughput on CPU and MPS. |
| 6 | 2026-12-03 | Day 2 interview | not reported | The user identified which throughput was higher when given two timing denominators. Warmup and synchronization were explained using the benchmark source. The user requested explanations for Q-4 through Q-6. |
| 7 | 2026-12-03 | Day 2 close | not reported | User approved closing Day 2 and requested a commit of the project changes. |

## Completed objectives
- [x] Inspected project directory, hardware, Python environment (read-only)
- [x] Created persistent state files (CLAUDE.md, ROADMAP, PROGRESS, LEARNING_NOTES, DECISIONS, QUESTIONS), .gitignore, README stub
- [x] Verified dependency availability from PyPI metadata + one official-docs search (see D-002)
- [x] Calibration (partial): Q1 answered — Mealligram used an Apple-provided Core ML model, so raw-output decoding / NMS / coordinate mapping were likely abstracted away by the framework (hypothesis). Treat decode/NMS as Level 1 until demonstrated. Q2 (conv shape/param arithmetic) and Q3 (heatmap-MSE all-zero collapse) were deferred at the user's request -> unassessed; re-probe in context later.
- [x] Practiced Day 1 interview Q-1 through Q-3 in English and recorded feedback.
- [x] Closed Day 1 at the user's direction. Grid and channel counts and the whole-frame inference rationale were not reassessed during the interview.
- [x] Configured a locked Python/PyTorch environment and verified basic MPS autograd on this machine.
- [x] Day 2 engineering acceptance criteria: selectable CPU/MPS device, successful MPS forward and backward, and measured CPU and MPS throughput.
- [x] Covered Day 2 interview Q-4 through Q-6 with explanations and logged review items.
- [x] Closed Day 2 at the user's direction.

## Day 2 benchmark (2026-12-03)

- Apple M4 (Mac16,12), macOS 26.2, Python 3.12.13, PyTorch 2.7.1. The CPU run used four PyTorch intra-op threads. MPS CPU fallback was disabled.
- The user predicted MPS could be faster and that CPU throughput might be close given the small batch. Median MPS throughput was 5.42 times the CPU result for this workload.
- [Benchmark script](../scripts/benchmark_device.py): two-convolution CNN, fixed `float32` input of shape `(8, 3, 320, 320)`, five warmup steps and 20 timed forward/backward steps per run. The model and input were already on the selected device. MPS synchronized before and after timing. Initialization, data loading, transfers, and optimizer updates were outside the benchmark. All runs completed with finite losses and gradients. An optional NumPy warning appeared.
- Three runs per device, in the order CPU, MPS, MPS, CPU, CPU, MPS. Throughput measures repeated processing of the same synthetic batch. Full YOLO-pose training and iPhone FPS were not measured.

| Device | Run 1 (images/s) | Run 2 (images/s) | Run 3 (images/s) | Median (images/s) |
|---|---:|---:|---:|---:|
| CPU | 342.36 | 255.59 | 307.19 | 307.19 |
| MPS | 1664.03 | 1672.13 | 1657.29 | 1664.03 |

## Environment snapshot (measured 2026-12-02, this machine only)
- Apple M4, 10 CPU cores (4 perf + 6 efficiency), 32 GB RAM, macOS 26.2 (arm64 shell).
- Xcode 26.3, Swift 6.2.4. `uv` 0.11.7, `pyenv`, Homebrew, `gh` present. No conda.
- Pythons (all arm64): Homebrew 3.12.13 / 3.13.5 / 3.14.8, python.org 3.14.6 (first on PATH), pyenv 3.11.13. No Rosetta risk.
- System Python inspection found NumPy 2.5.5 and Pillow. The repo-local `.venv` now has PyTorch 2.7.1 and its required dependencies.
- Disk: ~110 GB free of 926 GB (88% used). Full COCO train2017 (~18 GB images) is possible but not free; use subsets.
- Intel i9 Mac: **not inspected** (not this machine).
- The PyTorch wheel was downloaded for the local environment. MPS was used for the smoke check. COCO and cloud GPU use remain pending later stages.

## Blockers / risks
0. ~~Goal vs. plan mismatch~~ **RESOLVED 2026-12-02.** User approved D-004 (YOLOv8-pose-style, user-implemented). ROADMAP.md and CLAUDE.md revised.
1. **Core ML conversion compatibility (OPEN).** Python 3.12 and torch 2.7.1 are installed. Core ML Tools 9.0 is the candidate for the Day 10 untrained-model conversion check (D-002).
2. opencv-python latest is a new major (5.1.x); prefer 4.x unless needed — decide on Day 3.
3. Disk headroom (110 GB) — fine for subsets; revisit before any full-COCO download.
4. **Open item:** numeric "production-usable" criteria (e.g. P95 latency, model size, success rate on a fixed real-scene set) are undefined; set them after Day 2/Day 13 measurements. Priorities: learning > production quality > portfolio.

## Next action
1. Start Day 3 on the user's request with COCO annotation structure and a person-only subset plan.
2. Revisit batch size in the data loader, synchronization and wall-clock timing in training benchmarks, and fixed-to-variable outputs and threshold trade-offs during decode and NMS work.

## Mastery tracker (0-4; unassessed until calibration/evidence)
| Topic | Current | Target |
|---|---|---|
| Tensor operations | 1 (CHW now understood; conv output size derived once with heavy scaffolding; re-test unprompted on Day 8) | 4 |
| CNN architecture | ? | 3 |
| Coordinate transformations (letterbox/box/keypoints) | 1 (correctly computed both directions for one keypoint in a supplied 16:9 letterbox round-trip exercise; debugging explanation needed prompting) | 4 |
| Detection decode + NMS | 1 (applied confidence and IoU thresholds in examples after hints; end-to-end explanation and threshold selection need review) | 4 |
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
- User prefers practical explanations over memorizing the five inference steps.
- Stalls: open-ended design questions ("design an output format"), multi-part questions, abstract definitions. Use "just tell me" after one failed hint.
- Gaps seen: ML shape notation, reading layer-call arguments precisely, separating similar terms (score vs IoU threshold). Strength: spots flaws in heuristics by example (cell-count rule, neighbor-check rule).
- Energy drops after ~1.5 h of Socratic dialogue; end with a recap and defer interview answers to the next session.

## Topics intentionally deferred (P2)
Transformer pose models, distributed training, novel architectures, custom GPU kernels, multi-person tracking, production MLOps.
