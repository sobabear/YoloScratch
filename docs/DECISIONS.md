# DECISIONS

Format: Decision · Alternatives · Hypothesis · Reasoning · Evidence · Known limitations · Status.

---

## D-001 — Repository root is the existing directory
- **Decision:** Use `/Users/sobabear/orca/projects/PoseDetectionMobile` as the repo root. Do not nest a `pose-estimation-from-scratch/` folder.
- **Alternatives:** Create the nested folder from the spec and move/init git inside it.
- **Reasoning:** A git repo with one empty "Initial commit" already exists here; nesting adds a path level and a second git root for no benefit. Layout under the root is otherwise as specified.
- **Evidence:** `git ls-files` is empty at start; `git log` shows only `b137e46 Initial commit`.
- **Limitations:** Directory name differs from the spec title. README title carries the project name.
- **Status:** Decided 2026-12-02.

## D-002 — Python / PyTorch / Core ML Tools version pin
- **Decision:** The user approved Python 3.12 (Homebrew arm64) with `torch==2.7.1` for Day 2, managed with `uv` and a lockfile. `coremltools==9.0` remains the candidate for the Day 10 conversion check.
- **Alternatives:**
  - A) Latest torch 2.15.0 + coremltools 9.0 — newest, but outside the only torch version coremltools 9.0 documents (2.7); community reports of conversion failures on newer torch.
  - B) System default Python 3.14 — newest, but coremltools wheel coverage not confirmed for it; unnecessary risk.
- **Hypothesis:** Pinning torch 2.7.x costs nothing for from-scratch training on MPS and removes the main Core ML conversion risk for the mandatory Week 4 deliverable.
- **Evidence (facts):**
  - PyPI (checked 2026-12-02): torch latest 2.15.0 (cp311-cp314 macOS arm64 wheels); coremltools latest 9.0 (2025-11-10; a 9.1.dev1 pre-release exists); torch 2.7.0/2.7.1 and torchvision 0.22.x have cp312 macOS arm64 wheels; numpy 2.5.5 requires Python >=3.12; coremltools 9.0 has cp312 wheel.
  - Web search of official-release-notes mirrors: coremltools 9.0 lists "Support for PyTorch 2.7"; no official tested-range matrix found. Community reports: some conversions work on torch 2.11, others fail.
  - Day 2: Python 3.12.13 and PyTorch 2.7.1 installed successfully. MPS was built and available. A float32 tensor forward/backward smoke check passed with the expected loss and gradient on this machine.
- **Validation plan:** Day 2: benchmark CNN forward/backward on CPU and MPS. Day 10: convert the *untrained* architecture to Core ML (~15 min) to catch unsupported ops early, not on Day 22.
- **Limitations:** Pin may lag on MPS op coverage/perf; reassess if Day 2 benchmarks show problems.
- **Status:** Python and PyTorch pins approved and installed on 2026-12-02. Core ML conversion validation pending.

## D-003 — Defer `pyproject.toml` and code directories
- **Decision:** Create only docs/config files now. `pyproject.toml`, `src/`, `tests/`, etc. are created when first needed (Day 2 onward).
- **Reasoning:** The dependency pin (D-002) is undecided; empty abstractions are explicitly unwanted.
- **Status:** Decided 2026-12-02.

## D-004 — Core model: user-implemented YOLO-pose-style single-stage detector (PROPOSED)
- **Trigger:** User stated (2026-12-02) that the goal is to re-build a YOLO model themselves. Their Mealligram work used an Apple-provided Core ML model, so detection decoding was likely abstracted away.
- **Finding:** The original plan (top-down, person crop, heatmap head, detection optional) transfers only partly. Transfers: data pipeline, coordinate transforms, augmentation, training loop, eval harness, depthwise-separable conv, Core ML deployment. Missing for YOLO: multi-scale neck, grid/stride decoding, label assignment, box + cls + keypoint losses, NMS, letterbox preprocessing, detection-based COCO keypoint AP.
- **Proposal:** Single-class (person) anchor-free detector with 17 keypoints per detection (YOLOv8-pose-style), nano scale, written by the user. Staged: v1 = simple center-based assignment + IoU-family box loss + L1 keypoint loss; v2 (Week 3 ablations) = TAL assigner / CIoU / OKS keypoint loss. Deferred (P2): DFL, mosaic, multi-scale training. Gaussian heatmaps become P1 explain-only (comparison, interview material).
- **Alternatives:** (B) keep the heatmap top-down plan and treat YOLO as an extension; (C) do both. Both fail the stated goal or the 28-day budget.
- **Risks (hypotheses, nothing measured yet):** from-scratch detector training likely needs far more data/epochs than the 1k-5k-crop heatmap plan; assigner + losses are the hardest components; Day 14 gate may slip. Mitigation: measure throughput Day 2, overfit gate Day 13, decide data/cloud by measured numbers.
- **Rule impact on approval:** "No YOLO-Pose as core" is reworded to: the user writes the YOLO-style model; importing Ultralytics/pretrained weights is forbidden except as a separately documented baseline.
- **Status:** **Decided 2026-12-02** (user approved the proposal and its default sub-choices: v1/v2 staging, input candidate 320x320 pending measured throughput, DFL/mosaic/multi-scale deferred). ROADMAP.md and CLAUDE.md revised accordingly.
