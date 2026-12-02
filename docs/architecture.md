# Architecture (Day 1)

> Written by Claude at the user's request (the Day 1 assignment originally asked the user to draw this).
> Because of that, "can explain the pipeline unaided" is NOT proven by this document; it is checked by a recall
> test at the start of the next session (see PROGRESS.md).
> Numbers below are the **v1 design under D-004**. Nothing here has been implemented or measured yet.

## Scope
- Task: single-stage, multi-person 2D pose estimation (YOLO-pose style), written from scratch by the user.
- One class (person), 17 COCO keypoints per person, random initialization, no pretrained weights.
- Input candidate: 320x320 letterboxed RGB (final size decided from measured throughput, Day 2 / Day 13).
- Target: fully offline iPhone app via Core ML (<5 MB, ~30 FPS are targets, not results).
- Out of scope for the core: tracking, multi-class detection, 3D pose, DFL, mosaic, multi-scale training.

## Inference pipeline

```
camera frame (3 x 1080 x 1920)
   | (1) letterbox: same-ratio resize + padding (scale 1/6, 70 px pad top/bottom) ; pixel scaling, channel order
   v
input (3 x 320 x 320)
   | (2) model: backbone -> neck -> head, predicts 56 numbers per grid cell
   v
raw predictions: (56,40,40)  (56,20,20)  (56,10,10)        # strides 8 / 16 / 32
   | (3) decode: grid index + stride -> box and keypoints in letterbox pixels; flatten the 3 grids
   v
2,100 candidates  (score, box, 17 x (x, y, visibility))
   | (4) score threshold, then NMS (drop candidates with IoU > threshold vs. a higher-scored kept box)
   v
N people (N varies per image)
   | (5) inverse letterbox: subtract padding, divide by scale -> original frame coordinates; draw box + skeleton
   v
screen
```

Shape facts (derived in Day 1): conv output size per axis = `floor((in + 2*pad - kernel)/stride) + 1`;
a stride-s grid has `input / s` cells per axis; network output shape depends only on input shape and layer
settings, never on image content, so the variable-length list `(N, ...)` only exists after NMS.

## Output tensor anatomy (v1 design)

Per grid cell, 56 numbers:

```
[ score : 1 ][ box : 4 ][ 17 keypoints x (x, y, visibility) : 51 ]
```

| Stride | Grid (for 320 input) | Cell covers | Intended for |
|---|---|---|---|
| 8 | 40 x 40 = 1,600 | 8 x 8 px | small people |
| 16 | 20 x 20 = 400 | 16 x 16 px | medium people |
| 32 | 10 x 10 = 100 | 32 x 32 px | large people |
| total | | | **2,100 candidates** |

- Exactly one positive cell per person in the simplest scheme: the cell containing the **center of the person's bounding box**.
- The visibility output is trained from COCO's per-keypoint flag `v` (0 = unlabeled, 1 = labeled but occluded, 2 = visible).
- Open design details (decided later, not yet fixed): box and keypoint parameterization (Day 6), assignment beyond
  center-only (Day 11), loss weights (Day 12).

## Why single-stage and no person crop
A top-down pipeline needs a person detector to produce crops first. This model reads the whole frame once and
predicts every person's box and keypoints together, so no crop is needed; duplicates are removed by NMS.
Heatmap-based pose heads are the main alternative (explain-only in this project): they give precise joint locations
but need a crop or a grouping step for multi-person scenes.

## Training pipeline
_Status: (c) and (d) were explained by Claude (the user answered "IoU/threshold?" and "don't know"); (a) was derived by the
user (forward letterbox applied to the ground truth). Everything here is the v1 plan; the user implements it on Days 4, 11, 12._

```
image + ground truth (boxes, keypoints)
   | (a) apply the SAME letterbox to the image and to the ground truth: x_l = x * scale, y_l = y * scale + pad_top
   |     (boxes: all coordinates; e.g. original (480, 180) -> (80, 100) for scale 1/6, pad_top 70).
   |     Training uses the forward transform; inference uses the inverse on predictions (Day 4 round-trip tests).
   v
letterboxed image + transformed ground truth
   | (b) model forward
   v
raw predictions (3 grids)
   | (c) build targets (label assignment, Day 11): for each person, find the cell that contains the box center
   |     (on the scale that matches the person's size) and write target score=1, box, 17 x (x, y, v) there;
   |     all other cells get score=0. Target tensors have the same shape as the predictions.
   | (d) loss (Day 12): compare prediction vs. target cell by cell -> score (BCE), box (IoU-family),
   |     keypoint coordinates (L1, labeled keypoints only, v > 0), visibility (BCE); weighted sum = one scalar.
   | (e) backward + optimizer step
```

## Deferred / open
- Input resolution, exact parameterization, assignment strategy, loss weights, and the Core ML boundary
  (what stays in the model vs. Swift decode + NMS) are open and recorded in ROADMAP.md days 6, 8-12, 22.
