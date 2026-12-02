# LEARNING NOTES

Entries are added only for concepts the user has actually worked through. English only.

## Concepts learned

### Day 1 — YOLO-pose landscape and output anatomy
- **Tensor notation:** `CHW` = channels x height x width; `NCHW` adds batch. PyTorch is planar (CHW); iOS pixel buffers are interleaved (HWC). Tensor indexing is `t[c, y, x]` while keypoints are written `(x, y)`.
- **Output shape is content-independent:** a network's output shape is a function of the input shape and layer hyper-parameters only, never of pixel values (e.g. number of people). So a detector cannot output a variable-length list directly.
- **Dense grid prediction:** a fixed grid of cells; each cell predicts values. "Cells covered by a person" cannot be counted (cell count depends on person size), so exactly **one positive cell per person** is defined: the cell containing the **center of the person's bounding box**.
- **Per-cell output (YOLO-pose style):** `1 score + 4 box + 17 x (x, y, visibility) = 56` numbers. Visibility comes from COCO labels `v in {0,1,2}`. A neighbor-consistency check cannot detect a plausible-but-wrong hidden joint, so the model must output joint confidence itself.
- **Multi-scale grids:** for a 320x320 input, strides 8/16/32 give `(56,40,40)`, `(56,20,20)`, `(56,10,10)` = 2,100 candidates. Coarse grids suit large people; small people crowd into one coarse cell.
- **Inference post-processing:** score threshold, then NMS (sort by score, keep best, drop candidates with IoU > threshold, repeat). Final result is a variable-length list `(N, ...)`, which is where "the leading dimension grows with people" actually happens.
- **IoU** = Intersection over Union = overlap area / (areaA + areaB - overlap area).
- **Why no person crop:** single-stage model sees the whole frame and finds all people; top-down needs a detector to produce crops first.
- **Letterbox:** resize with the same scale on both axes and pad the remainder; avoids aspect-ratio distortion.

### Day 2 — Batch size and MPS

- A batch is the group of examples passed to the model in one forward pass. Batch size is the number of examples in that group. The first dimension of the benchmark's `(8, 3, 320, 320)` tensor is the batch size.
- MPS stands for Metal Performance Shaders. PyTorch uses the `mps` device to run operations on an Apple GPU. Both the model and its input tensor were placed on the selected device in the benchmark.
- Each timed run processed a batch of eight images 20 times. Throughput was `160 / elapsed_seconds` images per second. The median MPS result was 5.42 times the median CPU result for this model and input shape.
- Warmup runs execute the same computation before the timed portion so the first-run setup is outside the measured window. This script performs five warmup runs.
- On MPS, Python can continue after submitting work while the GPU is still computing. The first `torch.mps.synchronize()` waits for warmup before the timer starts. The second waits for the timed computation before the script reads elapsed time.

## Important formulas
- Conv output size (per axis): `floor((in + 2*pad - kernel) / stride) + 1`. Example: `(320 + 2 - 3) / 2 = 159.5 -> 159 -> +1 = 160`.
- Conv2d args: `Conv2d(in_channels, out_channels, kernel_size, stride, padding)`; weight shape `(out, in, k, k)`.
- Stride-s grid size: `input / s` (320/8 = 40).
- IoU as above.
- Letterbox forward: `x_l = x * s`, `y_l = y * s + pad_top`. Inverse (reverse order): `x = x_l / s`, `y = (y_l - pad_top) / s`.

## Tensor shape examples
- Image: `(3, 320, 320)`; batch `(N, 3, 320, 320)`.
- `Conv2d(3, 32, k=3, s=2, p=1)`: `(3,320,320) -> (32,160,160)`.
- Head outputs for 320 input: `(56,40,40)`, `(56,20,20)`, `(56,10,10)`.
- Letterbox 1920x1080 -> 320x320: scale 1/6, content 320x180, padding 70 top and 70 bottom.

## Misconceptions corrected
- Read `Conv2d(3, 32, ...)` as a "32x32 kernel"; `32` is `out_channels` (number of filters), not spatial size.
- Reused `160` (stride 2) for the stride-8 grid; grid size is `input / stride`.
- Mixed up the two thresholds: score threshold (step 1) vs NMS IoU threshold (step 2). Low IoU threshold -> missed detections (suppresses touching people); high -> duplicate boxes.
- Described the cause of low-resolution "12-gon" shapes (pixelation) where aspect-ratio distortion (circle -> ellipse) was meant.
- Answered pipeline-step questions with data names (nouns) instead of the operation (verbs).
- Thought the training-time ground-truth coordinates need the *inverse* letterbox. Correct rule: whatever transform is applied to the image is applied (forward) to the labels; the inverse is only for mapping predictions back to the original frame. Padding that shifts y is the *top* padding.

## Practical debugging techniques
- Trace an algorithm by hand with 2-3 candidates and explicit numbers (e.g. NMS) before reasoning in the abstract.
- Invert a transform by undoing steps in reverse order (letterbox: remove padding first, then divide by scale).
