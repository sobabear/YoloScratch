# QUESTIONS — Technical interview log

Questions are asked in English. The user answers first; corrections come after.
Review status: `new` -> `needs review` -> `solid`.

Entry template:

### Q-<n> (Day <d>, <conceptual | debugging | trade-off>) — <topic>
- **Question:**
- **My answer:**
- **Evaluation:** (correctness, depth, practical reasoning, clarity, English)
- **Missing knowledge:**
- **Review status:**

---

### Q-1 (Day 1, conceptual) — Fixed-size output vs variable number of people
- **Question:** A YOLO-style detector always returns a fixed-size output tensor, yet an image can contain 0 or 10 people. Explain how the model still represents "how many people and where", and where the variable-length list comes from.
- **My answer:** "uhm using many feature map which has different stride to extinguish each object". After a confidence threshold example and explanation, selected the candidate scoring 0.70 at a threshold of 0.25.
- **Evaluation:** Identified multi-scale features and applied the confidence cutoff after guidance. Suggested phrasing is “multiple feature maps at different strides to detect people at different scales.”
- **Missing knowledge:** Explain independently how fixed candidates encode boxes and scores, then how confidence filtering and NMS produce the variable-length list.
- **Review status:** needs review

### Q-2 (Day 1, debugging) — Constant vertical offset on 16:9 video
- **Question:** Your iPhone app draws skeletons shifted vertically by a constant offset on 16:9 camera frames, but the same model looks correct on square test images. What do you suspect first, and how would you verify it?
- **My answer:** Suspected resizing or letterbox. With a supplied 1280 × 720 frame and 320 × 320 input, computed scale 0.25, top padding 70, and `(400, 120)` → `(100, 100)`. Recovered the original y by subtracting 70 and multiplying by four.
- **Evaluation:** Identified the likely transform and calculated the round trip correctly once the test was set up. Suggested phrasing is “subtract the top padding, then divide by the resize scale.”
- **Missing knowledge:** State the round-trip test independently, explain why square inputs can hide the bug, and specify the app's inverse transform as the code under test.
- **Review status:** needs review

### Q-3 (Day 1, trade-off) — NMS IoU threshold
- **Question:** How does the NMS IoU threshold affect a crowded scene, and how would you choose its value for a fitness app where people are usually alone but sometimes stand close together?
- **My answer:** Selected 0.70 as the threshold that keeps both boxes when their IoU is 0.60, after the suppression rule was supplied. Did not identify which errors to count on clips.
- **Evaluation:** Applied the NMS comparison correctly in the two-box example. A lower threshold can suppress a nearby person's detection. A higher threshold can preserve duplicate boxes for one person.
- **Missing knowledge:** Compare missed people in close-together clips and duplicate skeletons in solo clips, then justify a threshold using the observed trade-off.
- **Review status:** needs review

### Q-4 (Day 2, conceptual) — Batch dimension
- **Question:** Our CNN receives an input tensor of shape `(8, 3, 320, 320)`. What does the first dimension tell you about one forward pass?
- **My answer:** "i dont know what is it"
- **Evaluation:** Supplied the explanation that the first dimension is the batch size. One forward pass processes eight images.
- **Missing knowledge:** Identify the batch dimension and explain its meaning using an input tensor shape.
- **Review status:** needs review

### Q-5 (Day 2, debugging) — MPS timing boundary
- **Question:** Your MPS benchmark reports unusually high throughput. The timer stops as soon as Python submits the GPU work. What should happen before you stop the timer?
- **My answer:** "idk", followed by "please explain" after a hint.
- **Evaluation:** In an earlier arithmetic example, the user correctly identified that the same image count divided by a shorter time gives higher throughput. The mentor explained that the timer must include completion of the GPU work and that `torch.mps.synchronize()` waits for it.
- **Missing knowledge:** Connect asynchronous work submission to the need for synchronization when timing MPS.
- **Review status:** needs review

### Q-6 (Day 2, trade-off) — Representative training benchmark
- **Question:** MPS was 5.4 times faster on our small CNN. What would you benchmark before using that result to estimate how long full YOLO-pose training will take?
- **My answer:** "idk please explain"
- **Evaluation:** The mentor explained how to time representative YOLO-pose training steps at the intended batch size and input resolution, including data loading and optimizer updates for a wall-clock estimate.
- **Missing knowledge:** Specify a representative workload and use the measured time per step to estimate total training time.
- **Review status:** needs review
