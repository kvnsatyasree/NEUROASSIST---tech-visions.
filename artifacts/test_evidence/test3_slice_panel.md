## 🚩 FLAGGED for review &nbsp; 🟢 Confidence: High

The AI thinks this slice **may be abnormal**, most like a **pituitary** pattern; the second AI agrees. Check the red region first. Confidence: **High**.

| | |
|---|---|
| Abnormality score | **0.990** (flag threshold 0.500) |
| Most likely pattern if abnormal | **pituitary** (99%) |
| Second AI (EfficientNet-B0) | **Agrees**: flagged, score 0.989, pattern pituitary |
| Image familiarity | **Familiar**: close to the training scans (distance 0.012) |
| 3 most similar training scans | pituitary, pituitary, pituitary |
| Where to look | region 1 (red) at 51% across, 55% down, ~18% of head |

**Why this confidence:** both AIs agree with a clear score; the image looks like the training scans.  
<small>Class probabilities: glioma 0.01 · meningioma 0.00 · notumor 0.01 · pituitary 0.98. Knows only glioma, meningioma, pituitary tumor and no tumor; other conditions (stroke, MS, abscess…) can be missed or mislabelled.</small>