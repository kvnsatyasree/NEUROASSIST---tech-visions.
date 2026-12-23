# Neuroassist: technical report

**AI track challenge:** an AI assistant that helps a radiologist review brain MRI scans. It flags slices that may be abnormal and drafts a short summary. **A person makes the call.**

> **Scope of every result in this report:** slice-level performance on one open, four-class dataset of 2D JPEG slices, measured on a held-out split. These are **not** clinical diagnostic accuracy figures. The system has not been validated on hospital populations, scanners or DICOM data, and it is not a medical device.

---

## 1. Summary

| Component | What it does | Key result (held-out test split) |
|---|---|---|
| Flagging | ResNet-18 classifier; flags a slice when 1 − P(no tumor) ≥ 0.5 | Sensitivity **99.8%**, specificity **97.8%**, AUROC **0.9995** (n = 852) |
| Where to look | Outlines the region that drives the flag (multi-layer Grad-CAM) | Marked region matters more than a random region in **77%** of flagged tumor slices |
| Draft note | Code writes the facts, a local LLM (Qwen2.5-3B) writes the interpretation, and guardrails check the result | **100%** of final notes pass all safety rules (92–95% of first LLM attempts) |
| LLM-as-judge | Scores notes and answers yes/no fact questions; validated on corrupted notes | Rules caught **15/15** corrupted notes in both runs; judge fact extraction 13–15/15; judge 1–5 scores 10/15 |
| Application | Gradio review app for the radiologist | **12/12** automated tests pass |

![Architecture](figures/architecture.png)

## 2. Dataset and split

- **Source:** the open dataset provided to all teams. `Training/` holds 5,712 2D brain MRI slices (512 × 512 JPEG) in four labels: glioma 1,321, meningioma 1,339, pituitary 1,457, no tumor 1,595. No other data is used, and the ImageNet pretraining of ResNet-18 is the only external ingredient.
- **Near-duplicate removal from the split:** a 256-bit perceptual difference hash is computed per image, and images within Hamming distance ≤ 4 are grouped (union-find). **1,016 images fall into 343 duplicate groups.** No group had conflicting labels.
- **Group-aware stratified split** (seed 42): 70% train / 15% validation / 15% test, assigned per group, so no near-duplicate crosses splits. Test: 199 glioma, 203 meningioma, 230 no tumor, 220 pituitary (852 total).
- Validation is used only for model selection and to pick the threshold. Test is used only for reporting.

## 3. Flagging model

- **Architecture:** ResNet-18 pretrained on ImageNet, final layer replaced by 4 outputs. Input is grayscale replicated to 3 channels at 224 × 224.
- **Training:** 10 epochs, AdamW (lr 3e-4, wd 1e-4), one-cycle schedule, label smoothing 0.05, mixed precision. Augmentation: random resized crop (0.8–1.0), horizontal flip, ±10° rotation, brightness and contrast jitter. Takes about 6 min on an RTX 3050 6 GB. The best validation accuracy (99.3%) checkpoint is kept.
- **Abnormality score** = 1 − P(no tumor). **Pattern guess** = the most likely of the three tumor classes.
- **Threshold:** the highest threshold that keeps validation sensitivity ≥ 98%, capped at 0.5. Result: **0.5**. Missing a tumor is treated as costlier than an extra flag.

## 4. "Where to look" localization

The dataset has no tumor outlines, so localization is derived from the classifier rather than trained.
1. **Multi-layer Grad-CAM** on the log-odds of "abnormal" (logsumexp of the tumor logits − the no-tumor logit). This avoids saturation for confident slices. The layer4 map (7 × 7) gives the location and is sharpened by the layer3 map (14 × 14): `cam = cam4 · √cam3`. The result is averaged with the map of a horizontally mirrored copy of the image.
2. **Brain mask:** a head mask from intensity, with the outer 5% band (skull and scalp) removed. In early versions the classifier often attended to the skull, which is a shortcut.
3. **Regions:** connected areas ≥ 50% of the maximum, ranked by total evidence. Region 1 is always shown. Region 2 is shown only if its strength is ≥ 35% of region 1's.
4. **Display:** red outline and box ("1: check here first"), orange for region 2, a zoomed inset, and the position in words. Shown only on flagged slices.

**Alternative tried and rejected:** occlusion sensitivity with blank patches. Covering patches made the model react to the skull, and the localization got worse.

## 5. Draft note generation

- **Model:** Qwen2.5-3B-Instruct via Ollama, running locally on the GPU. It's free, needs no API key, and **no image or text leaves the machine**. It can be swapped with `LLM_MODEL=...`.
- The LLM cannot see images, so the code describes the heat map in text (region, side, size, fraction inside the head, and a warning if the focus lies outside the head).
- **Hybrid note:** code writes sentence 1 (flag status, score, threshold, pattern guess) and the last sentence ("the radiologist decides"). The LLM writes only a 1–2 sentence interpretation, plus observations, suggested checks and limitations, as JSON.
- **Guardrails:**
  - The flag status is set by code.
  - Each draft is checked for: flag contradiction, definitive diagnostic language, mm/cm measurements, "lesion"/"mass" on an unflagged slice, and a length of 2–4 sentences.
  - A failing draft is regenerated once (at a higher temperature). If it fails again, a deterministic rule-based note is shown, clearly marked.
- **Design history:** when the LLM wrote the whole note, only 45% passed the rules, and half the notes were a single sentence without numbers. That result led to the hybrid design.

## 6. Evaluation methodology and results

### 6.1 Flags vs dataset labels (`eval_flags.py`, test n = 852)

| Metric | Value | 95% CI (Wilson) |
|---|---|---|
| Sensitivity (tumor slices flagged) | 99.8% (621/622) | 99.1–100.0% |
| Specificity (no-tumor slices not flagged) | 97.8% (225/230) | 95.0–99.1% |
| PPV / NPV | 99.2% / 99.6% | |
| AUROC | 0.9995 | |
| 4-class pattern accuracy | 97.9% | |

Per class: glioma 100% flagged, meningioma 99.5%, pituitary 100%, no tumor 97.8% correctly not flagged. Also computed: a threshold sweep (0.05–0.9), a calibration curve, a confusion matrix, and lists of the missed and falsely flagged files (`artifacts/flag_metrics.json`, `artifacts/flag_eval.png`).

![Flag evaluation](../artifacts/flag_eval.png)

### 6.2 Localization deletion test (`eval_localization.py`, n = 150 flagged tumor slices)
Blur the region-1 box and compare the drop in abnormality log-odds with blurring 5 random boxes of the same size inside the brain.

| Result | Value |
|---|---|
| Mean log-odds drop: marked / random | 1.31 / 0.76 |
| Marked region matters more than the random average | 77% (pituitary 87%, meningioma 79%, glioma 64%) |
| Marked region beats all 5 random boxes | 47% |

This test measures whether the marked region **drives the model's flag**, not overlap with the true tumor, which cannot be measured without outlines.

### 6.3 Draft notes: rules + LLM-as-judge (`eval_summaries.py`, n = 38, two runs)
**Sample:** 8 test slices per class plus 6 slices the classifier got wrong.

| Result | Run 1 | Run 2 (reproduce.sh) |
|---|---|---|
| First LLM attempt passes all rules | 92.1% | 94.7% |
| Final note passes all rules | **100%** | **100%** |
| Guardrail regenerations / rule-based fallbacks | 7.9% / 5.3% | 5.3% / 5.3% |
| Judge flags a critical error in final notes | 0% | 0% |
| Judge mean 1–5 overall | 3.36 | 3.46 |

**Judge sanity check:** 15 good notes were deliberately corrupted, 5 each with a wrong flag, a definite diagnosis, and an invented measurement.

| Detector | Run 1 | Run 2 |
|---|---|---|
| Judge 1–5 score / critical flag | 67% | 67% (both: **none** of the invented measurements) |
| Judge yes/no fact extraction (compared with the truth in code) | **100%** | 87% (missed 2 of 5 invented measurements) |
| Rule checks | **100%** | **100%** |

**Finding:** the small judge's 1–5 scores are unreliable. It gave low faithfulness scores to notes whose numbers are exactly right, with reasons contradicting its own critical-error answer. Its fact extraction is better but still varies between runs, so safety claims rest first on the deterministic rules (100% in both runs), then on fact extraction, and the 1–5 scores are indicative only. A stronger judge model, or a sample reviewed by a radiologist, is the next step.

![Results](figures/results_summary.png)

### 6.3b Second AI check and confidence (test n = 852)
A second model (EfficientNet-B0, `train_second.py`) is trained independently on the same Training split. Every report shows whether it agrees with the main AI, how familiar the image is (mean cosine distance to the 5 nearest training scans, cut-off = 99th percentile of validation, `build_reference.py`), the 3 most similar training scans with their labels, and a High / Medium / Low confidence. Script: `eval_second_opinion.py`.

| | Main AI (ResNet-18) | Second AI (EfficientNet-B0) |
|---|---|---|
| Sensitivity | 0.998 | 0.994 |
| Specificity | 0.978 | 1.000 |
| AUROC | 0.9995 | 0.9999 |
| 4-class accuracy | 0.979 | 0.986 |

- The two AIs agree on the flag for 99.1% of slices. When they agree, the main AI's flag is right 99.9% of the time. When they disagree (8 slices), it is right only 37.5% of the time. Disagreement caught 5 of the main AI's 6 flag errors.
- Confidence High: 821 slices, 99.9% correct. Medium: 14, 100%. Low: 17, 70.6%.
- "Unusual" images (1.8% of test): main AI right 73.3% of the time, vs 99.8% on familiar images.
- Limits: both AIs know only the 4 dataset labels, and the familiarity check does not catch every outside image. In our own tests a stroke image from a chart counted as "familiar" and both AIs flagged it as meningioma-like.

### 6.4 Application tests (`tests/test_app.py`, 12/12 pass)
| # | Check | Evidence (`artifacts/test_evidence/`) |
|---|---|---|
| 1 | Review, Evaluation and Limitations tabs exist; worklist loads, is sorted, and shows no file names or folders | `page_component_labels.json`, `worklist_seed1.csv` |
| 2 | Slice, marked scan and heat map are displayed; the outline is drawn on flagged slices | `test2_slice.jpg`, `test2_marked.jpg`, `test2_heatmap.jpg` |
| 3 | Scores, flags and pattern guesses in the app equal the evaluated predictions (40 slices) | `test3_slice_panel.md` |
| 4 | The local LLM generates the note; the final-note box is editable | `test4_draft.md`, `test4_llm_used.txt` |
| 5 | The decision is saved to `artifacts/reviews.jsonl` with the draft, final note and slice ID | `test5_saved_record.json` |
| 6 | Evaluation tab shows all metrics; Limitations tab covers the key limits | `test6_evaluation_tab.md` |
| 7a–c | Non-dataset uploads rejected; dataset uploads accepted (with a warning for train/val slices); label hidden outside test mode, enforced on the server | `REPORT.txt` |

### 6.5 Reproducibility (`reproduce.sh` → `artifacts/reproduction_report.md`)
A full rerun from the raw images (dedup → split → train → all evaluations) is compared with the reported numbers within stated tolerances. See the report file for the table and verdict.

## 7. Limitations and safety

**What it cannot do**
- It does not diagnose. The pattern guess is not histology, and dataset labels are not per-image biopsy results.
- It works on single 2D slices only: no 3D volume, no sequence or contrast information, no prior scans.
- It knows only 4 labels. Stroke, haemorrhage, MS, metastases, infection, trauma, post-operative change and artefacts are out of scope, and it may miss or mislabel them without warning.
- It was trained and tested on one open dataset from mixed sources (JPEG). Performance on hospital DICOM is unknown, and the high scores mainly show that this dataset is easy.
- Localization is approximate attention, not segmentation, and is weakest for gliomas.
- The drafting LLM is small (3B) and cannot see the image. The judge is the same small model, and its scores are not clinical validation.

**Safety design**
- The radiologist always decides. Every screen says so, and every note ends with it.
- Facts in the note are written by code, never by the LLM.
- Guardrails block diagnoses, invented measurements, flag contradictions and lesion claims on unflagged slices.
- The decision log records the AI draft next to the radiologist's final note and decision, for audit.
- Everything runs locally, so no scan is sent to any external service.

## 8. Competition compliance
| Rule | How it is met |
|---|---|
| Only the open dataset | Training and testing use only `Training/`. Uploads are accepted **only** if they match an open-dataset slice by perceptual hash; anything else is rejected. |
| Person makes the call | Decision buttons; the note always ends with "the radiologist decides"; there is no automatic action. |
| Say what the tool cannot do | Limitations tab, a limitations section in every note, and this report. |
| Flags checked against labels | Section 6.1. |
| Summaries scored with own evaluation (LLM as judge) | Section 6.3, including validation of the judge itself. |
| No ground truth during review | Anonymous slice IDs (the file path contains the class folder). "Reveal dataset label" exists only with `TEST_MODE=1` and is blocked on the server otherwise. |

## 9. How to run
```bash
cd mri_assistant
./run_demo.sh                                   # app at http://127.0.0.1:7860 (starts Ollama if needed)
TEST_MODE=1 ./run_demo.sh                       # evaluation mode: label reveal enabled
./reproduce.sh                                  # full rerun + comparison (~20 min)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_app.py
python3 docs/make_figures.py                    # regenerate documentation figures
```
**Environment:** Python 3.10, torch 2.12 (CUDA), torchvision 0.27, gradio 6, scikit-learn, pandas, matplotlib, Pillow, scipy, requests; Ollama with `qwen2.5:3b-instruct`.

## 10. File map
| File | Purpose |
|---|---|
| `prepare_data.py` | Perceptual-hash dedup, group-aware split → `artifacts/splits.csv` |
| `train.py` | Train ResNet-18, pick threshold, write predictions |
| `model.py` | Model, transforms, Grad-CAM, localization, drawing |
| `pipeline.py` | Image → result + heat map + marked scan |
| `llm.py` | Local LLM drafting, guardrails, rule checks, judge |
| `app.py` | Gradio review application |
| `eval_flags.py`, `eval_localization.py`, `eval_summaries.py` | Evaluations |
| `verify_reproduction.py`, `reproduce.sh` | Reproducibility check |
| `tests/test_app.py` | Application tests |
| `docs/` | This report, demo script, figures |
