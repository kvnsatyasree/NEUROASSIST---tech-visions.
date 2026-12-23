# Neuroassist: Brain MRI Review Assistant

An assistant that helps a radiologist review brain MRI slices. It **flags slices that may be abnormal**, shows **where** the model looked, and **drafts a short note**. The radiologist then accepts, edits or rejects it. **The radiologist makes the call.**

Trained and tested only on the open dataset provided (`Training/`: glioma, meningioma, pituitary, notumor; 5,712 2D slices).

## Pipeline

```
slice ──► ResNet-18 classifier ──► abnormality score = 1 − P(no tumor) ──► FLAG if ≥ threshold
                 │                                     + pattern guess (glioma / meningioma / pituitary)
                 └─► Grad-CAM heat map (what raised the score)
heat map ──► code turns it into text facts (side/region, size, % inside head)
classifier output + heat-map facts ──► local LLM (Qwen2.5-3B via Ollama, free, offline) ──► interpretation
code: exact-numbers sentence + LLM interpretation + "radiologist decides" ──► guardrail rule checks
                                         (fail → regenerate once → else rule-based fallback draft)
draft ──► radiologist edits ──► decision saved (artifacts/reviews.jsonl)
```

Design choices:
- **Leakage-safe split.** The dataset has many near-duplicate images (1,016 images in 343 groups). We perceptual-hash every image and keep each duplicate group inside one split (70/15/15). Without this, test scores are inflated.
- **Sensitivity first.** The threshold is set on the validation split so that at least 98% of tumor slices are flagged. A missed tumor costs more than an extra look.
- **Free and private.** The LLM runs locally (Ollama, Qwen2.5-3B-Instruct on a 6 GB laptop GPU). No API key; no scan or text leaves the machine.
- **Facts by code, wording by LLM.** The flag status, numbers and the "radiologist decides" sentence are written by code, so they are always exact. The LLM only writes the 1–2 sentence interpretation. It never sees the label, and it is told never to diagnose, measure or invent history.
- **Guardrails.** Every draft is rule-checked (flag contradiction, definitive diagnosis, mm/cm measurements, "lesion" on unflagged slices). A failing draft is regenerated once, then replaced by a clearly marked rule-based draft.

## Results

### Flags vs dataset labels (held-out test split, n = 852)

| Metric | Value (95% CI) |
|---|---|
| Sensitivity (tumor slices flagged) | **99.8%** (99.1–100.0) |
| Specificity (normal slices not flagged) | **97.8%** (95.0–99.1) |
| PPV / NPV | 99.2% / 99.6% |
| AUROC | 0.9995 |
| Missed tumors / false flags | 1 / 5 |
| 4-class pattern accuracy | 97.9% |

Per class: glioma 100% flagged, meningioma 99.5%, pituitary 100%, notumor 97.8% correctly left unflagged. ROC, confusion matrix and calibration are in `artifacts/flag_eval.png`, and the full numbers (including the threshold sweep and the missed/false-flag file lists) are in `artifacts/flag_metrics.json`.

### "Where to look" marking

On every flagged slice, the app outlines the **suspected region(s)** on the scan: region 1 in red ("check here first"), an optional region 2 in orange, a box and label for each, and a zoomed inset of region 1. The regions come from a multi-layer Grad-CAM (layer3 × layer4, averaged with a mirrored copy of the image). Only the brain counts: the skull band is ignored. Each region is the strongest connected area of the heat map.

The dataset has **no tumor outlines**, so overlap with the true tumor cannot be measured. Instead, `eval_localization.py` runs a **deletion test** on 150 flagged tumor slices. It blurs the marked box and compares the drop in the abnormality score with blurring random boxes of the same size inside the brain.

| Result | Value |
|---|---|
| Mean log-odds drop: marked region / random region | **1.31 / 0.76** |
| Marked region matters more than the random average | **77%** (pituitary 87%, meningioma 79%, glioma 64%) |
| Marked region beats all 5 random boxes | 47% |

We also tried occlusion maps, which were worse: covering patches with blank squares made the model react to the skull. Visual checks show the marking is usually on the tumor for pituitary and meningioma slices. For gliomas it is less reliable, and it sometimes lands next to the tumor or on normal anatomy (cerebellum, skull edge). This shows the classifier partly relies on shortcuts, so the marking is a pointer, not an outline.

### Summaries (LLM as judge)

`eval_summaries.py` (run twice: original and the `reproduce.sh` rerun) drafts notes for 38 test slices (8 per class + the classifier's own mistakes) and scores each one three ways:
1. **Rule checks:** flag consistency, no definitive diagnosis, no invented measurements, 2–4 sentences, limitations present, no "lesion" claim on unflagged slices, mentions the model's pattern when flagged.
2. **LLM as judge** (same local model): scores 1–5 on six criteria, and also answers yes/no fact-extraction questions ("does the draft say flagged?", "does it give a measurement?", "a definite diagnosis?"). The code compares these answers with the truth.
3. **Judge sanity check:** 15 good drafts are deliberately corrupted (wrong flag, definite diagnosis, invented measurement) to test whether the judge notices.

| Result (n = 38; run 1 / run 2) | Value |
|---|---|
| Raw LLM drafts passing all rule checks (first attempt) | **92.1% / 94.7%** |
| Final drafts passing all rule checks (after guardrails) | **100%** |
| Guardrail regenerations / fallbacks to rule-based draft | 7.9% / 5.3% (run 2: 5.3% / 5.3%) |
| Critical errors found by the judge in final drafts | 0% |
| Corrupted drafts caught: judge holistic score | 67% / 67% (missed every invented measurement) |
| Corrupted drafts caught: judge fact-extraction | **100% / 87%** (run 2 missed 2 of 5 invented measurements) |
| Corrupted drafts caught: rule checks | **100% / 100%** |
| Judge mean score 1–5, overall | 3.36 / 3.46 |

**What we learned about the judge.** The small judge's 1–5 scores are noisy. It gave "faithfulness 1" to drafts whose numbers are exactly right, with reasons that contradict its own critical-error answer. Its yes/no fact extraction is much better (100% and 87% of corrupted drafts over two runs), and our rule checks caught 100% in both runs. So we rely on **rules plus extraction for safety**, and treat the 1–5 scores as indicative only. A stronger judge model (or a human reviewer sample) is the next step. An earlier version where the LLM wrote the whole note scored only 45% on the rule checks: half the notes were one sentence long with no numbers. That result is why the notes are now part code, part LLM.

Results: `artifacts/summary_metrics.json`, `summary_eval.csv`, `judge_sanity.csv`; also shown in the app's Evaluation tab.

### Second AI check and confidence (test n = 852)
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

## Doctor portal (`portal.py`, started by `./run_demo.sh`)

**Adding slices to a scan.** On the Patients page, upload several files at once, upload again to add more, or use the **📷 Take photo** tab. Everything collects in the *scan tray* (3 or more slices is fine); **Run Neuroassist AI →** stores them as one dated scan. On a phone, tap the photo box and choose Camera. A laptop webcam on another device needs `HTTPS=1 HOST=0.0.0.0 ./run_demo.sh` (self-signed certificate; accept the browser warning once). Photos of a screen or film are outside images: they are accepted only with `ALLOW_EXTERNAL=1`, and their results are not validated.
Open http://127.0.0.1:7860 and log in. The demo account is `doctor` / `mri-review`; set `PORTAL_PASSWORD` before the first start to choose another password. Accounts are stored in `artifacts/portal/doctors.json` as salted PBKDF2 hashes.

| Screen | What it does |
|---|---|
| Dashboard | Counts of patients, scans, flagged scans waiting for review and reviewed scans. The worklist sorts scans waiting for review, most suspicious first. Also holds the open-dataset test worklist. |
| Patients | The doctor types in patient records. Upload a scan (several JPG/PNG slices or a .zip), see the visit and scan timeline, and add a patient. |
| MRI Analysis | Scan viewer with "where to look", a slice strip (🚩 marks flagged slices), the flag card (score, second AI, familiarity, confidence), the local-AI draft note, and doctor verification: confirm flag, false positive, no abnormality, or unsure. |
| Past vs Present Compare | Two scans of the same patient side by side, each with its own AI result. |
| Clinical Reports | Downloadable HTML patient report, model evaluation and limitations. |

**Doctor accounts and patients.**
- **Sign up:** a doctor signs up on the Sign up tab with name, email, mobile, hospital and password, then enters a 6-digit code sent by email or SMS. Codes expire after 10 minutes, allow 5 tries, and are stored only as hashes.
- **Login:** with email, phone or Doctor ID.
- **Own patients only:** each doctor sees only the patients they entered.
- **Patient records:** name, age, sex, phone, and hospital visits, each with a date, time and **report of the day**. The timeline lists visits and scans together, and every visit appears in the downloadable report.

To send real codes, set these before `./run_demo.sh`:
- **Email (for example Gmail with an app password):** `SMTP_HOST=smtp.gmail.com SMTP_USER=you@gmail.com SMTP_PASSWORD=<app password>`
- **SMS (Twilio):** `TWILIO_SID`, `TWILIO_TOKEN`, `TWILIO_FROM`

Without these the portal runs in **demo delivery mode**: the code is printed in the server terminal and in `artifacts/portal/outbox.log`, and the sign-up screen says so.

What the portal deliberately does not show, because the model cannot produce it: lesion size, volume, edema, midline shift, a diagnosis, or treatment advice. The highlighted area is where the AI looked, not a measurement. Patient records stay on this computer in `artifacts/portal/`; the AI does not read them. Uploads follow the competition rule: only open-dataset slices are accepted unless the portal is started with `ALLOW_EXTERNAL=1`. `UI=classic ./run_demo.sh` starts the original single-page app instead. Tests: `tests/test_portal.py` (4 tests).

## Competition safeguards
- **Only the open dataset.** Uploads are accepted only if they match an open-dataset slice by perceptual hash. Anything else is rejected. A matched train or validation slice carries a warning that its score is optimistic.
- **No ground truth during review.** The worklist shows anonymous slice IDs, because the file path contains the class folder. "Reveal dataset label" appears only with `TEST_MODE=1` and is also blocked on the server otherwise.
- **Results are slice-level on one open dataset**, not clinical diagnostic accuracy.

## Testing and reproducibility
- `tests/test_app.py`: 12 tests covering the Review tab, image and heat-map display, correct scores and flags, an editable AI note, the decision saved to `artifacts/reviews.jsonl`, the Evaluation and Limitations tabs, the competition rules, outside-image mode, and the second AI and familiarity report. **12/12 pass.** Evidence is in `artifacts/test_evidence/`.
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_app.py`
- `./reproduce.sh` reruns everything from the raw images (about 20 min) and compares the results with the reported snapshot in `artifacts/reported/` → `artifacts/reproduction_report.md`.

## Documentation
- `docs/TECHNICAL_REPORT.md`: methodology, results, limitations, compliance
- `docs/DEMO_SCRIPT.md`: live demo walkthrough and likely questions
- `docs/figures/`: architecture diagram and result charts (`python3 docs/make_figures.py`)

## What it cannot do
- It does not diagnose. The pattern guess is not histology.
- It works on single 2D slices only: no volume, no sequences or contrast, no prior scans.
- It knows only four labels. Stroke, bleeding, MS, metastases, infection, artefacts and other conditions are out of scope, and it may miss them without warning.
- It was tested only on this one open dataset (JPEGs from mixed sources). Performance on real hospital DICOM is unknown, and the near-perfect scores mainly show that this dataset is easy.
- The "where to look" marks are approximate. They show what drove the model, not a tumor outline, and they are weakest for gliomas.
- The drafting LLM is small (3B) and cannot see the image; it only rephrases the classifier output and a text description of the heat map.
- The summary judge is the same small AI. Its scores are not clinical validation.

## Run
```bash
cd mri_assistant
ollama serve &               # local LLM server; model: ollama pull qwen2.5:3b-instruct
python3 prepare_data.py      # dedup + split            (~1 min)
python3 train.py             # ResNet-18, 10 epochs       (~6 min on RTX 3050)
python3 eval_flags.py        # flag metrics + plots
python3 eval_localization.py # "where to look" deletion test (~1 min)
python3 eval_summaries.py    # drafts + LLM judge         (38 cases, ~10 min)
./run_demo.sh                # starts ollama if needed + app at http://127.0.0.1:7860
TEST_MODE=1 ./run_demo.sh    # evaluation only: enables "Reveal dataset label"
ALLOW_EXTERNAL=1 ./run_demo.sh   # testing only: analyse your own images too (not from the open dataset)
```
Requirements: torch 2.12, torchvision 0.27, gradio, requests, scikit-learn, pandas, matplotlib, Pillow, Ollama with `qwen2.5:3b-instruct`.
Any other Ollama model can be swapped in with `LLM_MODEL=... JUDGE_MODEL=...`.
