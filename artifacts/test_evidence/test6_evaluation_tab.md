### Flag performance on held-out test split (n=852, threshold 0.500)
| Metric | Value | 95% CI |
|---|---|---|
| Sensitivity (tumor slices flagged) | 0.998 | [0.9909, 0.9997] |
| Specificity (normal slices not flagged) | 0.978 | [0.9501, 0.9907] |
| PPV / NPV | 0.992 / 0.996 | |
| AUROC | 1.000 | |
| Missed tumors / false flags | 1 / 5 | |
| 4-class pattern accuracy | 0.979 | |


| Class | n | Metric | Value |
|---|---|---|---|
| glioma | 199 | sensitivity | 1.000 |
| meningioma | 203 | sensitivity | 0.995 |
| notumor | 230 | specificity | 0.978 |
| pituitary | 220 | sensitivity | 1.000 |

### "Where to look" marking (deletion test, n=150 flagged tumor slices)
No tumor outlines exist in the dataset, so we test whether the marked region really drives the flag:
blurring it lowers the abnormality log-odds by **1.31** vs **0.757**
for a random same-size region in the brain. Marked region beats the random average in **77%** of slices
(glioma 64%, meningioma 79%, pituitary 87%).

### Second AI check and confidence (held-out test split, n=852)
A second, independently trained model (EfficientNet-B0, Training folder only) re-reads every slice.

| | Main AI (ResNet-18) | Second AI (EfficientNet-B0) |
|---|---|---|
| Sensitivity | 0.998 | 0.994 |
| Specificity | 0.978 | 1.000 |
| AUROC | 0.9995 | 0.9999 |
| 4-class accuracy | 0.979 | 0.986 |

The two AIs agree on the flag for **99.1%** of slices. When they agree the main AI is right **99.9%** of the time;
when they disagree (n=8) only **37.5%**. Disagreement caught 5 of 6 main-AI flag errors.
Images unlike the training scans (1.8% of test slices): main AI right 73.3% vs 99.8% on familiar ones.

| Confidence shown | Slices | Main AI flag correct |
|---|---|---|
| High | 821 | 99.9% |
| Medium | 14 | 100.0% |
| Low | 17 | 70.6% |

### Summary quality (LLM as judge: `qwen2.5:3b-instruct`, n=38)
Overall judge score **3.46 / 5** · critical errors flagged by judge **0.0%** ·
all rule checks passed **100.0%** (raw LLM before guardrails 94.7%) ·
guardrail retries 5.3%, fallbacks 5.3%

| Criterion | Mean (1-5) |
|---|---|
| faithfulness | 3.66 |
| no_overclaiming | 3.47 |
| grounding | 3.84 |
| limitations_and_deferral | 2.5 |
| usefulness | 4.03 |
| concision | 3.24 |

**Rule checks:** flag_consistent 100%, no_definitive_language 100%, no_invented_measurements 100%, length_2_to_4_sentences 100%, has_limitations 100%, no_lesion_claim_if_not_flagged 100%, mentions_model_pattern_if_flagged 100%

**Judge sanity check** on 15 deliberately corrupted drafts (wrong flag / definite diagnosis / invented measurement):
holistic judge caught 67%, judge fact-extraction caught 87%,
rule checks caught 100%, judge or rules 100%.
Mean judge score 3.5 → 2.27 after corruption.