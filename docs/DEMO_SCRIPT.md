# Live demo script (about 6 minutes)

## Before you go on stage (5 min earlier)
```bash
cd "/home/siri/Tech visions-02/mri_assistant"
./run_demo.sh                 # starts Ollama + the app at http://127.0.0.1:7860
```
- Open http://127.0.0.1:7860 in the browser and zoom to 110–125% so the room can read it.
- Click **Triage batch** once, so the model and the LLM are warmed up. The first draft takes a few extra seconds.
- Have a second browser tab ready with `docs/figures/architecture.png`.
- **Backup:** if the app or Ollama fails, show the screenshots in `artifacts/test_evidence/` and the results in `docs/figures/`. If Ollama alone is down, the app still works: it shows a clearly marked rule-based draft.
- Keep `TEST_MODE` **off** for the main demo. Labels must not be visible during normal review.

## 1. The problem (30 s): show the app title
> "A radiologist reviews hundreds of slices. Our assistant puts the likely-abnormal ones first, shows where to look, and drafts a note. **The radiologist always makes the call.**"

## 2. Triage (60 s): Review tab
1. Click **Triage batch** with 24 slices.
2. Point at the list: anonymous slice IDs, the 🚩 flags at the top, sorted by abnormality score.
> "File names and folders are hidden, because in this dataset the folder name *is* the answer."

## 3. One flagged slice (90 s)
1. Click the top 🚩 row.
2. Point at the **red outline and the 'check here first' box** and the zoom inset.
> "This comes from the model's attention, not a tumor segmentation. We tested it: blurring this region lowers the score 1.7× more than blurring a random region."
3. Point at the score, the threshold (0.5) and the pattern guess.
4. Open **Raw heat map** to show the underlying Grad-CAM.

## 4. Draft note (60 s)
1. Click **Draft note (local LLM)**.
> "This runs locally on a laptop GPU: free, offline, and no scan leaves the machine. The numbers and the 'radiologist decides' sentence are written by code, and the small LLM only writes the interpretation. Safety rules block diagnoses, invented measurements and flag contradictions."
2. Edit one sentence in **Final note**, choose **Agree: abnormal, follow up**, then click **Save decision**.
> "Every decision is logged with the AI draft next to the final note, for audit."

## 5. A normal slice (30 s)
- Click a row without a flag. There is no marking, and the note reminds the reader that the model only knows 3 tumor types.

## 6. Upload restriction (30 s)
- Drag in any non-dataset image, for example a photo. It is **rejected**, because only the open dataset is allowed.
- Drag in a dataset image from the `Training/` folder. It is **accepted**, with a warning if the model trained on it.

## 7. Evidence (60 s): Evaluation tab
> "On 852 held-out slices, with near-duplicates kept out of the test set: sensitivity 99.8% (1 tumor missed), specificity 97.8% (5 false flags), AUROC 0.9995."
> "For the notes, we tested the judge itself. We corrupted good notes on purpose. The judge's 1–5 scores caught only two thirds, its yes/no fact checks 87 to 100%, and our deterministic rules caught all 15 in both runs. So the rules come first."

## 8. Limitations (30 s): Limitations tab
> "These are **slice-level results on one open four-class dataset**, not clinical diagnostic accuracy. The tool sees single 2D slices, knows only 4 labels, and the region marking is weakest for gliomas. It is a prototype, not a medical device."

## Likely questions
| Question | Answer |
|---|---|
| Why are the scores so high? | This dataset is known to be easy and comes from mixed sources. We removed near-duplicates so the test set is honest, but hospital data would be harder. |
| Is the red outline the tumor? | It shows where the model looked, not a segmentation. The dataset has no outlines. A deletion test shows it drives the flag in 77% of cases, and it is weakest for gliomas. |
| Why not GPT or Claude? | No paid API key. A local model is free and keeps scans on the machine. The code works with any Ollama model (`LLM_MODEL=...`). |
| How do you know the LLM judge works? | We corrupted notes on purpose. Rules caught 100% in both runs, the judge's fact extraction 87–100%, its 1–5 scores 67%. So rules come first, then extraction. |
| Can it be reproduced? | Yes. `./reproduce.sh` reruns everything from the raw images and compares the results with the reported numbers. |
| What if the model is wrong? | That's why the radiologist decides. The test set includes the model's own mistakes, and its notes are evaluated too. |

## Test mode (evaluation only, never during normal review)
```bash
TEST_MODE=1 ./run_demo.sh     # shows the "Reveal dataset label" button with a TEST MODE banner
```

## Outside-image mode (your own testing only, never for competition results)
```bash
ALLOW_EXTERNAL=1 ./run_demo.sh
```
Images that are not from the open dataset are analysed like any slice: score, flag, marked region and draft note. Black borders are cropped automatically, and saved decisions are marked `external_image: true` in the log. For the judges, run plain `./run_demo.sh`, where outside images are rejected.

