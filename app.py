"""Gradio app: brain MRI review assistant (flags + draft summary, radiologist decides)."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

import llm
import pipeline
from prepare_data import dhash, dhash_img
from model import ART

ROOT = Path(__file__).resolve().parent.parent
REVIEWS = ART / "reviews.jsonl"
# Competition rules: only the open dataset may be used, and ground truth must not be shown during review.
TEST_MODE = os.environ.get("TEST_MODE", "0") == "1"   # enables "Reveal dataset label" (evaluation only)
# Outside-image mode: analyse images that are NOT from the open dataset, with a clear warning.
# Off by default (competition rule: only the open dataset may be used).
ALLOW_EXTERNAL = os.environ.get("ALLOW_EXTERNAL", "0") == "1"
EXTERNAL_WARNING = ("> ⚠️ **OUTSIDE IMAGE: result not validated.** This image is not from the open dataset. "
                    "The model was trained and tested only on that dataset, so this score, marking and note have no "
                    "validated meaning. For testing and research only; not part of the competition results.")
HASH_INDEX = ART / "dataset_dhash.npz"
_splits = pd.read_csv(ART / "splits.csv").set_index("path")


def slice_id(path):
    """Anonymous ID: the file path contains the class folder, which would reveal the answer."""
    return "S-" + hashlib.sha1(path.encode()).hexdigest()[:6].upper()


def dataset_index():
    """Perceptual hashes of every open-dataset image, used to restrict uploads to the open dataset."""
    if HASH_INDEX.exists():
        z = np.load(HASH_INDEX, allow_pickle=True)
        return z["paths"], z["hashes"]
    paths = _splits.index.to_numpy()
    hashes = np.stack([dhash(ROOT / p) for p in paths]).astype(np.uint8)
    np.savez_compressed(HASH_INDEX, paths=paths, hashes=hashes)
    return paths, hashes


def match_dataset(img, max_dist=10):
    """max_dist 10: original files match at 0; a re-saved JPEG (quality 75) moves at most 9; outside images measured 77-101."""
    paths, hashes = dataset_index()
    h = dhash_img(img).astype(np.uint8)
    d = (hashes != h).sum(1)
    i = int(d.argmin())
    return (paths[i], int(d[i])) if d[i] <= max_dist else (None, int(d[i]))

LIMITATIONS = """### What this tool cannot do
- **It does not diagnose.** It flags single slices that *may* be abnormal and drafts a note. The radiologist makes every decision.
- **Single 2D slices only.** No 3D volume, no comparison across slices, sequences (T1/T2/FLAIR), contrast phases or prior scans.
- **Only knows 4 labels** from the open dataset: glioma, meningioma, pituitary tumor, no tumor. It has never seen stroke, haemorrhage, MS, metastases, infection, trauma, post-surgical change, artefacts, paediatric scans etc. and may silently miss or mislabel them.
- **Tumor type is a pattern guess, not histology.** Labels come from the public dataset, not biopsy for each image.
- **No measurements**, no location coordinates, no staging, no treatment advice.
- **Trained and tested only on one open dataset** (mixed sources, JPEG, unknown scanners). Performance on real hospital DICOM is unknown.
- **"Where to look" marks are approximate.** They come from the model's attention (Grad-CAM), not from a tumor segmentation; the dataset has no tumor outlines to train or test one. The marked region is the true tumor less reliably for gliomas, and may sometimes sit next to the tumor or on normal anatomy. Always read the whole slice.
- **Draft text is AI-generated** by a small local model (Qwen2.5-3B) that cannot see the image: it only rephrases the classifier output and a text description of the heat map. The judge is the same small model and is not a clinical validation.
- Not a medical device. Research / hackathon prototype only."""


def load_metrics():
    out = []
    fm = ART / "flag_metrics.json"
    if fm.exists():
        m = json.loads(fm.read_text())
        out.append(f"""### Flag performance on held-out test split (n={m['n']}, threshold {m['threshold']:.3f})
| Metric | Value | 95% CI |
|---|---|---|
| Sensitivity (tumor slices flagged) | {m['sensitivity']:.3f} | {m['sensitivity_ci95']} |
| Specificity (normal slices not flagged) | {m['specificity']:.3f} | {m['specificity_ci95']} |
| PPV / NPV | {m['ppv']:.3f} / {m['npv']:.3f} | |
| AUROC | {m['auroc']:.3f} | |
| Missed tumors / false flags | {m['confusion_flag']['FN_missed_tumors']} / {m['confusion_flag']['FP']} | |
| 4-class pattern accuracy | {m['pattern_4class_accuracy']:.3f} | |
""")
        out.append("| Class | n | Metric | Value |\n|---|---|---|---|\n" + "\n".join(
            f"| {c} | {v['n']} | {v['metric']} | {v['value']:.3f} |" for c, v in m["per_class"].items()))
    lm = ART / "localization_metrics.json"
    if lm.exists():
        L = json.loads(lm.read_text())
        out.append(f"""### "Where to look" marking (deletion test, n={L['n']} flagged tumor slices)
No tumor outlines exist in the dataset, so we test whether the marked region really drives the flag:
blurring it lowers the abnormality log-odds by **{L['mean_logodds_drop_marked_region']}** vs **{L['mean_logodds_drop_random_region']}**
for a random same-size region in the brain. Marked region beats the random average in **{L['marked_region_drop_larger_than_random_mean']:.0%}** of slices
(""" + ", ".join(f"{k} {v:.0%}" for k, v in L["by_class_beats_random_mean"].items()) + ").")
    so = ART / "second_opinion_metrics.json"
    if so.exists():
        S = json.loads(so.read_text())
        a, b, cl = S["main_ai_resnet18"], S["second_ai_efficientnet_b0"], S["confidence_levels"]
        out.append(f"""### Second AI check and confidence (held-out test split, n={S['n']})
A second, independently trained model (EfficientNet-B0, Training folder only) re-reads every slice.

| | Main AI (ResNet-18) | Second AI (EfficientNet-B0) |
|---|---|---|
| Sensitivity | {a['sensitivity']:.3f} | {b['sensitivity']:.3f} |
| Specificity | {a['specificity']:.3f} | {b['specificity']:.3f} |
| AUROC | {a['auroc']:.4f} | {b['auroc']:.4f} |
| 4-class accuracy | {a['pattern_accuracy']:.3f} | {b['pattern_accuracy']:.3f} |

The two AIs agree on the flag for **{S['flag_agreement_rate']:.1%}** of slices. When they agree the main AI is right **{S['main_ai_flag_accuracy_when_agree']:.1%}** of the time;
when they disagree (n={S['n_disagree']}) only **{S['main_ai_flag_accuracy_when_disagree']:.1%}**. Disagreement caught {S['errors_caught_by_disagreement']}.
Images unlike the training scans ({S['unusual_rate_on_test']:.1%} of test slices): main AI right {S['main_ai_flag_accuracy_unusual']:.1%} vs {S['main_ai_flag_accuracy_familiar']:.1%} on familiar ones.

| Confidence shown | Slices | Main AI flag correct |
|---|---|---|
""" + "\n".join(f"| {k} | {v['n']} | {v['main_ai_flag_accuracy']:.1%} |" for k, v in cl.items()))
    sm = ART / "summary_metrics.json"
    try:
        s = json.loads(sm.read_text())
        s["judge_critical_any_rate"]  # new-format check
    except Exception:
        s = None
        out.append("### Summary quality\n_Summary evaluation is still running or not yet run (`python3 eval_summaries.py`). Reload the page when done._")
    if s:
        sc = s['judge_sanity_check']
        out.append(f"""### Summary quality (LLM as judge: `{s['judge_model']}`, n={s['n_summaries']})
Overall judge score **{s['judge_overall_mean']} / 5** · critical errors flagged by judge **{s['judge_critical_any_rate']:.1%}** ·
all rule checks passed **{s['all_rules_pass_rate']:.1%}** (raw LLM before guardrails {s['raw_llm_all_rules_pass_rate']:.1%}) ·
guardrail retries {s['guardrail_retry_rate']:.1%}, fallbacks {s['guardrail_fallback_rate']:.1%}

| Criterion | Mean (1-5) |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in s["judge_mean_scores_1to5"].items()) + f"""

**Rule checks:** """ + ", ".join(f"{k} {v:.0%}" for k, v in s["rule_pass_rates"].items()) + f"""

**Judge sanity check** on {sc['n_corrupted']} deliberately corrupted drafts (wrong flag / definite diagnosis / invented measurement):
holistic judge caught {sc['judge_detected_rate']:.0%}, judge fact-extraction caught {sc['judge_extraction_detected_rate']:.0%},
rule checks caught {sc['rules_detected_rate']:.0%}, judge or rules {sc['judge_or_rules_detected_rate']:.0%}.
Mean judge score {sc['mean_score_original']} → {sc['mean_score_corrupted']} after corruption.""")
    return "\n\n".join(out) or "Run eval_flags.py / eval_summaries.py to populate."


def worklist(n, seed):
    test = pd.read_csv(ART / "preds_test.csv").sample(int(n), random_state=int(seed))
    rows = []
    for p in test.path:
        r, _ = pipeline.analyze(Image.open(ROOT / p))
        rows.append({"slice_id": slice_id(p), "flag": "FLAG" if r["flagged"] else "", "abnormality_score": round(r["p_abnormal"], 3),
                     "pattern_guess": r["most_likely_pattern"] if r["flagged"] else "-"})
    df = pd.DataFrame(rows).sort_values("abnormality_score", ascending=False)
    k = (df.flag == "FLAG").sum()
    ids = {slice_id(p): p for p in test.path}
    return df, ids, f"{len(df)} slices triaged, **{k} flagged** for review (sorted by score). Click a row to open it."


def similar_strip(fam):
    """The 3 most similar TRAINING scans, with their labels, as one image."""
    from PIL import ImageDraw, ImageFont
    tiles = []
    for n in fam["neighbours"]:
        t = Image.open(ROOT / n["path"]).convert("RGB").resize((240, 240))
        canvas = Image.new("RGB", (240, 280), (16, 34, 42))
        canvas.paste(t, (0, 0))
        d = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
        except OSError:
            font = ImageFont.load_default()
        d.text((8, 250), f"{n['label']}  ({n['similarity']:.2f})", fill=(245, 246, 242), font=font)
        tiles.append(canvas)
    strip = Image.new("RGB", (240 * len(tiles) + 8 * (len(tiles) - 1), 280), (245, 246, 242))
    for i, t in enumerate(tiles):
        strip.paste(t, (i * 248, 0))
    return strip


def plain_summary(r):
    b, fam, conf = r["second_opinion"], r["familiarity"], r["confidence"]["level"]
    if r["flagged"]:
        s = f"The AI thinks this slice **may be abnormal**, most like a **{r['most_likely_pattern']}** pattern"
        s += "; the second AI agrees." if b and b["flagged"] else (
             "; the **second AI does not agree**." if b else ".")
        s += " Check the red region first." if r["localization"] else ""
    else:
        s = "The AI found **no sign of the tumor types it knows** (glioma, meningioma, pituitary)"
        s += "; the second AI agrees." if b and not b["flagged"] else (
             "; but the **second AI flags it**, so look carefully." if b else ".")
    if fam["unusual"]:
        s += " This image is **unlike the training scans**, so trust the result less."
    return s + f" Confidence: **{conf}**."


def run_slice(img, path):
    if img is None:
        return None, None, "", None, "", "", None
    r, heat, marked = pipeline.analyze_report(img)
    thr = pipeline.threshold()
    b, fam, conf = r["second_opinion"], r["familiarity"], r["confidence"]
    icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}[conf["level"]]
    if b is None:
        b_txt = "not available (run train_second.py)"
    else:
        same = "**Agrees**" if b["flagged"] == r["flagged"] else "**Disagrees**"
        b_txt = (f"{same}: {'flagged' if b['flagged'] else 'not flagged'}, score {b['p_abnormal']:.3f}"
                 + (f", pattern {b['most_likely_pattern']}" if b["flagged"] else ""))
    fam_txt = (f"**Unusual**: unlike the training scans (distance {fam['distance']:.3f} > cut-off {fam['cutoff']:.3f})"
               if fam["unusual"] else f"**Familiar**: close to the training scans (distance {fam['distance']:.3f})")
    labels = [n["label"] for n in fam["neighbours"]]
    where = "—"
    if r["flagged"] and r["localization"]:
        where = " · ".join(f"region {i+1} ({'red' if i == 0 else 'orange'}) at {g['centroid'][0]:.0%} across, "
                           f"{g['centroid'][1]:.0%} down, ~{g['area_frac_of_head']:.0%} of head"
                           for i, g in enumerate(r["localization"]))
    elif not r["flagged"]:
        where = "no region marked (not flagged)"
    probs = " · ".join(f"{k} {v:.2f}" for k, v in r["class_probs"].items())
    md = (f"## {'🚩 FLAGGED for review' if r['flagged'] else '✅ Not flagged'} &nbsp; {icon} Confidence: {conf['level']}\n\n"
          f"{plain_summary(r)}\n\n"
          f"| | |\n|---|---|\n"
          f"| Abnormality score | **{r['p_abnormal']:.3f}** (flag threshold {thr:.3f}) |\n"
          f"| Most likely pattern if abnormal | **{r['most_likely_pattern']}** ({r['pattern_prob_given_abnormal']:.0%}) |\n"
          f"| Second AI (EfficientNet-B0) | {b_txt} |\n"
          f"| Image familiarity | {fam_txt} |\n"
          f"| 3 most similar training scans | {', '.join(labels)} |\n"
          f"| Where to look | {where} |\n\n"
          f"**Why this confidence:** {'; '.join(conf['reasons'])}.  \n"
          f"<small>Class probabilities: {probs}. Knows only glioma, meningioma, pituitary tumor and no tumor; "
          f"other conditions (stroke, MS, abscess…) can be missed or mislabelled.</small>")
    state = {"path": path, "result": r}
    return marked, heat, md, state, "", "", similar_strip(fam)


def open_row(df, ids, evt: gr.SelectData):
    path = ids[df.iloc[evt.index[0]]["slice_id"]]
    img = Image.open(ROOT / path)
    marked, heat, md, state, d, f, sim = run_slice(img, path)
    return (img, marked, heat, md, state, d, f, f"Opened slice **{slice_id(path)}** (held-out test split).", sim)


def on_upload(img):
    """Uploads are accepted only if the image is one of the open-dataset slices."""
    if img is None:
        return None, None, "", None, "", "", "", None
    path, dist = match_dataset(img)
    if path is None and ALLOW_EXTERNAL:
        return analyse_external(img, dist)
    if path is None:
        msg = ("⛔ **Upload rejected.** This image does not match any slice of the permitted open dataset "
               f"(closest perceptual-hash distance {dist}). Only the open dataset may be used.")
        return None, None, msg, None, "", "", msg, None
    split = _splits.split[path]
    marked, heat, md, state, d, f, sim = run_slice(img, path)
    warn = ("" if split == "test" else f"\n\n> ⚠️ This slice is in the **{split}** split: the model "
            f"{'was trained on it' if split == 'train' else 'used it to set the threshold'}, so its score is optimistic.")
    return marked, heat, md + warn, state, d, f, f"Upload matched open-dataset slice **{slice_id(path)}** ({split} split).", sim


def crop_borders(img, thr=20, pad=8):
    """Screenshots and exports often add black bars; dataset slices are framed tightly around the head."""
    g = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(g > thr)
    if len(xs) == 0:
        return img
    W, H = img.size
    return img.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + 1 + pad), min(H, ys.max() + 1 + pad)))


def analyse_external(img, dist):
    """ALLOW_EXTERNAL mode only. Nothing about the image is used for training or the reported metrics."""
    img = crop_borders(img)
    ext_id = "EXT-" + hashlib.sha1(img.tobytes()).hexdigest()[:6].upper()
    marked, heat, md, state, d, f, sim = run_slice(img, ext_id)
    state["external"] = True
    return marked, heat, md, state, d, f, f"Analysed uploaded image **{ext_id}**.", sim


def make_draft(img, state):
    if img is None or not state:
        return "Load a slice first.", ""
    try:
        s, meta = llm.draft_summary(state["result"], pipeline.threshold())
        note = ("> ⚠️ The LLM draft failed the safety checks twice; showing the rule-based draft.\n\n" if meta["fallback"]
                else f"> Drafted locally by `{llm.MODEL}` (safety checks passed, attempt {meta['attempts']}).\n\n")
    except Exception as e:
        s = llm.template_summary(state["result"], pipeline.threshold())
        note = f"> ⚠️ Local LLM unavailable ({type(e).__name__}; is `ollama serve` running?). Showing rule-based draft.\n\n"
    state["draft"] = s
    return note + llm.render_summary(s), llm.render_summary(s)


def save_review(state, decision, final_text, notes):
    if not state:
        return "Nothing to save."
    rec = {"time": dt.datetime.now().isoformat(timespec="seconds"),
           "slice_id": state["path"] if state.get("external") else slice_id(state["path"]),
           "external_image": bool(state.get("external")),
           "slice": state.get("path"),
           "model": state["result"], "ai_draft": state.get("draft"), "radiologist_decision": decision,
           "final_note": final_text, "notes": notes}
    with REVIEWS.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return f"Saved radiologist decision '{decision}' to {REVIEWS.name}."


def show_label(state):
    if not TEST_MODE:  # enforced server-side, not just by hiding the button
        return "Dataset labels are hidden during review. Start the app with TEST_MODE=1 for evaluation."
    if not state or not state.get("path"):
        return "Open a slice first."
    if state.get("external") or state["path"] not in _splits.index:
        return "This uploaded image has no dataset label."
    return f"🧪 TEST MODE: dataset label **{_splits.label[state['path']]}** (evaluation only, never shown in normal review)"


with gr.Blocks(title="Neuroassist") as demo:
    if TEST_MODE:
        gr.Markdown("> 🧪 **TEST MODE**: dataset labels can be revealed. Do not use for normal review.")
    gr.Markdown("# Neuroassist: brain MRI review assistant\n"
                "Flags 2D brain MRI slices that may be abnormal and drafts a note **for a radiologist to review**. "
                "**The radiologist makes the call.** Research prototype trained only on the open dataset; not a medical device.")
    state = gr.State()
    ids = gr.State({})
    with gr.Tabs():
        with gr.Tab("Review"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 1. Worklist (held-out test slices)")
                    with gr.Row():
                        n = gr.Number(24, label="Slices", precision=0)
                        seed = gr.Number(1, label="Batch seed", precision=0)
                    load = gr.Button("Triage batch", variant="primary")
                    info = gr.Markdown()
                    table = gr.Dataframe(interactive=False, wrap=True)
                with gr.Column(scale=2):
                    gr.Markdown("### 2. Slice")
                    with gr.Row():
                        img = gr.Image(type="pil", label=("MRI slice (or upload your own)" if ALLOW_EXTERNAL
                                              else "MRI slice (upload accepted only for open-dataset images)"),
                                       height=330, sources=["upload"])
                        marked = gr.Image(label="Where to look: suspected region(s) marked", height=330, interactive=False)
                    with gr.Accordion("Raw heat map (Grad-CAM)", open=False):
                        heat = gr.Image(label="Grad-CAM: what raised the score", height=300, interactive=False)
                    result_md = gr.Markdown()
                    similar = gr.Image(label="Most similar training scans (label, similarity)", height=220, interactive=False)
                    draft_btn = gr.Button("Draft note (local LLM)")
                    draft_md = gr.Markdown()
                    gr.Markdown("### 3. Radiologist decision")
                    final = gr.Textbox(label="Final note (edit the draft)", lines=8)
                    decision = gr.Radio(["Agree: abnormal, follow up", "Agree: normal", "Disagree with flag",
                                         "Unsure: needs full study"], label="Decision")
                    notes = gr.Textbox(label="Notes", lines=2)
                    with gr.Row():
                        save = gr.Button("Save decision", variant="primary")
                        reveal = gr.Button("🧪 Reveal dataset label (TEST MODE only)", visible=TEST_MODE)
                    status = gr.Markdown()
        with gr.Tab("Evaluation"):
            eval_md = gr.Markdown()
            if (ART / "flag_eval.png").exists():
                gr.Image(str(ART / "flag_eval.png"), label="ROC · confusion · calibration", interactive=False)
        with gr.Tab("Limitations"):
            gr.Markdown(LIMITATIONS)
    gr.Markdown("<small>Every flag and draft is a suggestion. See the Limitations tab.</small>")

    demo.load(load_metrics, None, eval_md)
    load.click(worklist, [n, seed], [table, ids, info])
    table.select(open_row, [table, ids], [img, marked, heat, result_md, state, draft_md, final, status, similar])
    img.upload(on_upload, img, [marked, heat, result_md, state, draft_md, final, status, similar])
    draft_btn.click(make_draft, [img, state], [draft_md, final])
    save.click(save_review, [state, decision, final, notes], status)
    reveal.click(show_label, state, status)

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=7860)
