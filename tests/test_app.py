"""Application tests: the five required checks, the two extra tabs, and the competition rules.

Run:  cd mri_assistant && python3 -m pytest -v tests/test_app.py
Evidence (images, drafts, saved review record, page config, report) is written to artifacts/test_evidence/.
Requires the local LLM (ollama serve) for test 4; it falls back to the rule-based draft if Ollama is down
and the test records which one was used.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
os.environ["TEST_MODE"] = "0"  # test the normal-review configuration

import app  # noqa: E402
import pipeline  # noqa: E402

ROOT = HERE.parent
EVID = HERE / "artifacts" / "test_evidence"
EVID.mkdir(parents=True, exist_ok=True)
PREDS = pd.read_csv(HERE / "artifacts" / "preds_test.csv")
CLASS_WORDS = ["glioma", "meningioma", "notumor", "pituitary", "Tr-gl", "Tr-me", "Tr-no", "Tr-pi", "Training/"]


def first_flagged_path():
    return PREDS[(PREDS.flagged == 1) & (PREDS.label == "pituitary")].path.iloc[0]


class Evt:  # stand-in for gr.SelectData
    def __init__(self, row):
        self.index = [row, 0]


# ---------------------------------------------------------------- 1. Review tab opens
def test_1_review_tab_and_tabs_exist():
    cfg = app.demo.get_config_file()
    labels = [c.get("props", {}).get("label") for c in cfg["components"]]
    for tab in ("Review", "Evaluation", "Limitations"):
        assert tab in labels, f"tab {tab} missing"
    (EVID / "page_component_labels.json").write_text(json.dumps([l for l in labels if l], indent=1))


def test_1b_worklist_loads_and_hides_answers():
    df, ids, info = app.worklist(24, 1)
    assert len(df) == 24 and "flagged" in info
    assert list(df.columns) == ["slice_id", "flag", "abnormality_score", "pattern_guess"]
    text = df.to_string()
    for w in CLASS_WORDS[4:]:
        assert w not in text, f"worklist leaks file name/folder '{w}'"
    assert all(v.startswith("Training/") for v in ids.values())  # mapping kept server-side in gr.State
    assert df.abnormality_score.is_monotonic_decreasing
    df.to_csv(EVID / "worklist_seed1.csv", index=False)


# ---------------------------------------------------------------- 2. MRI image + heat map displayed
def test_2_image_heatmap_and_marking_displayed():
    df, ids, _ = app.worklist(24, 1)
    row = int(np.flatnonzero(df.flag.values == "FLAG")[0])
    img, marked, heat, md, state, draft, final, status, similar = app.open_row(df, ids, Evt(row))
    for name, im in (("slice", img), ("marked", marked), ("heatmap", heat)):
        assert isinstance(im, Image.Image) and min(im.size) >= 224, name
        im.convert("RGB").save(EVID / f"test2_{name}.jpg")
    # the marked image must differ from the raw slice (outline drawn) for a flagged slice
    a = np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.int16)
    b = np.asarray(marked.convert("RGB").resize((256, 256)), dtype=np.int16)
    assert np.abs(a - b).mean() > 1.0
    assert "Where to look" in md and state["result"]["localization"]


# ---------------------------------------------------------------- 3. Flagged slices show correct scores
def test_3_scores_match_evaluated_predictions():
    df, ids, _ = app.worklist(40, 3)
    ref = PREDS.set_index("path")
    for _, r in df.iterrows():
        p = ids[r.slice_id]
        assert abs(r.abnormality_score - ref.p_abnormal[p]) < 2e-3, p
        assert (r.flag == "FLAG") == bool(ref.flagged[p]), p
        if r.flag == "FLAG":
            tumor_cols = ["p_glioma", "p_meningioma", "p_pituitary"]
            assert r.pattern_guess == ref.loc[p, tumor_cols].astype(float).idxmax()[2:], p
    # slice view shows the same score and threshold
    p = first_flagged_path()
    _, _, md, state, *_ = app.run_slice(Image.open(ROOT / p), p)
    assert f"{ref.p_abnormal[p]:.3f}" in md and "FLAGGED" in md and f"{pipeline.threshold():.3f}" in md
    (EVID / "test3_slice_panel.md").write_text(md)


# ---------------------------------------------------------------- 4. AI summary generated + editable
def test_4_summary_generated_and_editable():
    p = first_flagged_path()
    img = Image.open(ROOT / p)
    _, _, _, state, *_ = app.run_slice(img, p)
    shown, editable = app.make_draft(img, state)
    assert "FLAGGED for review" in editable and "Not a diagnosis" in editable
    assert "radiologist decides" in editable.lower()
    used_llm = "Drafted locally" in shown
    (EVID / "test4_draft.md").write_text(shown)
    # the final-note textbox is an editable component
    cfg = app.demo.get_config_file()
    box = [c for c in cfg["components"] if c.get("props", {}).get("label") == "Final note (edit the draft)"][0]
    assert box["props"].get("interactive") is not False
    (EVID / "test4_llm_used.txt").write_text(f"local LLM used: {used_llm} ({app.llm.MODEL})\n")


# ---------------------------------------------------------------- 5. Decision saved to reviews.jsonl
def test_5_decision_saved_to_reviews_jsonl():
    assert app.REVIEWS == HERE / "artifacts" / "reviews.jsonl"
    p = first_flagged_path()
    img = Image.open(ROOT / p)
    _, _, _, state, *_ = app.run_slice(img, p)
    app.make_draft(img, state)
    before = app.REVIEWS.read_bytes() if app.REVIEWS.exists() else b""
    try:
        msg = app.save_review(state, "Agree: abnormal, follow up", "Edited note: AUTOMATED TEST", "automated test")
        assert "Saved" in msg
        last = json.loads(app.REVIEWS.read_text().strip().splitlines()[-1])
        assert last["radiologist_decision"] == "Agree: abnormal, follow up"
        assert last["final_note"] == "Edited note: AUTOMATED TEST"
        assert last["slice_id"] == app.slice_id(p) and last["ai_draft"] and last["model"]["flagged"]
        (EVID / "test5_saved_record.json").write_text(json.dumps(last, indent=1, default=str))
    finally:  # do not leave test records in the real review log
        app.REVIEWS.write_bytes(before)


# ---------------------------------------------------------------- 6. Evaluation + Limitations tabs
def test_6_evaluation_and_limitations_content():
    md = app.load_metrics()
    for key in ("Sensitivity", "Specificity", "AUROC", "Where to look", "Summary quality", "Judge sanity check"):
        assert key in md, key
    assert (HERE / "artifacts" / "flag_eval.png").exists()
    for key in ("does not diagnose", "Single 2D slices", "Only knows 4 labels", "approximate"):
        assert key.lower() in app.LIMITATIONS.lower(), key
    (EVID / "test6_evaluation_tab.md").write_text(md)


# ---------------------------------------------------------------- 7. Competition rules
def test_7a_upload_outside_open_dataset_rejected():
    rng = np.random.default_rng(0)
    foreign = Image.fromarray(rng.integers(0, 255, (512, 512), dtype=np.uint8))
    out = app.on_upload(foreign)
    assert out[0] is None and "rejected" in out[2].lower()
    # a real photo-like edit of a dataset image that is heavily changed is also rejected
    p = first_flagged_path()
    flipped = Image.open(ROOT / p).transpose(Image.FLIP_TOP_BOTTOM)
    assert app.on_upload(flipped)[0] is None


def test_7b_upload_of_open_dataset_image_accepted():
    p = first_flagged_path()
    out = app.on_upload(Image.open(ROOT / p))
    assert out[0] is not None and "matched open-dataset slice" in out[6]
    train_p = pd.read_csv(HERE / "artifacts" / "splits.csv").query("split == 'train'").path.iloc[0]
    out = app.on_upload(Image.open(ROOT / train_p))
    assert "train" in out[2] and "optimistic" in out[2]


def test_7c_label_hidden_in_normal_review():
    assert app.TEST_MODE is False
    p = first_flagged_path()
    msg = app.show_label({"path": p, "result": {}})
    label = PREDS.set_index("path").label[p]
    assert label not in msg and "hidden" in msg
    cfg = app.demo.get_config_file()
    btn = [c for c in cfg["components"] if "Reveal dataset label" in str(c.get("props", {}).get("value", ""))]
    assert btn and all(b["props"].get("visible") is False for b in btn)


@pytest.fixture(scope="session", autouse=True)
def write_report(request):
    yield
    tr = request.session.testscollected - request.session.testsfailed
    (EVID / "REPORT.txt").write_text(
        f"collected {request.session.testscollected}, failed {request.session.testsfailed}, passed {tr}\n"
        f"LLM model: {app.llm.MODEL}\n")


# ---------------------------------------------------------------- 8. Outside-image mode (ALLOW_EXTERNAL=1)
def test_8_outside_image_mode_analyses_with_warning(monkeypatch):
    assert app.ALLOW_EXTERNAL is False  # off by default: normal review rejects outside images (test 7a)
    monkeypatch.setattr(app, "ALLOW_EXTERNAL", True)
    p = first_flagged_path()
    # an outside image: a dataset slice padded with black bars and flipped, so it no longer matches by hash
    base = Image.open(ROOT / p).convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
    canvas = Image.new("RGB", (base.width + 200, base.height + 400))
    canvas.paste(base, (100, 200))
    marked, heat, md, state, d, f, status, similar = app.on_upload(canvas)
    assert marked is not None and "Abnormality score" in md and "OUTSIDE" not in md
    assert state["external"] and state["path"].startswith("EXT-") and "Analysed uploaded image" in status
    shown, editable = app.make_draft(canvas, state)
    assert "FLAGGED" in editable or "Not flagged" in editable
    monkeypatch.setattr(app, "TEST_MODE", True)
    assert "no dataset label" in app.show_label(state)
    before = app.REVIEWS.read_bytes() if app.REVIEWS.exists() else b""
    try:
        app.save_review(state, "Unsure: needs full study", editable, "outside image test")
        last = json.loads(app.REVIEWS.read_text().strip().splitlines()[-1])
        assert last["external_image"] is True and last["slice_id"].startswith("EXT-")
    finally:
        app.REVIEWS.write_bytes(before)
    # dataset images are still recognised as dataset slices in this mode
    assert "matched open-dataset slice" in app.on_upload(Image.open(ROOT / p))[6]


# ---------------------------------------------------------------- 9. Second AI, familiarity and similar scans in the report
def test_9_second_ai_familiarity_and_similar_scans():
    p = first_flagged_path()
    marked, heat, md, state, d, f, similar = app.run_slice(Image.open(ROOT / p), p)
    r = state["result"]
    b, fam, conf = r["second_opinion"], r["familiarity"], r["confidence"]
    assert 0.0 <= b["p_abnormal"] <= 1.0 and b["flagged"] in (True, False)
    assert "Second AI" in md and ("Agrees" in md or "Disagrees" in md)
    assert "familiarity" in md.lower() and len(fam["neighbours"]) == 3
    assert conf["level"] in ("High", "Medium", "Low") and f"Confidence: {conf['level']}" in md
    # the slice itself is a test-split image, so it must not be among its own reference neighbours
    assert all(n["path"] != p for n in fam["neighbours"])
    assert isinstance(similar, Image.Image)
    similar.convert("RGB").save(EVID / "test9_similar_training_scans.jpg")
    # the evaluation tab reports the second-AI results
    assert "Second AI check" in app.load_metrics()
