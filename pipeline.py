"""Image -> classifier result + Grad-CAM overlay. Shared by the app and the summary eval."""
import json

from PIL import Image

from model import (ART, GradCAM, describe_heatmap, draw_localization, eval_tf, load_model, localize, overlay,
                   probs_to_result)

_state = {}


def _get():
    if not _state:
        m, dev = load_model()
        _state.update(model=m, device=dev, cam=GradCAM(m),
                      threshold=json.loads((ART / "config.json").read_text())["threshold"])
    return _state


def threshold():
    return _get()["threshold"]


def analyze(img: Image.Image):
    r, heat, _ = analyze_full(img)
    return r, heat


def analyze_full(img: Image.Image):
    """Returns (result, heat-map overlay, marked scan). The marked scan outlines the suspected region on flagged slices."""
    s = _get()
    x = eval_tf(img).unsqueeze(0).to(s["device"]).requires_grad_(True)
    cam, p = s["cam"](x)
    r = probs_to_result(p, s["threshold"])
    r["heatmap"] = describe_heatmap(img, cam)
    if not r["flagged"]:
        # Low score: the map only shows weak evidence, so describing a "focus" would mislead.
        r["heatmap"] = {"hotspot": "", "text": "Not described: the slice is not flagged, so the heat map "
                        "shows only weak evidence and should not be read as a finding."}
    marked = img.convert("RGB")
    r["localization"] = None
    if r["flagged"]:
        regions = localize(img, cam)
        if regions:
            r["localization"] = [{k: v for k, v in g.items() if k != "mask"} for g in regions]
            marked = draw_localization(img, regions)
    return r, overlay(img, cam), marked


# ---------------------------------------------------------------- second opinion + familiarity + clear report
import numpy as np  # noqa: E402

from model import CLASSES, NOTUMOR, embed, load_model_b  # noqa: E402

_ref = {}


def _reference():
    if not _ref:
        z = np.load(ART / "reference_index.npz", allow_pickle=True)
        _ref.update(emb=z["emb"].astype(np.float32), paths=z["paths"], labels=z["labels"],
                    fam=json.loads((ART / "familiarity.json").read_text()))
        if (ART / "model_b.pt").exists():
            _ref["model_b"] = load_model_b(_get()["device"])
    return _ref


def second_opinion(img):
    """Independent EfficientNet-B0 trained on the same Training/ split."""
    import torch
    ref, s = _reference(), _get()
    if "model_b" not in ref:
        return None
    with torch.no_grad():
        p = ref["model_b"](eval_tf(img).unsqueeze(0).to(s["device"])).softmax(1)[0].cpu().numpy()
    return probs_to_result(p, s["threshold"])


def similar_cases(img, k=5, show=3):
    ref, s = _reference(), _get()
    e = embed(s["model"], eval_tf(img).unsqueeze(0).to(s["device"])).cpu().numpy()
    sims = (e @ ref["emb"].T)[0]
    idx = np.argsort(-sims)[:k]
    dist = float(1 - sims[idx].mean())
    return {"distance": dist, "unusual": dist > ref["fam"]["unusual_cutoff"], "cutoff": ref["fam"]["unusual_cutoff"],
            "neighbours": [{"path": str(ref["paths"][i]), "label": str(ref["labels"][i]), "similarity": float(sims[i])}
                           for i in idx[:show]],
            "majority": max(set(ref["labels"][idx]), key=list(ref["labels"][idx]).count)}


def confidence(a, b, fam):
    """High / Medium / Low, with the reasons in plain words."""
    reasons = []
    if b is not None and a["flagged"] != b["flagged"]:
        reasons.append("the two AIs disagree on the flag")
    if fam["unusual"]:
        reasons.append("the image is unlike the training scans")
    if reasons:
        return "Low", reasons
    strong_a = a["p_abnormal"] >= 0.9 or a["p_abnormal"] <= 0.1
    strong_b = b is None or b["p_abnormal"] >= 0.9 or b["p_abnormal"] <= 0.1
    if strong_a and strong_b:
        return "High", ["both AIs agree with a clear score", "the image looks like the training scans"]
    return "Medium", ["the AIs agree, but at least one score is close to the threshold"]


def analyze_report(img):
    """Everything the app shows for one image: result, second opinion, familiarity, similar cases, confidence."""
    r, heat, marked = analyze_full(img)
    b = second_opinion(img)
    fam = similar_cases(img)
    level, reasons = confidence(r, b, fam)
    r["second_opinion"] = b
    r["familiarity"] = fam
    r["confidence"] = {"level": level, "reasons": reasons}
    return r, heat, marked
