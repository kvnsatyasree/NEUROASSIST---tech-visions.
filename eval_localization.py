"""Step 5: does the marked region really drive the flag? (Deletion test.)

The open dataset has no tumor outlines, so we cannot measure overlap with ground truth.
Instead we test faithfulness: blur the marked region-1 box and measure how much the
abnormality log-odds drop, versus blurring a random box of the same size inside the brain.
If the marked region matters, its drop should be much larger than the random drop.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy import ndimage

import pipeline
from model import ART, NOTUMOR, eval_tf, head_mask

ROOT = Path(__file__).resolve().parent.parent
N, RANDOM_BOXES = 150, 5
rng = np.random.default_rng(0)


def log_odds(img):
    s = pipeline._get()
    with torch.no_grad():
        l = s["model"](eval_tf(img).unsqueeze(0).to(s["device"]))[0]
        t = torch.cat([l[:NOTUMOR], l[NOTUMOR + 1:]])
        return float(torch.logsumexp(t, 0) - l[NOTUMOR])


def blur_box(img, box):
    im = img.convert("RGB").copy()
    x0, y0, x1, y1 = box
    region = im.crop((x0, y0, x1 + 1, y1 + 1)).filter(ImageFilter.GaussianBlur(12))
    im.paste(region, (x0, y0))
    return im


def main():
    df = pd.read_csv(ART / "preds_test.csv")
    df = df[(df.flagged == 1) & (df.abnormal == 1)].sample(N, random_state=0)
    rows = []
    for p, label in zip(df.path, df.label):
        img = Image.open(ROOT / p)
        r, _, _ = pipeline.analyze_full(img)
        if not r["localization"]:
            continue
        box = r["localization"][0]["box"]
        w, h = box[2] - box[0], box[3] - box[1]
        base = log_odds(img)
        d_region = base - log_odds(blur_box(img, box))
        W, H = img.size
        inner = ndimage.distance_transform_edt(head_mask(img, (W, H))) > 0.05 * W
        ys, xs = np.nonzero(inner)
        d_rand = []
        for _ in range(RANDOM_BOXES):
            i = rng.integers(len(xs))
            x0 = int(np.clip(xs[i] - w // 2, 0, W - w - 1)); y0 = int(np.clip(ys[i] - h // 2, 0, H - h - 1))
            d_rand.append(base - log_odds(blur_box(img, [x0, y0, x0 + w, y0 + h])))
        rows.append({"path": p, "label": label, "base_log_odds": base, "drop_region": d_region,
                     "drop_random_mean": float(np.mean(d_rand)), "box_area_frac": w * h / (W * H),
                     "region_beats_all_random": bool(d_region > max(d_rand))})
    out = pd.DataFrame(rows)
    out.to_csv(ART / "localization_eval.csv", index=False)
    rep = {
        "n": len(out), "test": "blur marked region-1 box vs same-size random boxes inside the brain",
        "mean_logodds_drop_marked_region": round(float(out.drop_region.mean()), 3),
        "mean_logodds_drop_random_region": round(float(out.drop_random_mean.mean()), 3),
        "marked_region_drop_larger_than_random_mean": round(float((out.drop_region > out.drop_random_mean).mean()), 4),
        "marked_region_beats_all_5_random": round(float(out.region_beats_all_random.mean()), 4),
        "mean_box_area_frac_of_image": round(float(out.box_area_frac.mean()), 4),
        "by_class_beats_random_mean": out.assign(b=out.drop_region > out.drop_random_mean)
            .groupby("label").b.mean().round(3).to_dict(),
        "note": "No ground-truth tumor outlines exist in this dataset, so this measures whether the marked region "
                "drives the model's flag, not whether it matches the true tumor.",
    }
    (ART / "localization_metrics.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
