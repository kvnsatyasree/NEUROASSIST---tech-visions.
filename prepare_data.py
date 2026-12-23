"""Step 1: build a leakage-safe train/val/test split from Training/.

The Kaggle brain-tumor MRI set contains many near-identical images. If one copy lands
in train and another in test, test scores are inflated. We perceptual-hash every image,
group near-duplicates (Hamming distance <= HAMMING_MAX), and assign whole groups to a split.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Training"
OUT = ROOT / "mri_assistant" / "artifacts"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
HAMMING_MAX = 4
SEED = 42


def dhash(path, size=16):
    return dhash_img(Image.open(path), size)


def dhash_img(img, size=16):
    im = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"path": str(p.relative_to(ROOT)), "label": c}
            for c in CLASSES for p in sorted((DATA / c).glob("*.jpg"))]
    df = pd.DataFrame(rows)
    print(f"{len(df)} images")

    H = np.stack([dhash(ROOT / p) for p in df.path]).astype(np.uint8)  # n x 256 bits
    n = len(H)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    Hf = H.astype(np.float32)
    ones = Hf.sum(1)
    for s in range(0, n, 512):
        blk = Hf[s:s + 512]
        # hamming = |a| + |b| - 2 a.b
        d = ones[s:s + 512, None] + ones[None, :] - 2 * blk @ Hf.T
        ii, jj = np.where(d <= HAMMING_MAX)
        for i, j in zip(ii + s, jj):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    df["group"] = [find(i) for i in range(n)]

    sizes = df.groupby("group").size()
    conflict = df.groupby("group").label.nunique()
    conflict_groups = conflict[conflict > 1].index
    stats = {
        "images": n,
        "dup_groups": int((sizes > 1).sum()),
        "images_in_dup_groups": int(sizes[sizes > 1].sum()),
        "groups_with_conflicting_labels": int(len(conflict_groups)),
        "images_dropped_conflicting_labels": int(df.group.isin(conflict_groups).sum()),
    }
    # Drop images whose duplicates carry a different label: ground truth is ambiguous.
    df = df[~df.group.isin(conflict_groups)].copy()

    # Group-level stratified split 70/15/15
    rng = np.random.default_rng(SEED)
    split = {}
    for c in CLASSES:
        gs = df[df.label == c].group.unique()
        rng.shuffle(gs)
        a, b = int(0.70 * len(gs)), int(0.85 * len(gs))
        split.update({g: "train" for g in gs[:a]})
        split.update({g: "val" for g in gs[a:b]})
        split.update({g: "test" for g in gs[b:]})
    df["split"] = df.group.map(split)
    df["abnormal"] = (df.label != "notumor").astype(int)
    df.to_csv(OUT / "splits.csv", index=False)

    stats["split_counts"] = df.groupby(["split", "label"]).size().unstack().to_dict()
    (OUT / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
