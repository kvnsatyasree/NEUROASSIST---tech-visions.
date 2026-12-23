"""Build the reference index from the TRAINING split only:
- image fingerprints (embeddings) of all training slices, for "most similar training scans"
- the familiarity cut-off: distance to the 5 nearest training scans, 99th percentile on validation slices.
Writes artifacts/reference_index.npz and artifacts/familiarity.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from model import ART, embed, eval_tf, load_model
from train import DS

ROOT = Path(__file__).resolve().parent.parent
K = 5


def embed_df(model, df, device):
    out = []
    for x, _ in DataLoader(DS(df, eval_tf), batch_size=64, num_workers=4):
        out.append(embed(model, x.to(device)).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def knn_dist(q, ref, k=K):
    sims = q @ ref.T
    top = -np.sort(-sims, axis=1)[:, :k]
    return 1 - top.mean(1)  # mean cosine distance to the k nearest training scans


def main():
    model, device = load_model()
    sp = pd.read_csv(ART / "splits.csv")
    tr, va, te = (sp[sp.split == s] for s in ("train", "val", "test"))
    E_tr, E_va, E_te = (embed_df(model, d, device) for d in (tr, va, te))
    d_va, d_te = knn_dist(E_va, E_tr), knn_dist(E_te, E_tr)
    cut = float(np.percentile(d_va, 99))
    np.savez_compressed(ART / "reference_index.npz", emb=E_tr.astype(np.float16),
                        paths=tr.path.to_numpy(), labels=tr.label.to_numpy())
    info = {"k": K, "unusual_cutoff": cut, "val_p50": float(np.median(d_va)), "val_p99": cut,
            "test_unusual_rate": float((d_te > cut).mean()), "note": "cut-off = 99th percentile of validation distances"}
    (ART / "familiarity.json").write_text(json.dumps(info, indent=2))
    pd.DataFrame({"path": te.path, "label": te.label, "knn_dist": d_te}).to_csv(ART / "familiarity_test.csv", index=False)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
