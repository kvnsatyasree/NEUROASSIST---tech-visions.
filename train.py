"""Step 2: fine-tune ResNet-18 on train, pick flag threshold on val, save predictions."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import ART, CLASSES, NOTUMOR, build_model, eval_tf, train_tf

ROOT = Path(__file__).resolve().parent.parent
EPOCHS, BS, LR = 10, 32, 3e-4
TARGET_SENSITIVITY = 0.98  # missing a tumor is costlier than an extra flag
torch.manual_seed(0)


class DS(Dataset):
    def __init__(self, df, tf):
        self.p, self.y, self.tf = df.path.tolist(), [CLASSES.index(l) for l in df.label], tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(ROOT / self.p[i])), self.y[i]


@torch.no_grad()
def predict(model, df, device):
    dl = DataLoader(DS(df, eval_tf), batch_size=64, num_workers=4)
    out = []
    for x, _ in dl:
        with torch.autocast(device, enabled=device == "cuda"):
            out.append(model(x.to(device)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def main():
    df = pd.read_csv(ART / "splits.csv")
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    dl = DataLoader(DS(tr, train_tf), batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(dl))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)

    best, log = -1, []
    for ep in range(EPOCHS):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = lossf(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        model.eval()
        pv = predict(model, va, device)
        acc = float((pv.argmax(1) == va.label.map(CLASSES.index).values).mean())
        log.append({"epoch": ep + 1, "loss": tot / len(dl), "val_acc": acc})
        print(f"ep {ep+1} loss {tot/len(dl):.3f} val_acc {acc:.4f} ({time.time()-t0:.0f}s)")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), ART / "model.pt")

    model.load_state_dict(torch.load(ART / "model.pt"))
    model.eval()
    # Threshold: highest cut-off on val that keeps abnormal sensitivity >= target
    pv = predict(model, va, device)
    s_val = 1 - pv[:, NOTUMOR]
    pos = np.sort(s_val[va.abnormal.values == 1])
    k = int(np.floor((1 - TARGET_SENSITIVITY) * len(pos)))
    threshold = float(min(pos[k], 0.5))
    print("threshold", threshold)

    for name, part in (("val", va), ("test", te)):
        p = predict(model, part, device)
        o = part[["path", "label", "abnormal"]].copy()
        for i, c in enumerate(CLASSES):
            o[f"p_{c}"] = p[:, i]
        o["p_abnormal"] = 1 - p[:, NOTUMOR]
        o["flagged"] = (o.p_abnormal >= threshold).astype(int)
        o["pred_class"] = [CLASSES[i] for i in p.argmax(1)]
        o.to_csv(ART / f"preds_{name}.csv", index=False)

    (ART / "config.json").write_text(json.dumps({
        "threshold": threshold, "target_sensitivity_on_val": TARGET_SENSITIVITY,
        "best_val_acc": best, "epochs": EPOCHS, "train_log": log, "arch": "resnet18-imagenet"}, indent=2))


if __name__ == "__main__":
    main()
