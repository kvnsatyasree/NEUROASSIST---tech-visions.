"""Train the second, independent AI (EfficientNet-B0) on the SAME Training/ split as the main model.

Used as a second opinion: when the two models disagree, the case is marked for careful review.
Writes artifacts/model_b.pt and artifacts/preds_{val,test}_b.csv.
"""
import json
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import ART, CLASSES, NOTUMOR, build_model_b, train_tf
from train import DS, predict

EPOCHS, BS, LR = 10, 32, 1e-3
torch.manual_seed(1)


def main():
    df = pd.read_csv(ART / "splits.csv")
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model_b().to(device)
    dl = DataLoader(DS(tr, train_tf), batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(dl))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, log = -1, []
    for ep in range(EPOCHS):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = lossf(model(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        model.eval()
        pv = predict(model, va, device)
        acc = float((pv.argmax(1) == va.label.map(CLASSES.index).values).mean())
        log.append({"epoch": ep + 1, "loss": tot / len(dl), "val_acc": acc})
        print(f"[B] ep {ep+1} loss {tot/len(dl):.3f} val_acc {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), ART / "model_b.pt")
    model.load_state_dict(torch.load(ART / "model_b.pt")); model.eval()
    thr = json.loads((ART / "config.json").read_text())["threshold"]  # same flag rule as the main model
    for name, part in (("val", va), ("test", te)):
        p = predict(model, part, device)
        o = part[["path", "label", "abnormal"]].copy()
        for i, c in enumerate(CLASSES):
            o[f"p_{c}"] = p[:, i]
        o["p_abnormal"] = 1 - p[:, NOTUMOR]
        o["flagged"] = (o.p_abnormal >= thr).astype(int)
        o["pred_class"] = [CLASSES[i] for i in p.argmax(1)]
        o.to_csv(ART / f"preds_{name}_b.csv", index=False)
    (ART / "config_b.json").write_text(json.dumps({"arch": "efficientnet_b0-imagenet", "best_val_acc": best,
                                                   "threshold": thr, "train_log": log}, indent=2))


if __name__ == "__main__":
    main()
