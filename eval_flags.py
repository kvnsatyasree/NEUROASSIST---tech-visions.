"""Step 3: check flags against dataset labels on the held-out TEST split."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve,
                             classification_report)

from model import ART, CLASSES


def ci(k, n, z=1.96):
    """Wilson 95% interval."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def main():
    cfg = json.loads((ART / "config.json").read_text())
    df = pd.read_csv(ART / "preds_test.csv")
    y, f, s = df.abnormal.values, df.flagged.values, df.p_abnormal.values
    tp, fn = int(((f == 1) & (y == 1)).sum()), int(((f == 0) & (y == 1)).sum())
    tn, fp = int(((f == 0) & (y == 0)).sum()), int(((f == 1) & (y == 0)).sum())

    per_class = {}
    for c in CLASSES:
        sub = df[df.label == c]
        k = int(sub.flagged.sum()) if c != "notumor" else int((sub.flagged == 0).sum())
        per_class[c] = {"n": len(sub), "metric": "sensitivity" if c != "notumor" else "specificity",
                        "value": round(k / len(sub), 4), "ci95": ci(k, len(sub))}

    sweep = []
    for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        ff = s >= t
        sweep.append({"threshold": t, "sensitivity": round(float(ff[y == 1].mean()), 4),
                      "specificity": round(float((~ff)[y == 0].mean()), 4),
                      "flags_per_100": round(float(ff.mean() * 100), 1)})

    m = {
        "split": "test (held out, duplicate-group aware)",
        "n": len(df), "threshold": cfg["threshold"],
        "flag_task": "abnormal (any tumor) vs notumor",
        "sensitivity": round(tp / (tp + fn), 4), "sensitivity_ci95": ci(tp, tp + fn),
        "specificity": round(tn / (tn + fp), 4), "specificity_ci95": ci(tn, tn + fp),
        "ppv": round(tp / max(tp + fp, 1), 4), "npv": round(tn / max(tn + fn, 1), 4),
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "confusion_flag": {"TP": tp, "FN_missed_tumors": fn, "TN": tn, "FP": fp},
        "per_class": per_class,
        "threshold_sweep": sweep,
        "pattern_4class_accuracy": round(float((df.pred_class == df.label).mean()), 4),
        "pattern_report": classification_report(df.label, df.pred_class, output_dict=True, digits=4),
        "missed_tumor_examples": df[(df.abnormal == 1) & (df.flagged == 0)].path.tolist()[:20],
        "false_flag_examples": df[(df.abnormal == 0) & (df.flagged == 1)].path.tolist()[:20],
    }
    (ART / "flag_metrics.json").write_text(json.dumps(m, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    fpr, tpr, _ = roc_curve(y, s)
    ax[0].plot(fpr, tpr)
    ax[0].plot([0, 1], [0, 1], "--", c="grey")
    op = (fp / (fp + tn), tp / (tp + fn))
    ax[0].scatter(*op, c="red", zorder=3, label=f"operating point t={cfg['threshold']:.3f}")
    ax[0].set(title=f"ROC abnormal vs normal (AUROC {m['auroc']:.3f})", xlabel="1 - specificity", ylabel="sensitivity")
    ax[0].legend(loc="lower right")
    cm = confusion_matrix(df.label, df.pred_class, labels=CLASSES)
    ax[1].imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax[1].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[1].set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES,
              xlabel="predicted", ylabel="label", title="Pattern confusion (test)")
    plt.setp(ax[1].get_xticklabels(), rotation=30)
    pt, pp = calibration_curve(y, s, n_bins=10, strategy="quantile")
    ax[2].plot(pp, pt, "o-")
    ax[2].plot([0, 1], [0, 1], "--", c="grey")
    ax[2].set(title="Calibration of abnormality score", xlabel="predicted", ylabel="observed")
    plt.tight_layout()
    plt.savefig(ART / "flag_eval.png", dpi=120)

    print(json.dumps({k: m[k] for k in ["n", "threshold", "sensitivity", "sensitivity_ci95", "specificity",
                                         "specificity_ci95", "ppv", "npv", "auroc", "confusion_flag",
                                         "pattern_4class_accuracy"]}, indent=2))
    print(json.dumps(per_class, indent=2))


if __name__ == "__main__":
    main()
