"""Step 6: test the second AI and the confidence levels on the held-out TEST split.

Questions:
1. How good is the second AI (EfficientNet-B0) on its own?
2. How often do the two AIs agree, and is the main AI more often right when they agree?
3. Do the confidence levels (High / Medium / Low) mean something: is High more often correct than Low?
4. How often are dataset test slices called "unusual"?
Writes artifacts/second_opinion_metrics.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model import ART
from pipeline import confidence


def flag_metrics(df):
    y, f = df.abnormal.values, df.flagged.values
    return {"sensitivity": round(float(f[y == 1].mean()), 4), "specificity": round(float(1 - f[y == 0].mean()), 4),
            "auroc": round(float(roc_auc_score(y, df.p_abnormal)), 4),
            "pattern_accuracy": round(float((df.pred_class == df.label).mean()), 4)}


def main():
    a = pd.read_csv(ART / "preds_test.csv").set_index("path")
    b = pd.read_csv(ART / "preds_test_b.csv").set_index("path").loc[a.index]
    fam = pd.read_csv(ART / "familiarity_test.csv").set_index("path").loc[a.index]
    cut = json.loads((ART / "familiarity.json").read_text())["unusual_cutoff"]

    a_correct = (a.flagged == a.abnormal)
    agree = (a.flagged == b.flagged)
    levels = []
    for p in a.index:
        ra = {"flagged": bool(a.flagged[p]), "p_abnormal": float(a.p_abnormal[p])}
        rb = {"flagged": bool(b.flagged[p]), "p_abnormal": float(b.p_abnormal[p])}
        levels.append(confidence(ra, rb, {"unusual": bool(fam.knn_dist[p] > cut)})[0])
    lv = pd.Series(levels, index=a.index)

    rep = {
        "n": len(a),
        "main_ai_resnet18": flag_metrics(a),
        "second_ai_efficientnet_b0": flag_metrics(b),
        "flag_agreement_rate": round(float(agree.mean()), 4),
        "main_ai_flag_accuracy_when_agree": round(float(a_correct[agree].mean()), 4),
        "main_ai_flag_accuracy_when_disagree": round(float(a_correct[~agree].mean()), 4) if (~agree).any() else None,
        "n_disagree": int((~agree).sum()),
        "errors_caught_by_disagreement": f"{int((~a_correct & ~agree).sum())} of {int((~a_correct).sum())} main-AI flag errors",
        "confidence_levels": {lvl: {"n": int((lv == lvl).sum()),
                                    "main_ai_flag_accuracy": round(float(a_correct[lv == lvl].mean()), 4) if (lv == lvl).any() else None}
                              for lvl in ("High", "Medium", "Low")},
        "unusual_rate_on_test": round(float((fam.knn_dist > cut).mean()), 4),
        "main_ai_flag_accuracy_unusual": round(float(a_correct[fam.knn_dist > cut].mean()), 4) if (fam.knn_dist > cut).any() else None,
        "main_ai_flag_accuracy_familiar": round(float(a_correct[fam.knn_dist <= cut].mean()), 4),
    }
    (ART / "second_opinion_metrics.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
