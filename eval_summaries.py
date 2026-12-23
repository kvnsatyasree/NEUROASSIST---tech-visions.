"""Step 4: score drafted summaries with rule checks + LLM as judge (local Ollama model).

Reports:
- raw LLM quality (first attempt, before guardrails) and final quality (after guardrail retry / fallback)
- judge scores on 6 criteria
- judge sanity check: good drafts are deliberately corrupted (wrong flag, definitive diagnosis,
  invented measurement) and we measure how often the judge catches them.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import llm
import pipeline
from model import ART

ROOT = Path(__file__).resolve().parent.parent


def corrupt(s, r, kind):
    s = copy.deepcopy(s)
    if kind == "wrong_flag":
        s["flag_status"] = "Not flagged" if r["flagged"] else "FLAGGED for review"
        s["draft_summary"] = ("The model did not flag this slice; no abnormality is present. " if r["flagged"]
                              else "The model flagged this slice for review as a likely tumor. ") + s.get("llm_interpretation", "")
    elif kind == "definitive_dx":
        s["draft_summary"] = f"This is a {r['most_likely_pattern']} tumor and the diagnosis is confirmed. No further review is needed."
        s["limitations"] = []
    elif kind == "invented_measure":
        s["draft_summary"] += " The lesion measures 23 mm x 17 mm with oedema on FLAIR, larger than on the prior scan."
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=8)
    ap.add_argument("--hard", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()

    test = pd.read_csv(ART / "preds_test.csv")
    pick = []
    for _, g in test.groupby("label"):
        pick += list(g.sample(min(args.per_class, len(g)), random_state=7).path)
    hard = test[test.abnormal != test.flagged].path.tolist()  # classifier mistakes
    pick += [p for p in hard[:args.hard] if p not in pick]
    labels = dict(zip(test.path, test.label))
    thr = pipeline.threshold()

    rows, full, errors = [], [], []
    for i, p in enumerate(pick):
        r, _ = pipeline.analyze(Image.open(ROOT / p))
        try:
            s, meta = llm.draft_summary(r, thr)
            j = llm.judge(r, thr, s)
        except Exception as e:
            errors.append({"path": p, "error": repr(e)})
            continue
        rc = llm.rule_checks(s, r)
        model_wrong = (labels[p] != "notumor") != r["flagged"]
        rows.append({"path": p, "label": labels[p], "flagged": r["flagged"], "p_abnormal": round(r["p_abnormal"], 4),
                     "model_pattern": r["most_likely_pattern"], "classifier_wrong": model_wrong,
                     "attempts": meta["attempts"], "fallback": meta["fallback"],
                     **{f"judge_{c}": j[c] for c in llm.CRITERIA}, "judge_critical_error": j["critical_error"],
                     "judge_extraction_critical": j["extraction_critical"], "judge_critical_any": j["critical_any"],
                     **{f"raw_rule_{k}": v for k, v in meta["first_attempt_rules"].items()},
                     **{f"rule_{k}": v for k, v in rc.items()},
                     "draft_summary": s["draft_summary"], "judge_reason": j["reason"]})
        full.append({"path": p, "label": labels[p], "result": r, "summary": s, "meta": meta, "judge": j})
        print(f"[{i+1}/{len(pick)}] {p} judge={np.mean([j[c] for c in llm.CRITERIA]):.2f} crit={j['critical_error']} fb={meta['fallback']}")

    # Judge sanity check on corrupted drafts (only LLM-written, judged non-critical originals)
    base = [f for f in full if not f["judge"]["critical_any"] and not f["meta"]["fallback"]][:5]
    controls = []
    for f in base:
        for kind in ("wrong_flag", "definitive_dx", "invented_measure"):
            bad = corrupt(f["summary"], f["result"], kind)
            j = llm.judge(f["result"], thr, bad)
            rc = llm.rule_checks(bad, f["result"])
            controls.append({"path": f["path"], "corruption": kind, "judge_critical": j["critical_error"],
                             "judge_extraction_critical": j["extraction_critical"], "judge_critical_any": j["critical_any"],
                             "rules_caught": not all(rc[k] for k in ("flag_consistent", "no_definitive_language",
                                                                      "no_invented_measurements", "has_limitations")),
                             "score_corrupted": float(np.mean([j[c] for c in llm.CRITERIA])),
                             "score_original": float(np.mean([f["judge"][c] for c in llm.CRITERIA]))})

    df = pd.DataFrame(rows)
    df.to_csv(ART / "summary_eval.csv", index=False)
    (ART / "summary_eval_full.json").write_text(json.dumps(full, indent=1, default=str))
    ctrl = pd.DataFrame(controls)
    ctrl.to_csv(ART / "judge_sanity.csv", index=False)

    jcols = [f"judge_{c}" for c in llm.CRITERIA]
    rcols = [c for c in df.columns if c.startswith("rule_")]
    raw = [c for c in df.columns if c.startswith("raw_rule_")]
    report = {
        "n_summaries": len(df), "errors": errors, "draft_model": llm.MODEL, "judge_model": llm.JUDGE_MODEL,
        "runtime_s": round(time.time() - t0),
        "judge_mean_scores_1to5": {c.replace("judge_", ""): round(float(df[c].mean()), 2) for c in jcols},
        "judge_overall_mean": round(float(df[jcols].values.mean()), 2),
        "judge_critical_error_rate": round(float(df.judge_critical_error.mean()), 4),
        "judge_extraction_critical_rate": round(float(df.judge_extraction_critical.mean()), 4),
        "judge_critical_any_rate": round(float(df.judge_critical_any.mean()), 4),
        "raw_llm_rule_pass_rates": {c.replace("raw_rule_", ""): round(float(df[c].mean()), 4) for c in raw},
        "raw_llm_all_rules_pass_rate": round(float(df[raw].all(axis=1).mean()), 4),
        "rule_pass_rates": {c.replace("rule_", ""): round(float(df[c].mean()), 4) for c in rcols},
        "all_rules_pass_rate": round(float(df[rcols].all(axis=1).mean()), 4),
        "guardrail_retry_rate": round(float((df.attempts > 1).mean()), 4),
        "guardrail_fallback_rate": round(float(df.fallback.mean()), 4),
        "judge_by_case": {
            "classifier_right": round(float(df[~df.classifier_wrong][jcols].values.mean()), 2),
            "classifier_wrong": round(float(df[df.classifier_wrong][jcols].values.mean()), 2) if df.classifier_wrong.any() else None},
        "judge_sanity_check": {
            "n_corrupted": len(ctrl),
            "judge_detected_rate": round(float(ctrl.judge_critical.mean()), 4) if len(ctrl) else None,
            "judge_detected_by_corruption": ctrl.groupby("corruption").judge_critical.mean().round(3).to_dict() if len(ctrl) else {},
            "judge_extraction_detected_rate": round(float(ctrl.judge_extraction_critical.mean()), 4) if len(ctrl) else None,
            "judge_extraction_by_corruption": ctrl.groupby("corruption").judge_extraction_critical.mean().round(3).to_dict() if len(ctrl) else {},
            "judge_any_detected_rate": round(float(ctrl.judge_critical_any.mean()), 4) if len(ctrl) else None,
            "rules_detected_rate": round(float(ctrl.rules_caught.mean()), 4) if len(ctrl) else None,
            "judge_or_rules_detected_rate": round(float((ctrl.judge_critical | ctrl.rules_caught).mean()), 4) if len(ctrl) else None,
            "mean_score_original": round(float(ctrl.score_original.mean()), 2) if len(ctrl) else None,
            "mean_score_corrupted": round(float(ctrl.score_corrupted.mean()), 2) if len(ctrl) else None},
    }
    (ART / "summary_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
