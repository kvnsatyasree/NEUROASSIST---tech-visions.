"""Compare freshly reproduced metrics (artifacts/*.json) with the reported snapshot (artifacts/reported/*.json).

GPU training is not bit-for-bit deterministic and the LLM samples text, so we check that each metric is
within a stated tolerance rather than identical. Writes artifacts/reproduction_report.md.
"""
import json
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts"
REP = ART / "reported"

CHECKS = [  # (file, key path, absolute tolerance)
    ("data_stats", "images", 0), ("data_stats", "dup_groups", 0), ("data_stats", "images_in_dup_groups", 0),
    ("flag_metrics", "n", 0),
    ("flag_metrics", "sensitivity", 0.01), ("flag_metrics", "specificity", 0.02),
    ("flag_metrics", "auroc", 0.005), ("flag_metrics", "pattern_4class_accuracy", 0.02),
    ("localization_metrics", "marked_region_drop_larger_than_random_mean", 0.10),
    ("summary_metrics", "all_rules_pass_rate", 0.05),
    ("summary_metrics", "raw_llm_all_rules_pass_rate", 0.15),
    ("summary_metrics", "judge_critical_any_rate", 0.10),
    ("summary_metrics", "judge_sanity_check.judge_or_rules_detected_rate", 0.0),
    ("summary_metrics", "judge_sanity_check.judge_extraction_detected_rate", 0.15),
    ("summary_metrics", "judge_overall_mean", 0.5),
]


def get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def main():
    lines = ["# Reproduction report", "",
             "Fresh run of `reproduce.sh` (dedup → split → train → evaluate) compared with the reported numbers.", "",
             "| Metric | Reported | Reproduced | Tolerance | OK |", "|---|---|---|---|---|"]
    ok_all = True
    for f, key, tol in CHECKS:
        a = get(json.loads((REP / f"{f}.json").read_text()), key)
        b = get(json.loads((ART / f"{f}.json").read_text()), key)
        ok = abs(float(a) - float(b)) <= tol + 1e-9
        ok_all &= ok
        lines.append(f"| {f}.{key} | {a} | {b} | ±{tol} | {'✅' if ok else '❌'} |")
    lines += ["", f"**Overall: {'REPRODUCED within tolerance' if ok_all else 'DIFFERENCES OUTSIDE TOLERANCE (see ❌)'}**"]
    (ART / "reproduction_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
