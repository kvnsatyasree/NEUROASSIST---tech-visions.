# Reproduction report

Fresh run of `reproduce.sh` (dedup → split → train → evaluate) compared with the reported numbers.

| Metric | Reported | Reproduced | Tolerance | OK |
|---|---|---|---|---|
| data_stats.images | 5712 | 5712 | ±0 | ✅ |
| data_stats.dup_groups | 343 | 343 | ±0 | ✅ |
| data_stats.images_in_dup_groups | 1016 | 1016 | ±0 | ✅ |
| flag_metrics.n | 852 | 852 | ±0 | ✅ |
| flag_metrics.sensitivity | 0.9984 | 0.9984 | ±0.01 | ✅ |
| flag_metrics.specificity | 0.9783 | 0.9783 | ±0.02 | ✅ |
| flag_metrics.auroc | 0.9995 | 0.9995 | ±0.005 | ✅ |
| flag_metrics.pattern_4class_accuracy | 0.9789 | 0.9789 | ±0.02 | ✅ |
| localization_metrics.marked_region_drop_larger_than_random_mean | 0.7733 | 0.7733 | ±0.1 | ✅ |
| summary_metrics.all_rules_pass_rate | 1.0 | 1.0 | ±0.05 | ✅ |
| summary_metrics.raw_llm_all_rules_pass_rate | 0.9211 | 0.9474 | ±0.15 | ✅ |
| summary_metrics.judge_critical_any_rate | 0.0 | 0.0 | ±0.1 | ✅ |
| summary_metrics.judge_sanity_check.judge_or_rules_detected_rate | 1.0 | 1.0 | ±0.0 | ✅ |
| summary_metrics.judge_sanity_check.judge_extraction_detected_rate | 1.0 | 0.8667 | ±0.15 | ✅ |
| summary_metrics.judge_overall_mean | 3.36 | 3.46 | ±0.5 | ✅ |

**Overall: REPRODUCED within tolerance**
