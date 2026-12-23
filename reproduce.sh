#!/usr/bin/env bash
# Re-run the whole pipeline from the raw Training/ folder and compare with the reported metrics.
# ~20 min on an RTX 3050 laptop GPU. Requires: ollama serve with qwen2.5:3b-instruct.
set -e
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
curl -s http://127.0.0.1:11434/api/tags > /dev/null || (nohup ollama serve > /tmp/ollama.log 2>&1 & sleep 4)
echo "== 1/6 dedup + split";        python3 prepare_data.py
echo "== 2/6 train";                python3 train.py
echo "== 3/6 flag evaluation";      python3 eval_flags.py
echo "== 4/6 localization test";    python3 eval_localization.py
echo "== 5/6 summary evaluation";   python3 eval_summaries.py
echo "== 5b second AI + familiarity"; python3 train_second.py && python3 build_reference.py && python3 eval_second_opinion.py
echo "== 6/6 compare with reported"; python3 verify_reproduction.py
