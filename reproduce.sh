#!/usr/bin/env bash
# Recompute every table and figure number of the paper from the recorded model replies (no API calls, CPU only).
set -euo pipefail
cd "$(dirname "$0")/code"
python unified_eval.py --task cls          # PCS for vulnerability classification + export for the tables
python unified_eval.py --task loc          # PCS for bug localization (first run computes the line alignment, ~minutes)
python final_tables.py                     # Tables 5-9                        -> results/final_rq1-4.md
python find_motivating_case.py --model haiku   # Figure 1 case (Juliet idx 3349)  -> results/motivating_cases_haiku.json
python motivating_baselines.py             # Figure 1 baseline confidences     -> results/motivating_baselines.json
python sample_diversity.py                 # Sec. 6.1 Spearman rho              -> results/sample_diversity.md
