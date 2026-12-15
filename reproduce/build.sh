#!/usr/bin/env bash
# Run in a copy of the input tree. See reproduce/check.py.
set -euo pipefail
export MPLBACKEND=Agg
cd results/rc20
mkdir -p figures
python summarize.py > speed-tables.md
python failure_table.py > failed-cases.md
python comparisons/scripts/report20.py comparisons/json figures > comparison-tables.md
python comparisons/scripts/center_summary.py
python comparisons/scripts/centre_report.py comparisons/json ../../datasets/centers/centers.csv figures/center.png > center.md
python comparisons/scripts/heldout_report.py comparisons/json ../../datasets/centers/manifest.json figures/heldout.png > heldout.md
python comparisons/scripts/translation_summary.py
python comparisons/scripts/pose_and_torch.py > pose-and-torch.md
python write_report.py > report.md
python ../../figures/speed.py speed.json figures/speed-comparison.png
python check_results.py
cd ../..
mkdir -p results/supplement
python figures/companion.py > results/supplement/README.md
