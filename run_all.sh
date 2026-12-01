#!/usr/bin/env bash
# End-to-end pipeline. Assumes the virtualenv is active (see README).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
[ -d data/raw/training_setB ] || ./scripts/download_data.sh
$PY scripts/01_prepare.py
$PY scripts/02_eda.py
$PY scripts/03_train_gbm.py
$PY scripts/04_train_gru.py "$@"
$PY scripts/05_evaluate.py
$PY scripts/06_explain_and_shortcuts.py
$PY scripts/07_paired_differences.py
$PY scripts/08_workflow_stress_test.py
$PY scripts/09_build_demo_samples.py
$PY scripts/10_headline_figure.py
$PY -m pytest -q tests
