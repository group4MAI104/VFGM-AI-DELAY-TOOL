#!/usr/bin/env bash
# Runs the whole pipeline: data -> models -> dashboard export -> parity check.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
echo "== 1/4 Generating synthetic data";      $PY generate_data.py
echo "== 2/4 Training the weather model";     $PY weather_model.py
echo "== 3/4 Training the delivery model";    $PY delivery_model.py
echo "== 4/4 Exporting the dashboard";        $PY export_dashboard.py
if command -v node >/dev/null 2>&1; then
  echo "== Checking browser engine = Python";  $PY check_parity.py
else
  echo "(Node.js not installed: skipping the optional browser/Python parity check)"
fi
echo
echo "Done. Start the dashboard with:  $PY serve.py   then open http://localhost:8000"
