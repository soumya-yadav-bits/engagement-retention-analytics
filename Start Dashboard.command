#!/bin/bash
# Double-click this file to start the Engagement & Retention dashboard.
# First run: creates a private Python environment, installs libraries and generates the data (3-5 minutes).
# Later runs: starts in a few seconds. Close this window to stop the dashboard.

cd "$(dirname "$0")" || exit 1
echo "=== User Engagement & Retention Analytics ==="

PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$cand"; break
    fi
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer was not found."
  echo "Install it from https://www.python.org/downloads/ and run this again."
  read -r -p "Press Enter to close..."; exit 1
fi
echo "Using $($PY --version)"

if [ ! -x ".venv/bin/python" ]; then
  echo "First run: setting up (this takes a few minutes)..."
  "$PY" -m venv .venv || { read -r -p "Could not create environment. Press Enter to close..."; exit 1; }
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if [ ! -f ".venv/.installed" ] || [ requirements.txt -nt ".venv/.installed" ]; then
  echo "Installing libraries..."
  python -m pip install --quiet --upgrade pip
  if python -m pip install --quiet -r requirements.txt; then touch .venv/.installed
  else read -r -p "Installing libraries failed (check your internet). Press Enter to close..."; exit 1; fi
fi
if [ ! -f "data/raw/events.csv" ]; then
  echo "Generating the dataset (about 15 seconds)..."
  python scripts/generate_data.py || { read -r -p "Data generation failed. Press Enter to close..."; exit 1; }
fi
echo ""
echo "Starting... your browser will open at http://localhost:8501"
echo "Keep this window open while you use the dashboard. Close it to stop."
( sleep 6; open "http://localhost:8501" 2>/dev/null || xdg-open "http://localhost:8501" 2>/dev/null ) &
python -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
