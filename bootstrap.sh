set -euo pipefail

FORCE_DEPS="${FORCE_DEPS:-0}"

echo "▶ Detecting Python interpreter..."
CANDIDATES=(
  "/usr/bin/python3"
  "/opt/homebrew/opt/python@3.12/bin/python3"   # Apple Silicon Homebrew
  "/usr/local/opt/python@3.12/bin/python3"      # Intel Homebrew
  "$(command -v python3 || true)"
)
PY=""
for c in "${CANDIDATES[@]}"; do
  if [ -x "$c" ]; then PY="$c"; break; fi
done
if [ -z "${PY}" ]; then
  echo "❌ No usable python3 found."
  echo "➡ If you have Homebrew:  brew install python@3.12"
  echo "   Then re-run:          /opt/homebrew/opt/python@3.12/bin/python3 -m venv .venv"
  exit 1
fi
echo "✅ Using: $PY ($($PY -V))"

if [ ! -d .venv ]; then
  echo "▶ Creating virtualenv at .venv ..."
  $PY -m venv .venv
else
  echo "▶ Reusing existing virtualenv (.venv)"
fi

V="./.venv/bin/python"
PIP="./.venv/bin/pip"

if [ "${FORCE_DEPS}" = "1" ] || [ ! -f .venv/.deps-installed ]; then
  echo "▶ Upgrading pip/setuptools/wheel ..."
  $V -m pip install --upgrade pip setuptools wheel

  echo "▶ Installing core deps ..."
  $PIP install pandas numpy scikit-learn joblib packaging kagglehub || { echo "❌ pip install failed"; exit 1; }

  # Optional installs (won't fail the script if they error)
  echo "▶ (Optional) Installing xgboost ..."
  $PIP install xgboost || echo "⚠ xgboost optional install failed; continuing."
  echo "▶ (Optional) Installing streamlit ..."
  $PIP install streamlit || echo "⚠ streamlit optional install failed; continuing."

  touch .venv/.deps-installed
else
  echo "▶ Dependencies already installed (set FORCE_DEPS=1 to reinstall)."
fi

echo "▶ Sanity checks ..."
ls -lh data || true
[ -f data/processed_housing.csv ] || { echo "❌ data/processed_housing.csv missing. Put the CSV here and re-run."; exit 1; }
[ -f main.py ] || { echo "❌ main.py missing in $(pwd). Open the correct folder."; exit 1; }

FAST_BOOTSTRAP="${FAST_BOOTSTRAP:-1}"
if [ "${FAST_BOOTSTRAP}" = "1" ]; then
  echo "▶ Running main.py in fast mode ..."
  FAST=1 $V main.py --fast
else
  echo "▶ Running main.py in full mode ..."
  FAST=0 $V main.py --full
fi

echo "▶ Done. Artifacts:"
ls -lh artifacts || true
cat <<'EOF'

Next steps:
  1) Start the dashboard:   bash run_dashboard.sh
  2) Need fresh training?   REFRESH=1 bash run_dashboard.sh
  3) Force reinstall deps:  FORCE_DEPS=1 bash bootstrap.sh
EOF
