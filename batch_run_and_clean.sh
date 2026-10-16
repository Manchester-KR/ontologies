#!/usr/bin/env bash
# run_and_cleanup.sh
# Usage: ./run_and_cleanup.sh <script.py> <env> [-- <script args>]
# Example: ./run_and_cleanup.sh train.py new_env -- --epochs 10 --lr 0.001
set -euo pipefail

PYTHON_SCRIPT="${1:?Usage: $0 <script.py> <env> [-- script args]}"
ENV="${2:?Usage: $0 <script.py> <env> [-- script args]}"
shift 2

# Collect any extra args after '--'
EXTRA_ARGS=()
for arg in "$@"; do
  [[ "$arg" == "--" ]] && continue
  EXTRA_ARGS+=("$arg")
done

if [[ ! -f "$PYTHON_SCRIPT" ]]; then
  echo "Error: Python script not found: $PYTHON_SCRIPT"
  exit 1
fi

LOG_DIR="./run_logs_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${ENV}.log"

echo "==> Script : $PYTHON_SCRIPT"
echo "==> Env    : $ENV"
echo "==> Args   : ${EXTRA_ARGS[*]:-none}"
echo "==> Log    : $LOG_FILE"
echo ""

# Verify env exists
if ! conda info --envs | awk '{print $1}' | grep -qx "$ENV"; then
  echo "ERROR: Environment '$ENV' not found."
  exit 1
fi

echo "=========================================="
echo "==> Running in: $ENV"
echo "=========================================="

# ── Fix: install missing/broken deps before running ────────────────────────
echo "==> Verifying critical dependencies..."
conda run -n "$ENV" pip install \
  --force-reinstall \
  httpx \
  huggingface_hub \
  aiohttp \
  requests \
  2>&1 | tee -a "$LOG_FILE" \
  || echo "    WARNING: Dep verification had issues — attempting run anyway."

echo ""
echo "==> Starting script..."

# ── Run the script ──────────────────────────────────────────────────────────
RESULT="SUCCESS"
if conda run -n "$ENV" python "$PYTHON_SCRIPT" "${EXTRA_ARGS[@]}" \
     2>&1 | tee -a "$LOG_FILE"; then
  echo "    SUCCESS"
else
  EXIT_CODE="${PIPESTATUS[0]}"
  echo "    FAILED (exit code $EXIT_CODE) — see $LOG_FILE"
  RESULT="FAILED (exit $EXIT_CODE)"
fi

# ── Delete environment after run ────────────────────────────────────────────
echo ""
echo "==> Removing environment: $ENV ..."
conda env remove -n "$ENV" --yes \
  && echo "==> Removed: $ENV" \
  || echo "==> WARNING: Could not remove '$ENV'. Run manually: conda env remove -n $ENV"

# ── Summary ─────────────────────────────────────────────────────────────────
echo ""
echo "=========================================="
echo "==> Summary"
echo "=========================================="
printf "%-30s %s\n" "Environment" "Result"
printf "%-30s %s\n" "-----------" "------"
printf "%-30s %s\n" "$ENV" "$RESULT"
echo ""
echo "==> Log saved in: $LOG_FILE"

[[ "$RESULT" == "SUCCESS" ]] || exit 1