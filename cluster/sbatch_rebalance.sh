#!/bin/bash
# Run the existing rebalance entry point on a FarmShare compute node.
# Day-level resume is already implemented by the Python script: it writes
# <output>.checkpoint.pkl after every completed day and continues from that
# file when the same command is started again. This wrapper only adds Slurm
# logging, a short retry, and a capped requeue when the allocation is ending.

#SBATCH --job-name=cs329z
#SBATCH --partition=normal
#SBATCH --qos=long
#SBATCH --time=16:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --export=NONE
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --signal=B:USR1@180
#SBATCH --requeue

set -uo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Start this with sbatch so it runs on a compute node." >&2
  exit 1
fi

PROJECT="${PROJECT:-$HOME/cs329z}"
cd "$PROJECT"
mkdir -p logs runs

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy

SECRET="$HOME/.secrets/cs329z.env"
if [[ ! -f "$SECRET" ]]; then
  echo "Missing secret file: $SECRET" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1090
source "$SECRET" || exit 1
set +a
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "OPENROUTER_API_KEY is empty" >&2
  exit 1
fi

MAX_TRIES=3
MAX_REQUEUE=4
COUNT_FILE="logs/${SLURM_JOB_NAME}.requeues"
requeues=0
if [[ -f "$COUNT_FILE" ]]; then
  requeues="$(tr -cd '0-9' < "$COUNT_FILE")"
  requeues="${requeues:-0}"
fi

stop=0
child=0
request_requeue() {
  stop=1
  if [[ "$child" -ne 0 ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
    child=0
  fi
  requeues=$((requeues + 1))
  echo "$requeues" > "$COUNT_FILE"
  echo "allocation ending; requeue ${requeues}/${MAX_REQUEUE} at $(date -Is)"
  if [[ "$requeues" -le "$MAX_REQUEUE" ]]; then
    scontrol requeue "$SLURM_JOB_ID" || true
  else
    echo "requeue cap reached; the checkpoint is still on disk"
  fi
}
trap request_requeue USR1

echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is) prior_requeues=${requeues}"
echo "argv: $*"

status=1
for try in $(seq 1 "$MAX_TRIES"); do
  if [[ "$stop" -eq 1 ]]; then
    break
  fi
  echo "--- attempt ${try}/${MAX_TRIES} $(date -Is) ---"
  uv run python -u scripts/run_llm_portfolio_rebalance.py "$@" &
  child=$!
  if wait "$child"; then
    status=0
  else
    status=$?
  fi
  child=0
  if [[ "$status" -eq 0 ]]; then
    rm -f "$COUNT_FILE"
    echo "completed $(date -Is)"
    exit 0
  fi
  if [[ "$stop" -eq 1 ]]; then
    break
  fi
  echo "python exit status ${status}"
  if [[ "$try" -lt "$MAX_TRIES" ]]; then
    echo "sleeping 60s, then resuming from the checkpoint"
    sleep 60
  fi
done

if [[ "$stop" -eq 1 ]]; then
  # Stay up until Slurm delivers the final termination signal. Exiting
  # immediately can drop the requeue that was just requested.
  sleep 150
  exit 1
fi
echo "failed after ${MAX_TRIES} attempts, status ${status}, at $(date -Is)"
exit "$status"
