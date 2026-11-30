#!/usr/bin/env bash
# Local controls for the FarmShare copy of this project.
# Authentication is a Kerberos ticket: kinit ruohua22@stanford.edu

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${FARM_HOST:-farmshare}"
REMOTE_DIR="${FARM_DIR:-cs329z}"

usage() {
  cat <<'EOF'
Usage: cluster/farmshare.sh <command>

  sync       Copy code, uncommitted edits, and data to ~/cs329z
  secrets    Copy .env to ~/.secrets/cs329z.env (mode 600)
  setup      Install uv and the locked Python environment
  netcheck   Submit a short compute-node API check
  smoke      Submit a 1-day, 1-portfolio A/B check
  submit     Submit the rebalance job; extra args go to the Python script
  status     Show your Slurm queue
  logs       Tail the newest job log
  cancel ID  Cancel one job, or all cs329z jobs when ID is omitted
  pull       Copy remote runs and logs into runs/farmshare
EOF
}

need_ticket() {
  if ! klist -s 2>/dev/null; then
    echo "No Kerberos ticket. In Terminal, run: kinit ruohua22@stanford.edu" >&2
    exit 2
  fi
}

remote() {
  ssh -o BatchMode=yes "$HOST" "$@"
}

sync_tree() {
  need_ticket
  remote "mkdir -p ~/${REMOTE_DIR}/logs ~/${REMOTE_DIR}/runs"
  rsync -az --partial --human-readable --info=stats2 \
    --exclude '.git/' \
    --exclude '.venv/' \
    --exclude '.cursor/' \
    --exclude 'runs/' \
    --exclude 'cache/' \
    --exclude 'results/' \
    --exclude '.env' \
    --exclude '.env.*' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '.ruff_cache/' \
    --exclude '.mypy_cache/' \
    --exclude '.DS_Store' \
    --exclude '*.pyc' \
    "${ROOT}/" "${HOST}:${REMOTE_DIR}/"
}

copy_secrets() {
  need_ticket
  if [[ ! -f "${ROOT}/.env" ]]; then
    echo "Local .env is missing" >&2
    exit 1
  fi
  remote 'mkdir -p ~/.secrets && chmod 700 ~/.secrets'
  rsync -a "${ROOT}/.env" "${HOST}:.secrets/cs329z.env"
  remote 'chmod 600 ~/.secrets/cs329z.env && test -s ~/.secrets/cs329z.env'
  remote 'python3 -c "from pathlib import Path; text=Path.home().joinpath(\".secrets/cs329z.env\").read_text(); print(\"secret_file_ok\", \"OPENROUTER_API_KEY=\" in text)"'
}

setup_env() {
  need_ticket
  ssh -o BatchMode=yes "$HOST" "PROJECT=\$HOME/${REMOTE_DIR} bash -s" < "${ROOT}/cluster/remote_setup.sh"
}

submit_netcheck() {
  need_ticket
  remote "cd ~/${REMOTE_DIR} && mkdir -p logs && sbatch cluster/sbatch_netcheck.sh"
}

submit_smoke() {
  need_ticket
  remote "cd ~/${REMOTE_DIR} && mkdir -p logs runs && sbatch --job-name=cs329z-smoke --qos=dev --time=02:00:00 --cpus-per-task=4 --mem=16G cluster/sbatch_rebalance.sh --days 1 --starting-portfolios 1 --arms llm_history_only,llm_with_range --workers 2 --output runs/smoke_ab.json"
}

submit_job() {
  need_ticket
  remote "cd ~/${REMOTE_DIR} && mkdir -p logs runs && sbatch cluster/sbatch_rebalance.sh $(printf '%q ' "$@")"
}

show_status() {
  need_ticket
  remote 'squeue -u "$USER" -o "%.18i %.24j %.10T %.12M %.12l %.20R"'
}

show_logs() {
  need_ticket
  remote "cd ~/${REMOTE_DIR} && latest=\$(ls -t logs/*.out 2>/dev/null | head -1) && if [[ -z \"\$latest\" ]]; then echo 'no logs yet'; else echo \"\$latest\"; tail -n 60 \"\$latest\"; fi"
}

cancel_job() {
  need_ticket
  if [[ $# -eq 0 ]]; then
    remote 'scancel -u "$USER" -n cs329z; scancel -u "$USER" -n cs329z-smoke; scancel -u "$USER" -n cs329z-net'
  else
    remote "scancel $(printf '%q ' "$@")"
  fi
}

pull_results() {
  need_ticket
  mkdir -p "${ROOT}/runs/farmshare"
  rsync -az --partial --info=stats2 \
    "${HOST}:${REMOTE_DIR}/runs/" "${ROOT}/runs/farmshare/runs/"
  rsync -az --partial --info=stats2 \
    "${HOST}:${REMOTE_DIR}/logs/" "${ROOT}/runs/farmshare/logs/"
}

command="${1:-}"
if [[ -z "$command" ]]; then
  usage
  exit 1
fi
shift

case "$command" in
  sync) sync_tree ;;
  secrets) copy_secrets ;;
  setup) setup_env ;;
  netcheck) submit_netcheck ;;
  smoke) submit_smoke ;;
  submit) submit_job "$@" ;;
  status) show_status ;;
  logs) show_logs ;;
  cancel) cancel_job "$@" ;;
  pull) pull_results ;;
  *)
    usage
    exit 1
    ;;
esac
