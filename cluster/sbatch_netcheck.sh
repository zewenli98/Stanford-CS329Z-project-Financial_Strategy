#!/bin/bash
# Confirm a compute node can import the project and reach OpenRouter.
# Prints status codes only. The API key is never written to the log.

#SBATCH --job-name=cs329z-net
#SBATCH --partition=normal
#SBATCH --qos=dev
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=NONE
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -uo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Start this with sbatch so it runs on a compute node." >&2
  exit 1
fi

PROJECT="${PROJECT:-$HOME/cs329z}"
cd "$PROJECT"
mkdir -p logs

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy

echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
case "$(hostname)" in
  rice-*)
    echo "refusing to treat a login node as a compute node"
    exit 1
    ;;
esac

SECRET="$HOME/.secrets/cs329z.env"
if [[ ! -f "$SECRET" ]]; then
  echo "Missing secret file: $SECRET" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1090
source "$SECRET" || exit 1
set +a

python3 - <<'PY'
import os
import socket
import urllib.error
import urllib.request

def status(url: str, headers=None) -> str:
    request = urllib.request.Request(url, method="GET", headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return str(response.status)
    except urllib.error.HTTPError as exc:
        return str(exc.code)
    except Exception as exc:
        return type(exc).__name__

print("dns_openrouter", end=" ")
try:
    socket.getaddrinfo("openrouter.ai", 443)
    print("ok")
except socket.gaierror as exc:
    print(type(exc).__name__)

print("tls_openrouter", status("https://openrouter.ai/api/v1/models"))

key = os.environ.get("OPENROUTER_API_KEY", "")
print("key_present", "yes" if key.strip() else "no")
if not key.strip():
    raise SystemExit(1)
auth = status(
    "https://openrouter.ai/api/v1/models",
    {"Authorization": f"Bearer {key}"},
)
print("auth_openrouter", auth)
print("tls_yahoo", status("https://query1.finance.yahoo.com/v8/finance/chart/SPY"))
if auth != "200":
    raise SystemExit(1)
PY
net_status=$?

echo "bars $(test -f data/2023-11-01_2026-10-30/market/daily_bars.parquet && echo ok || echo missing)"
echo "universe $(test -f data/2023-11-01_2026-10-30/universe/sp100_symbols.json && echo ok || echo missing)"
echo "evidence $(test -f data/2023-11-01_2026-10-30/company/evidence.jsonl && echo ok || echo missing)"
echo "macro $(test -f data/2023-11-01_2026-10-30/macro/events.jsonl && echo ok || echo missing)"

if ! uv run python -c 'import financial_strategy, langgraph, polars, openai; print("imports_ok")'; then
  exit 1
fi
exit "$net_status"
