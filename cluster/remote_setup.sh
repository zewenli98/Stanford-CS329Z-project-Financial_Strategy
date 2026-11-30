#!/bin/bash
# Install a Linux Python 3.12 environment on FarmShare shared storage.
# Run this from a login node. The experiment itself is submitted separately.

set -euo pipefail

PROJECT="${PROJECT:-$HOME/cs329z}"
cd "$PROJECT"
mkdir -p logs runs cache "$HOME/.secrets"
chmod 700 "$HOME/.secrets"
if [[ -f "$HOME/.secrets/cs329z.env" ]]; then
  chmod 600 "$HOME/.secrets/cs329z.env"
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.12
uv sync --frozen
uv run python -c 'import financial_strategy, langgraph, polars, openai; print("imports_ok")'
echo "setup_ok $(hostname) $(date -Is)"
