import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
from financial_strategy.portfolio.cycle_data import fetch_nasdaq  # noqa: E402

fetch_nasdaq()
