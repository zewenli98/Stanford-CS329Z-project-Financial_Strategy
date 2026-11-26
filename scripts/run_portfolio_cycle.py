"""Isolated entry point for the second portfolio experiment; no background service left running."""

import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault(
    "PORTFOLIO_SOURCE_ROOT", r"C:\Users\71761\Desktop\Stanford-CS329Z-project-Financial_Strategy"
)
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
runpy.run_module("financial_strategy.portfolio.cycle_study", run_name="__main__")
