"""Copy genuine derived input files needed by legacy integration checks."""

import os
import shutil
from pathlib import Path

source = Path(os.environ["PORTFOLIO_SOURCE_ROOT"]) / "data/research100_v1"
target = Path.cwd() / "data/research100_v1"
if target.exists():
    raise RuntimeError("refusing to overwrite regression input data")
shutil.copytree(source, target)
print("Copied original derived research data for regression checks.")
