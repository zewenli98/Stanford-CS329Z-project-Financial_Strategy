"""Format only new code and verify formatting did not change executable ASTs."""

import ast
import hashlib
import json
import subprocess
import sys

from financial_strategy.portfolio.study import LAB, ROOT, dump

files = sorted((ROOT / "src/financial_strategy/portfolio").glob("*.py"))
files += [ROOT / "tests/test_portfolio_lab.py"]
files += [
    ROOT / "scripts" / n
    for n in [
        "run_portfolio_optimizer.py",
        "freeze_portfolio_runtime.py",
        "materialize_portfolio_test_data.py",
        "format_portfolio_code.py",
    ]
]


class IgnoreImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None


def tree(p):
    return ast.dump(
        IgnoreImports().visit(ast.parse(p.read_text(encoding="utf-8"))), include_attributes=False
    )


before = {str(p.relative_to(ROOT)): tree(p) for p in files}
frozen = json.loads((LAB / "runtime_before_live_holdout.json").read_text(encoding="utf-8"))
original_integrity = {
    k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == v for k, v in frozen["files"].items()
}
if not all(original_integrity.values()):
    raise RuntimeError("frozen runtime changed before formatting")
args = [str(p) for p in files]
subprocess.run([sys.executable, "-m", "ruff", "format", *args], check=True)
r = subprocess.run([sys.executable, "-m", "ruff", "check", "--fix", *args], check=False)
after = {str(p.relative_to(ROOT)): tree(p) for p in files}
changes = [k for k in before if before[k] != after[k]]
dump(
    LAB / "format_audit.json",
    {
        "frozen_runtime_intact_before_format": original_integrity,
        "non_import_ast_changes": changes,
        "ruff_exit_code": r.returncode,
        "formatted_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    },
)
if changes:
    raise RuntimeError("formatting changed executable AST: " + str(changes))
raise SystemExit(r.returncode)
