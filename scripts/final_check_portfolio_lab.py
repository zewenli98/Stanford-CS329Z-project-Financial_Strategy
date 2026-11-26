"""Finish offline verification and record the final workspace state."""
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime

from financial_strategy.portfolio.study import LAB, ROOT, dump

files=sorted((ROOT/'src/financial_strategy/portfolio').glob('*.py'))
files+=[ROOT/'tests/test_portfolio_lab.py']
files+=sorted((ROOT/'scripts').glob('*portfolio*.py'))
commands=[
    [sys.executable,'-m','ruff','check',*[str(p) for p in files]],
    [sys.executable,'-m','financial_strategy.portfolio.audit'],
    [sys.executable,'scripts/run_portfolio_optimizer.py','--date','2026-09-08',
     '--basket','diversified'],
]
for command in commands:
    subprocess.run(command,check=True)
x=ET.parse(LAB/'regression-tests.xml').getroot()
suites=list(x.iter('testsuite'))
stats={k:sum(int(s.get(k,'0')) for s in suites) for k in ('tests','failures','errors','skipped')}
record={'finished_at':datetime.now(UTC).isoformat(),'regression':stats,
        'static_checks':'passed','single_decision_smoke':'passed',
        'final_source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in files},
        'format_cleanup':('unused loop variables renamed; '
                          'prompt strings, model and policy unchanged'),
        'paid_calls_finished':True}
dump(LAB/'final_verification.json',record)
print(json.dumps(record,ensure_ascii=False),flush=True)
if stats['failures'] or stats['errors'] or stats['skipped']:
    raise SystemExit(1)
