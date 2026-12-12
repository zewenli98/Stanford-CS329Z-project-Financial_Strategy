"""Cross-check dated Treasury snapshots that precede the later FRED/ALFRED mirrors."""

import csv
import gzip
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from probe import HERE,read

REPO="buzzkillb/yieldwatch.io"


def run(first=False):
    commits=json.loads(gzip.decompress((HERE/"source/buzzkillb_commits.gz").read_bytes()))
    commits=[c for c in commits if c["commit"]["message"].startswith("Daily data update")]
    params=urlencode(dict(created="2026-10-27..2026-12-03",per_page=100))
    runs=json.loads(read("yieldwatch_runs","https://api.github.com/repos/"+REPO+
                         "/actions/workflows/daily-update.yml/runs?"+params))["workflow_runs"]
    def extract(c):
        sha=c["sha"]
        url=f"https://raw.githubusercontent.com/{REPO}/{sha}/site/src/data/rates.json"
        raw=read("treasury_"+sha[:12],url)
        data=json.loads(raw)
        if isinstance(data,dict):
            tables=[v for v in data.values() if isinstance(v,list)]
            assert len(tables)==1, list(data)
            data=tables[0]
        matches=[r for r in runs if r["head_sha"]==c["parents"][0]["sha"] and
                 r["run_started_at"]<=c["commit"]["committer"]["date"]<=r["updated_at"]]
        assert len(matches)==1,(sha,len(matches))
        run=matches[0]
        if first: print("sample",data[-1],len(data),run["updated_at"], flush=True)
        return data,url,sha,run,hashlib.sha256(raw).hexdigest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        material=list(pool.map(extract,commits[:1] if first else commits))
    if first: return
    groups={}
    for data,url,sha,r,digest in sorted(material,key=lambda z:z[3]["updated_at"]):
        for entry in data:
            if entry["date"] < "2026-10-26": continue
            for s,key in (("DGS2","2YR"),("DGS10","10YR")):
                v=next(x["rate"] for x in entry["rates"] if x["maturity"]==key)
                if v is None: continue
                row=dict(series=s,date=entry["date"],value=v,observed_by=r["updated_at"],
                         first_observed_commit=sha,run=r["html_url"],source="U.S. Treasury",
                         raw_url=url,raw_sha256=digest)
                groups.setdefault((s,row["date"],v),row)
    with (HERE/"treasury_first_seen.csv").open("w",newline="",encoding="utf8") as out:
        writer=csv.DictWriter(out,fieldnames=next(iter(groups.values())))
        writer.writeheader()
        writer.writerows(sorted(groups.values(),key=lambda z:(z["series"],z["date"])))
    print("Public Treasury date-values",len(groups))


if __name__=="__main__":
    run("--first" in sys.argv)
