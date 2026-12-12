"""Pin public FRED/Cboe inputs to a scheduled run with a GitHub-issued completion time."""

import csv
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from pathlib import Path
from datetime import datetime,timedelta
from probe import HERE, read

REPO="zifanzhou1024/market-weather-map"
MAP={"DGS2":"us2y","DGS10":"us10y","VIXCLS":"vix"}


def freeze_artifact(job):
    commit,series,path=job
    sha=commit["sha"]
    name=f"{sha[:12]}_{series}"
    url=f"https://raw.githubusercontent.com/{REPO}/{sha}/public/data/series/{path}.json"
    raw=read(name,url)
    obj=json.loads(raw)
    if not isinstance(obj,dict):
        raise ValueError(type(obj))
    assert obj["source"]==("Cboe" if series=="VIXCLS" else "FRED")
    assert obj["series_id"]==path and obj["units"]==("index" if series=="VIXCLS" else "percent")
    observed=[(r["date"],r["value"]) for r in obj["observations"] if r["date"]>="2026-10-26"
              and r["value"] is not None]
    assert observed==sorted(observed)
    return dict(commit=sha,commit_at=commit["commit"]["committer"]["date"],
                parent=commit["parents"][0]["sha"],series=series,raw_url=url,
                sha256=hashlib.sha256(raw).hexdigest(),generated=obj["generated_at_utc"],
                source=obj["source"],provider_url=obj["source_url"],rows=observed)


def run(first=False):
    commits=json.loads(read("zifanzhou1024_commits","https://api.github.com/repos/"+REPO+
                       "/commits?since=2026-10-29T00%3A00%3A00Z&until=2026-12-02T00%3A00%3A00Z&per_page=100"))
    params=urlencode(dict(created="2026-10-28..2026-12-03",per_page=100))
    for filename in ["update-data.yml"]:
        label=filename.split(".")[0]
        runs=json.loads(read(label,"https://api.github.com/repos/"+REPO+"/actions/workflows/"+filename+"/runs?"+params))
        print(label,len(runs["workflow_runs"]),[(r["id"],r["head_sha"][:8],r["event"],r["created_at"],
                       r["updated_at"],r["conclusion"]) for r in runs["workflow_runs"][:3]],flush=True)
    choice=commits[:1] if first else commits
    with ThreadPoolExecutor(max_workers=4) as pool:
        files=list(pool.map(freeze_artifact,[(c,s,p) for c in choice for s,p in MAP.items()]))
    observed=[]
    metadata=[]
    for f in files:
        # A completed public GitHub Actions run's parent, clock and bot commit are independently recorded.
        matches=[r for r in runs["workflow_runs"] if r["head_sha"]==f["parent"]
                 and r["run_started_at"]<=f["commit_at"]<=r["updated_at"]]
        assert len(matches)==1,(f["commit"],len(matches))
        action=matches[0]
        point=action["updated_at"]
        assert f["generated"]<=point
        details=dict(github_run=action["html_url"],run_status=action["conclusion"],observed_by=point,
                     **{k:v for k,v in f.items() if k!="rows"})
        metadata.append(details)
        observed.extend(dict(series=f["series"],date=day,value=value,observed_by=point,
                        first_observed_commit=f["commit"],run=action["id"]) for day,value in f["rows"])
    def out(name,rows):
        with (HERE/name).open("w",newline="",encoding="utf8") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    available={}
    for row in sorted(observed,key=lambda x:x["observed_by"]):
        available.setdefault((row["series"],row["date"],row["value"]),row)
    out("snapshot_manifest.csv",metadata)
    out("first_seen.csv",sorted(available.values(), key=lambda r:(r["series"],r["date"],r["observed_by"])))
    cuts=HERE.parent/"sec/decision_windows.csv"
    selections=[]
    for day in csv.DictReader(cuts.open(encoding="utf8")):
        for series in MAP:
            latest=max((r for r in available.values() if r["series"]==series and
                        r["observed_by"]<day["cutoff_utc"][:19]+"Z"),key=lambda r:(r["date"],r["observed_by"]))
            selections.append(dict(target=day["date"],cutoff=day["cutoff_utc"],**latest))
    out("cutoff_checks.csv",selections)
    print("Coverage",len(metadata),"commit series",len(available),"distinct public date-values",
          len(selections),"cutoff checks",flush=True)


if __name__=="__main__":
    import sys
    run("--first" in sys.argv)
