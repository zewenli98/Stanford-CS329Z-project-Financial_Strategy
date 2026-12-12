"""Inspect immutable public series snapshots and official market source metadata."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
import httpx

HERE = Path(__file__).resolve().parent


def read(label, url):
    target = HERE / "source" / (label + ".gz")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return gzip.decompress(target.read_bytes())
    response = httpx.get(url, follow_redirects=True, timeout=25,
                         headers={"User-Agent":"academic historical data verification"})
    response.raise_for_status()
    payload = response.content
    target.write_bytes(gzip.compress(payload, mtime=0))
    target.with_suffix(".json").write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(payload).hexdigest(),
                            observed_http_date=response.headers.get("date")),indent=2),encoding="utf8")
    return payload


REPOS = ["zifanzhou1024/market-weather-map", "buzzkillb/yieldwatch.io"]


def discover(repo):
    short = repo.split("/")[0]
    url = f"https://api.github.com/repos/{repo}/commits?"
    params=dict(since="2026-10-29T00:00:00Z",until="2026-12-02T00:00:00Z",per_page=100)
    data=json.loads(read(short+"_commits",url+urlencode(params)))
    print(repo,len(data),[(d["sha"][:10],d["commit"]["committer"]["date"],d["commit"]["message"][:60])
                          for d in data[::max(1,len(data)//5)]],flush=True)
    if data:
        target_sha=data[len(data)//2]["sha"]
        tree=json.loads(read(short+"_tree",f"https://api.github.com/repos/{repo}/git/trees/{target_sha}?recursive=1"))
        paths=[r["path"] for r in tree["tree"] if any(s in r["path"].lower()
               for s in ("dgs","histor","daily_curv","vix","yield-curve","latest.json","snapshot"))]
        print(short,"files",paths[:85],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks=[(r,pool.submit(discover,r)) for r in REPOS]
        for k,task in tasks:
            try: task.result()
            except Exception as exc: print(k,repr(exc),flush=True)
