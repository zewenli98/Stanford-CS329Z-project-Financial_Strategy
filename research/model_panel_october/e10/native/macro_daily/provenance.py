"""Freeze the read-only input code that labels snapshots as official Treasury, Cboe or FRED."""

from concurrent.futures import ThreadPoolExecutor
from probe import read

SOURCES={
    "treasury_workflow":("buzzkillb/yieldwatch.io","5de9370401a20ab8ce98846d8b412b4ac3e7d9b6",".github/workflows/daily-update.yml"),
    "treasury_ingest":("buzzkillb/yieldwatch.io","5de9370401a20ab8ce98846d8b412b4ac3e7d9b6","site/scripts/daily-update.ts"),
    "cboe_ingest":("zifanzhou1024/market-weather-map","7b875f051ea5efb3e24352fed4eb2e37cac31129","scripts/ingest/fetch_cboe.py"),
    "fred_ingest":("zifanzhou1024/market-weather-map","7b875f051ea5efb3e24352fed4eb2e37cac31129","scripts/ingest/fetch_fred_csv.py"),
    "series_catalog":("zifanzhou1024/market-weather-map","7b875f051ea5efb3e24352fed4eb2e37cac31129","scripts/shared/catalog.py"),
}


def inspect(item):
    name,(repo,sha,path)=item
    text=read(name,f"https://raw.githubusercontent.com/{repo}/{sha}/{path}").decode()
    print(name,[x.strip()[:230] for x in text.splitlines() if
          any(word in x.lower() for word in ("treasury.gov","cboe.com","fred.stlouisfed.org","daily-update.ts",
                                             "vix_history","fetchfred","git push"))][:10])


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(inspect,SOURCES.items()))
