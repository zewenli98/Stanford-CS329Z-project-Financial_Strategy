"""Request public ALFRED real-time periods from its official historical-series download form."""

import io
import json
import time
import zipfile
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent


def main():
    headers = {"User-Agent": "financial-strategy-research/0.1 contact=research@example.com"}
    with httpx.Client(
        headers=headers, timeout=httpx.Timeout(35, connect=12), follow_redirects=True
    ) as client:
        for series in ("DGS2", "DGS10", "VIXCLS"):
            target = HERE / (series + ".zip")
            if target.exists() and (HERE / (series + "_request.json")).is_file():
                continue
            url = "https://alfred.stlouisfed.org/series/downloaddata?seid=" + series
            try:
                source = client.get(url)
                source.raise_for_status()
                assert b"form[file_type]" in source.content
                args = {
                    "form[units]": "lin",
                    "form[obs_start_date]": "2026-09-15",
                    "form[obs_end_date]": "2026-11-30",
                    "form[entered_vintage_dates]": "",
                    "form[file_type]": "2",
                    "form[file_format]": "csv",
                    "form[download_data]": "",
                }
                options = BeautifulSoup(source.content, "html.parser").select("select option")
                dates = [
                    o.get("value", "")
                    for o in options
                    if "2026-10-15" <= o.get("value", "") <= "2026-12-01"
                ]
                assert len(dates) >= 25, (series, dates)
                args["form[selected_vintage_dates][]"] = dates
                response = client.post(url, data=args, headers={"Referer": url})
                response.raise_for_status()
                if not zipfile.is_zipfile(io.BytesIO(response.content)):
                    raise ValueError(f'ALFRED returned no ZIP for {series}')
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    print(series, archive.namelist(), flush=True)
                target.write_bytes(response.content)
                (HERE / (series + "_request.json")).write_text(
                    json.dumps(dict(source=url, fields=args), indent=2)
                )
            except (httpx.HTTPError, AssertionError) as exc:
                print(series, type(exc).__name__, str(exc)[:240], flush=True)
            time.sleep(0.5)
    missing = [key for key in ("DGS2", "DGS10", "VIXCLS") if not (HERE / (key + ".zip")).is_file()]
    if missing:
        raise ValueError(f'Missing historical ALFRED downloads: {missing}')


if __name__ == "__main__":
    main()
