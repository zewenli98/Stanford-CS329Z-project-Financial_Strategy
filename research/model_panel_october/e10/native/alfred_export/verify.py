"""Verify ALFRED ZIP contents and report vintage coverage without using later values."""

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rows = []
    ahead = []
    for series in ("DGS2", "DGS10", "VIXCLS"):
        path = HERE / (series + ".zip")
        request = json.loads((HERE / (series + "_request.json")).read_bytes())
        with zipfile.ZipFile(path) as snapshot:
            info = snapshot.read("README.txt").decode("utf-8-sig")
            assert "Series ID: " + series in info and "Archival Federal Reserve" in info
            raw = snapshot.read(next(n for n in snapshot.namelist() if n.endswith(".csv")))
        table = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        days = request["fields"]["form[selected_vintage_dates][]"]
        columns = [series + "_" + day.replace("-", "") for day in days]
        assert table.fieldnames == ["observation_date", *columns]
        observations = list(table)
        assert observations and len({r["observation_date"] for r in observations}) == len(
            observations
        )
        for day, col in zip(days, columns, strict=True):
            vals = {
                r["observation_date"]: r[col] for r in observations if r[col] not in ("", ".", "NA")
            }
            ahead.extend(
                dict(series=series, vintage=day, observation_date=d, value=v)
                for d, v in vals.items()
                if d > day
            )
            vals = {d: v for d, v in vals.items() if d <= day}
            assert vals
            rows.append(
                dict(
                    series=series,
                    vintage=day,
                    valid_observations=len(vals),
                    latest_available_date=max(vals),
                    latest_value=vals[max(vals)],
                    zip_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    with (HERE / "vintage_coverage.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / "future_dated_entries.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["series", "vintage", "observation_date", "value"])
        writer.writeheader()
        writer.writerows(ahead)
    print(len(rows), "historical series vintages verified")


if __name__ == "__main__":
    main()
