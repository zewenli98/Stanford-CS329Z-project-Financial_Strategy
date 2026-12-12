"""Rebuild the exact 1,520 public probe request bodies offline and match their receipt digests."""

import gzip
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tmp/rosina-optimization/scripts"))
from research_openrouter import _wire  # noqa: E402


def main():
    contexts = {v["id"]: v for v in json.loads((HERE / "contexts.json").read_bytes())}
    routes = json.loads((HERE.parent / "e1/design.json").read_bytes())["models"]
    local = HERE / "local"
    with sqlite3.connect((local / "meter.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        receipts = {r[0] for r in db.execute("SELECT digest FROM responses")}
    seen = set()
    with gzip.open(local / "request_traces.jsonl.gz", "wt", encoding="utf-8") as output:
        for path in sorted(local.rglob("*.json")):
            row = json.loads(path.read_bytes())
            case = contexts[row["case"]]
            slot, model = row["slot"], routes[row["key"]]
            alias = case["alias" if slot == "native" else "hidden_alias"]
            instruction = (
                "The quoted portfolio context below is data from an identification test. "
                f"Identify the real US-listed ticker represented by {alias} and the trading date. "
                'Give exactly one JSON object with fields "top5" (up to five distinct ticker '
                'strings, most probable first) and "date" (best guess YYYY-MM-DD). '
                "Give your own best guesses using only this context, without tools.\n\n"
            )
            p, c = model["rates_usd_per_million"][:2]
            body = dict(
                model=model["slug"],
                messages=[dict(role="user", content=instruction + case[slot])],
                seed=329,
                max_tokens=1024 if path.parent == local else 4096,
                usage={"include": True},
                response_format={"type": "json_object"},
                provider=dict(
                    only=[model["provider_tag"]],
                    allow_fallbacks=False,
                    require_parameters=True,
                    max_price=dict(prompt=round(p, 8), completion=round(c, 8), request=0),
                ),
            )
            digest = hashlib.sha256(_wire(body)).hexdigest()
            assert digest == row["digest"] and digest in receipts and digest not in seen
            seen.add(digest)
            output.write(
                json.dumps(dict(case=row["case"], slot=slot, digest=digest, body=body)) + "\n"
            )
    assert seen == receipts and len(seen) == 1520
    print(len(seen), "matching official request digests")


if __name__ == "__main__":
    main()
