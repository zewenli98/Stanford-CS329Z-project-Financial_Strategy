"""Fetch only public model and endpoint metadata from the official OpenRouter API."""

import concurrent.futures
import datetime as dt
import json
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
BASE = "https://openrouter.ai/api/v1/models"
CANDIDATES = [
    "openai/gpt-5.6-luna",
    "openai/gpt-4o-mini",
    "openai/gpt-4.1-mini",
    "openai/gpt-5-mini",
    "openai/gpt-4.1-nano",
    "qwen/qwen3-32b",
    "qwen/qwen3-30b-a3b-instruct-2507",
    "qwen/qwen3-235b-a22b-2507",
    "openai/gpt-oss-20b",
    "google/gemini-2.5-flash-lite",
    "deepseek/deepseek-chat-v3.1",
    "anthropic/claude-haiku-4.5",
]


def read(slug):
    response = httpx.get(f"{BASE}/{slug}/endpoints", timeout=30)
    if response.status_code != 200:
        return slug, {"status": response.status_code}
    data = response.json()["data"]
    keys = (
        "name",
        "provider_name",
        "tag",
        "context_length",
        "max_completion_tokens",
        "pricing",
        "supported_parameters",
        "status",
        "uptime_last_30m",
        "quantization",
    )
    return slug, {
        "status": 200,
        "id": data.get("id"),
        "canonical_slug": data.get("canonical_slug"),
        "endpoints": [{k: e.get(k) for k in keys} for e in data["endpoints"]],
    }


def main():
    r = httpx.get(BASE, timeout=30)
    r.raise_for_status()
    models = {m["id"]: m for m in r.json()["data"]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as jobs:
        endpoints = dict(jobs.map(read, CANDIDATES))
    for slug, entry in endpoints.items():
        if slug in models:
            entry["catalog"] = {
                k: models[slug].get(k)
                for k in (
                    "canonical_slug",
                    "created",
                    "pricing",
                    "supported_parameters",
                    "hugging_face_id",
                )
            }
    out = {
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "source": BASE,
        "candidates": endpoints,
    }
    (HERE / "catalog.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    for key, value in endpoints.items():
        print(
            key,
            value["status"],
            [
                (
                    e["tag"],
                    e["provider_name"],
                    e["pricing"]["prompt"],
                    e["pricing"]["completion"],
                    sorted(
                        set(e["supported_parameters"] or [])
                        & {"seed", "tools", "structured_outputs", "response_format"}
                    ),
                )
                for e in value.get("endpoints", [])
            ][:9],
        )


if __name__ == "__main__":
    main()
