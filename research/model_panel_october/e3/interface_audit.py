"""Replay the native tool loop with fixed test calls to audit E3 interfaces without inference."""

import json

import httpx
from manager import ask_for, inputs, thread, tool_hash
from openai import OpenAI
from prepare import HERE


def probe(mode, source, day, data, aliases):
    seen = []

    def reply(request):
        payload = json.loads(request.content)
        seen.append(payload)
        tools = (
            [
                ("screen", {"sort": "range_rank", "descending": False, "limit": 2}),
                ("get_symbols", {"symbols": ["company_0001", "company_0002"]}),
            ]
            if len(seen) == 1
            else [("submit_portfolios", {"portfolios": []})]
        )
        calls = [
            {
                "id": f"test_{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i, (name, args) in enumerate(tools)
        ]
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "offline-interface-test",
                "object": "chat.completion",
                "model": "offline",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": None, "tool_calls": calls},
                    }
                ],
            },
        )

    with OpenAI(
        api_key="offline",
        base_url="https://offline.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    ) as client:
        ask_for(mode)((day, source, data), {329: client}, aliases)
    assert len(seen) == 2
    prompt = seen[0]["messages"][0]["content"]
    screen = next(t["function"] for t in seen[0]["tools"] if t["function"]["name"] == "screen")
    tools = [json.loads(m["content"]) for m in seen[1]["messages"] if m["role"] == "tool"]
    assert len(tools) == 2
    fields = sorted(tools[1]["rows"][0])
    observed = {
        "native_forecast_prompt_hint": "Consider these signals alongside trailing risk and return"
        in prompt,
        "native_forecast_schema_hint": "risk reference" in screen["description"],
        "screen_description": screen["description"],
        "permitted_screen_sorts": screen["parameters"]["properties"]["sort"]["enum"],
        "guessed_rank_sort": tools[0].get("error", "returned_rows")
        if tools[0].get("rows")
        else tools[0].get("error", "no_rows"),
        "lookup_fields": fields,
        "schema_sha256": tool_hash(mode),
    }
    assert observed["native_forecast_prompt_hint"] == (mode == "native" and source != "A")
    assert observed["native_forecast_schema_hint"] == (mode == "native")
    assert ("range_rank" in fields) == (source not in ("A", "values_only"))
    assert ("predicted_range" in fields) == (source != "A")
    if source == "values_only":
        assert "range_rank" not in observed["permitted_screen_sorts"]
        assert observed["guessed_rank_sort"] == "unsupported sort field"
    assert thread.record["submitted"]
    return observed


if __name__ == "__main__":
    design, dates, _, aliases = inputs()
    day = design["sessions"][0]
    data = {**dates[day], "profiles": dates[day]["profiles"][:10]}
    report = {
        arm: probe(mode, arm, day, data, aliases)
        for mode, arm in [
            ("native", "A"),
            ("native", "H20"),
            ("values_only", "values_only"),
            ("rank_no_hint", "rank_no_hint"),
        ]
    }
    (HERE / "interface_audit.json").write_text(json.dumps(report, indent=2) + "\n")
