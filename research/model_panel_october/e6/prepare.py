"""Construct a balanced, outcome-blind manager-input identification probe."""

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT / "research/rosina_main_study/crossover"))
import run as cross  # noqa: E402


class Captured(Exception):
    pass


def manager_prompt(d):
    def take(client, messages):
        raise Captured(messages[0]["content"])

    profiles = d["profiles"]
    with patch.object(cross.days, "_create_with_retry", take):
        try:
            cross.days._ask_model(
                None,
                d["session"],
                d["index_stats"],
                d["pools"]["B"],
                profiles,
                {r["symbol"] for r in d["pools"]["B"]},
                {u["user"]: u["history"] + "\n" + cross.CASH_RULE for u in profiles},
                range_signal=True,
            )
        except Captured as captured:
            return captured.args[0]
    raise AssertionError("Manager did not build its prompt")


def make():
    days, _, aliases, _ = cross.inputs()
    rng = random.Random(329)
    names = sorted(aliases)
    rng.shuffle(names)
    dates = sorted(days)
    # Each of the 100 distinct aliases occurs once; date counts differ by at most one.
    sampled_dates = dates * 3 + rng.sample(dates, 100 - 3 * len(dates))
    rng.shuffle(sampled_dates)
    contexts = []
    for i, (symbol, date) in enumerate(zip(names, sampled_dates, strict=True)):
        d = days[date]
        prompt = manager_prompt(d)
        alias = aliases[symbol]
        body = cross.days._tool_result(
            "get_symbols", {"symbols": [alias]}, True, "", d["pools"]["B"], d["index_stats"]
        )
        assert len(body["rows"]) == 1 and body["rows"][0]["symbol"] == alias
        raw = prompt + "\nget_symbols returned " + json.dumps(body, separators=(",", ":"))
        shuffled = sorted(aliases.values())
        rng.shuffle(shuffled)
        private = dict(zip(sorted(aliases.values()), shuffled, strict=True))
        hidden = re.sub(
            r"company_\d{4}",
            lambda m, aliases=private: aliases[m[0]],
            raw.replace(date, "[session withheld]"),
        )
        assert date not in hidden
        contexts.append(
            dict(
                id=i,
                date=date,
                symbol=symbol,
                alias=alias,
                hidden_alias=private[alias],
                native=raw,
                masked=hidden,
            )
        )
    path = HERE / "contexts.json"
    path.write_text(json.dumps(contexts, separators=(",", ":")), encoding="utf-8")
    (HERE / "design.json").write_text(
        json.dumps(
            dict(
                seed=329,
                n=100,
                dates=dates,
                models=json.loads((STUDY / "e1/design.json").read_bytes())["core"],
                slots=["native", "masked"],
                exposures=(
                    "Original same-state ten-user B prompt and one authentic get_symbols "
                    "row, all pre-open. The controlled row query is not necessarily one "
                    "the manager originally selected."
                ),
                controlled=(
                    "Redact printed date and consistently randomize aliases anew per "
                    "context. Numeric market fields stay as originally visible."
                ),
                sampling=(
                    "One context per distinct ticker with shuffled balanced assignment to "
                    "the 31 date clusters. No realized returns, ticker list, archive lookup "
                    "or reference alias key supplied to the models."
                ),
                endpoint="https://openrouter.ai/api/v1/chat/completions",
                hard_cap_usd=4,
                context_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    make()
