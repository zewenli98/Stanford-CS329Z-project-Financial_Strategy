"""Freeze evidence-grounded portfolio edits, test development coverage and produce paired orders."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import numpy as np
from export_risk80_menu_packets import premarket_packet
from research_openrouter import OpenRouterResearch, _wire
from run_llm_portfolio_days import MODEL, user_grid
from run_october_risk_menu import LEDGER, ROOT, json_read, write
from study_risk80_scenarios import load_inputs

from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.portfolio.procedure import company_aliases

RUN = ROOT / "research_runs/risk80/net50"
OUT = RUN / "event"
ARCH = ROOT / "data/2023-11-01_2026-10-30/company"
EXP = ROOT / "research_runs/risk80/live_expanded"
FROZEN = ROOT / "research_runs/risk80/menu_coverage"
CAP_NANOS = {
    "pipeline": 2_000_000_000,
    "propose": 8_000_000_000,
    "paired": 15_000_000_000,
    "repeat": 10_000_000_000,
}
NY = ZoneInfo("America/New_York")
HEADER = re.compile(
    r"\bItem\s+2\.02(?:\s*[.\-:–—]?\s*Results\s+of\s+Operations\s+and\s+Financial\s+Condition)?",
    re.I,
)
PROPOSER = (
    "Before the regular open, evaluate this verified issuer disclosure for a simulated allocation. "
    "Use only the supplied anonymized facts. Filing an 8-K about operating results establishes an "
    "event; alone it gives no earnings surprise or return direction. Select at most one legal "
    "single-name substitution when removing a recently reporting issuer from a baseline candidate "
    "could reduce the next session's range without sacrificing the profile's aim needlessly. "
    "Each listed edit creates a new equal-weight 80%-invested portfolio. Return NO_PROPOSAL when "
    "the evidence or quantitative case is weak. Give the cited source ID and the event company's "
    "directional range assessment. Never claim that "
    "an unreported price or same-day outcome is known."
)
FIELDS = {
    "development": "All 2024–2025 native sessions, frozen before the development packet scoring. "
    "Only SEC Item 2.02 disclosures accepted after the immediately preceding market "
    "close and by 09:00 New York on the traded date qualify.",
    "candidate": "An original 2- or 5-name equal-weight "
    "basket may remove one newly reporting issuer "
    "and replace it with one of the six lowest positive premarket 20/60/HAR-X blended "
    "range names, excluding all overnight reporters. Must be a genuinely different legal "
    "basket. One proposal per date. Ties alphabetic. No supported edit means abstain.",
    "gate": "After freezing all proposed development menus, expand the October live branch only if "
    "at least one development date gains a risk-hit "
    "account that no original menu option could hit.",
    "groups": "Original versus augmented candidate set, independently crossed with the identical "
    "frozen scaled selector and a true model. Historical original-model controls are "
    "identified as historical when the development gate suppresses expansion.",
    "research_model": MODEL,
    "provider": "OpenAI only via OpenRouter",
    "cash": 0.2,
    "max_stock": 0.4,
    "initial_occupied_nanos": 10_758_273_770,
    "absolute_limit_nanos": 60_758_273_770,
    "stages_nanos": CAP_NANOS,
    "untouchable_forward_reserve_nanos": 15_000_000_000,
    "proposal_instruction": PROPOSER,
}


class StageLedger(OpenRouterResearch):
    maximum_budget_usd = Decimal("60.75827377")
    _wire_locks = {}
    _lock = threading.Lock()

    def __init__(self, stage):
        self.stage = stage
        if stage not in CAP_NANOS:
            raise ValueError("Unsupported budget stage")
        dotenv = ROOT / ".env"
        super().__init__(
            dotenv if dotenv.is_file() else ROOT.parents[1] / ".env",
            LEDGER,
            self.maximum_budget_usd,
        )
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS net50_event_billing (digest TEXT PRIMARY KEY "
                "REFERENCES attempts(digest), stage TEXT NOT NULL)"
            )

    def _record_reservation(self, database, digest):
        database.execute("INSERT INTO net50_event_billing VALUES (?, ?)", (digest, self.stage))

    def complete(self, model, messages, *, schema, max_tokens=600, seed=0):
        lock_key = hashlib.sha256(_wire([model, messages, schema, max_tokens, seed])).hexdigest()
        with self._lock:
            lock = self._wire_locks.setdefault(lock_key, threading.Lock())
        with lock:
            return super().complete(
                model, messages, schema=schema, max_tokens=max_tokens, seed=seed
            )

    def _request_budget(self, database):
        spent = database.execute(
            "SELECT COALESCE(SUM(COALESCE(charged_nanos,reserved_nanos)),0) FROM attempts"
        ).fetchone()[0]
        staged = database.execute(
            "SELECT COALESCE(SUM(COALESCE(charged_nanos,reserved_nanos)),0) "
            "FROM attempts JOIN net50_event_billing USING(digest) WHERE stage=?",
            (self.stage,),
        ).fetchone()[0]
        return min(45_758_273_770, spent + CAP_NANOS[self.stage] - staged)


def atomic_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        for row in rows:
            f.write(_wire(row).decode() + "\n")
        tmp = Path(f.name)
    tmp.replace(path)


def locked(path, obj):
    if path.exists() and json_read(path) != obj:
        raise RuntimeError(f"Conflicting frozen artifact {path}")
    if not path.exists():
        write(path, obj)


def verified_sources(dates, symbols):
    calendar = TradingCalendar()
    opens = [calendar.session_open(d).astimezone(NY).replace(hour=9, minute=0) for d in dates]
    closes = [calendar.session_close(calendar.previous_session(d)) for d in dates]
    aliases = company_aliases(symbols)
    events = defaultdict(dict)
    for line in (ARCH / "evidence.jsonl").open(encoding="utf8"):
        r = json.loads(line)
        symbol = r["symbol"].upper().replace(".", "-")
        if (
            r.get("filing_form") != "8-K"
            or r.get("source_type") != "sec_filing"
            or symbol not in aliases
        ):
            continue
        t = datetime.fromisoformat(r["available_at"])
        i = bisect.bisect_left(opens, t)
        if i >= len(dates) or not closes[i] < t <= opens[i] or not r.get("content_path"):
            continue
        if any(
            datetime.fromisoformat(r[k]) > opens[i]
            for k in ("published_at", "first_seen_at", "event_time")
        ):
            continue
        path = (ARCH / r["content_path"]).resolve()
        if not path.is_relative_to(ARCH.resolve()) or not path.is_file():
            continue
        text = path.read_text(encoding="utf8")
        m = HEADER.search(text)
        if not m:
            continue
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        if (
            content_hash != r["document_content_hash"]
            or content_hash != r["content_hash"]
            or not r["source_url"].startswith("https://www.sec.gov/Archives/edgar/data/")
        ):
            raise ValueError(f"SEC source integrity error: {r['evidence_id']}")
        date, s = str(dates[i]), symbol
        old = events[date].get(s)
        if old and (old["available_at"], old["source_id"]) <= (r["available_at"], r["evidence_id"]):
            continue
        alias_id = "E" + hashlib.sha256(r["evidence_id"].encode()).hexdigest()[:14]
        events[date][s] = {
            "evidence_alias": alias_id,
            "company_alias": aliases[s],
            "source_id": r["evidence_id"],
            "available_at": r["available_at"],
            "cutoff": opens[i].isoformat(),
            "previous_close": closes[i].isoformat(),
            "form": "8-K",
            "item": "2.02",
            "quote": m.group(),
            "start": m.start(),
            "end": m.end(),
            "content_sha256": content_hash,
            "path": str(path.relative_to(ARCH.resolve())),
        }
    return events


def legal_offer(raw, symbols, sidx, aliases, widths, har, events):
    originals = {tuple(sorted(v["weights"])) for v in raw["options"].values()}
    impacted = sorted(set(events) & set().union(*(set(o) for o in originals)))
    if not impacted:
        return {}, {}
    med = np.median(widths[-20:, :-1], axis=0)
    trim = np.sort(widths[-60:, :-1], axis=0)[6:-6].mean(axis=0)
    blend = ((med + trim) / 2 * har * widths[-120:, :-1].mean(axis=0)) ** (1 / 3)
    available = sorted(
        (
            s
            for s in symbols
            if s not in events and np.isfinite(blend[sidx[s]]) and blend[sidx[s]] > 0
        ),
        key=lambda s: (blend[sidx[s]], s),
    )[:6]
    options, mapped = {}, {}
    seen = set()
    for menu_id, info in raw["options"].items():
        names = set(info["weights"])
        for old in sorted(names & set(impacted)):
            source = events[old]
            for new in available:
                stocks = tuple(sorted((names - {old}) | {new}))
                if new in names or stocks in originals or (stocks, old) in seen:
                    continue
                seen.add((stocks, old))
                key = f"X{len(options) + 1:03d}"
                options[key] = {
                    "base_id": menu_id,
                    "remove": aliases[old],
                    "add": aliases[new],
                    "evidence": source["evidence_alias"],
                    "estimated_width_removed": round(float(blend[sidx[old]]), 7),
                    "estimated_width_added": round(float(blend[sidx[new]]), 7),
                    "basket": [aliases[s] for s in stocks],
                    "each_weight": 0.8 / len(stocks),
                }
                mapped[key] = {
                    "weights": {s: 0.8 / len(stocks) for s in stocks},
                    "evidence": source["evidence_alias"],
                    "remove": old,
                    "add": new,
                    "base_id": menu_id,
                }
    return options, mapped


def source_view(src):
    return {
        k: src[k]
        for k in ("evidence_alias", "company_alias", "available_at", "form", "item", "quote")
    }


def make_inputs(extended=False):
    dates, symbols, close, fills, widths, har = load_inputs(include_december=extended)
    sidx = {s: i for i, s in enumerate(symbols)}
    aliases = company_aliases(symbols)
    periods = [
        d
        for d in dates
        if d.year in (2024, 2025) or (d.year == 2026 and (extended or d.month == 10))
    ]
    events = verified_sources([d for d in periods if str(d) <= "2026-10-30"], symbols)
    old_oct = json_read(FROZEN / "october_premarket_packets.json")
    packets = {}
    for i, d in enumerate(dates):
        if d not in periods:
            continue
        day = str(d)
        raw = (
            old_oct[day]
            if day in old_oct
            else premarket_packet(
                symbols, widths[i - 121 : i], close[i - 61 : i, :-1], har[i], (12, 8)
            )
        )
        options, mapping = legal_offer(
            raw, symbols, sidx, aliases, widths[i - 121 : i], har[i], events[day]
        )
        evidence = {m["evidence"] for m in mapping.values()}
        packet = {
            "date": day,
            "evidence": [
                source_view(x) for x in events[day].values() if x["evidence_alias"] in evidence
            ],
            "legal_edits": options,
        }
        packets[day] = {"raw": raw, "packet": packet, "map": mapping, "i": i}
    return dates, symbols, close, fills, widths, har, events, packets


def existing_orders(inputs):
    *_, packets = inputs
    fixed, model = [], []
    for row in json_read(EXP / "result.json")["account_days"]:
        d, uid = row["session"], row["user"]
        p = user_grid()[uid - 1]
        raw = packets[d]["raw"]
        rec = raw["recommended_by_allowance_bp"][str(round(10000 * p["extra_volatility"]))]
        for bucket, name, weights in (
            (fixed, "event_original_fixed", raw["options"][rec]["weights"]),
            (model, "event_original_model_archived", row["executed_target"]),
        ):
            bucket.append({"date": d, "strategy": name, "user_id": uid, "weights": weights})
    return fixed, model


def propose_one(ledger, day, info, folder, seed):
    dest = folder / (day + ".json")
    inp = info["packet"]
    identity = hashlib.sha256(_wire([PROPOSER, inp, seed])).hexdigest()
    if dest.exists():
        obj = json_read(dest)
        if obj["frozen_input_sha256"] != identity:
            raise ValueError("Proposal input differs from archived response")
        return obj
    choice = None
    attempts = []
    if info["map"]:
        choices = ["NO_PROPOSAL", *info["map"]]
        evidence = ["NONE", *sorted({x["evidence"] for x in info["map"].values()})]
        props = {
            "edit": {"type": "string", "enum": choices},
            "evidence": {"type": "string", "enum": evidence},
            "range_rationale": {
                "type": "string",
                "enum": ["insufficient", "fresh_event_may_widen_range"],
            },
        }
        schema = {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }
        messages = [
            {"role": "system", "content": PROPOSER},
            {"role": "user", "content": _wire(inp).decode()},
        ]
        for attempt in range(2):
            sent = (
                messages
                if attempt == 0
                else [
                    *messages,
                    {
                        "role": "user",
                        "content": "Submit a valid schema response; cite "
                        "the source tied to the selected edit.",
                    },
                ]
            )
            response = ledger.complete(
                MODEL, sent, schema=schema, max_tokens=1400 if not attempt else 3000, seed=seed
            )
            attempts.append(response)
            ans = response["data"]
            if response["status"] not in (
                "ok",
                "cached",
                "invalid_output",
                "previous_invalid_output",
            ):
                raise RuntimeError(f"Meter stopped {day}: {response['status']}")
            if ans and (
                (
                    ans["edit"] == "NO_PROPOSAL"
                    and ans["evidence"] == "NONE"
                    and ans["range_rationale"] == "insufficient"
                )
                or (
                    ans["edit"] in info["map"]
                    and ans["evidence"] == info["map"][ans["edit"]]["evidence"]
                    and ans["range_rationale"] == "fresh_event_may_widen_range"
                )
            ):
                choice = ans["edit"]
                break
        reason = (
            "accepted"
            if choice not in (None, "NO_PROPOSAL")
            else "model_abstained"
            if choice
            else "rejected_invalid"
        )
    else:
        reason = "no_eligible_evidenced_substitution"
    obj = {
        "frozen_input_sha256": identity,
        "date": day,
        "reason": reason,
        "choice": choice,
        "proposal": info["map"].get(choice),
        "attempts": attempts,
    }
    write(dest, obj)
    return obj


def corresponding_record(d, info):
    name = (
        "development_proposals"
        if d[:4] in ("2024", "2025")
        else "october_proposals"
        if d.startswith("2026-10")
        else "additional_proposals"
    )
    digest = hashlib.sha256(_wire([PROPOSER, info["packet"], 329])).hexdigest()
    for path in (OUT / "canonical" / name / (d + ".json"), OUT / name / (d + ".json")):
        if path.is_file():
            obj = json_read(path)
            if obj["frozen_input_sha256"] == digest:
                return obj
    return None


def canonical_request(ledger, d, info):
    previous = corresponding_record(d, info)
    if previous is not None:
        return previous
    name = (
        "development_proposals"
        if d[:4] in ("2024", "2025")
        else "october_proposals"
        if d.startswith("2026-10")
        else "additional_proposals"
    )
    return propose_one(ledger, d, info, OUT / "canonical" / name, 329)


def gate(inputs, proposals):
    dates, symbols, _, _, widths, _, _, packets = inputs
    lookup = {s: i for i, s in enumerate(symbols)}
    by_day = {}
    for d, p in proposals.items():
        info = packets[d]
        realized = widths[info["i"]]

        def score(w, realized=realized):
            w0 = sum(weight * realized[lookup[s]] for s, weight in w.items())
            return sum(
                w0 <= max(0.0, realized[-1] + u["extra_volatility"]) + 1e-12 for u in user_grid()
            )

        old = max(score(v["weights"]) for v in info["raw"]["options"].values())
        submitted = score(p["proposal"]["weights"]) if p["proposal"] else old
        by_day[d] = {
            "original_max": int(old),
            "augmented_max": int(max(old, submitted)),
            "gain": int(max(0, submitted - old)),
            "submitted": p["proposal"] is not None,
        }
    return {
        "development_days": len(by_day),
        "proposals": sum(x["submitted"] for x in by_day.values()),
        "dates_gaining": sum(x["gain"] > 0 for x in by_day.values()),
        "additional_reachable_account_days": sum(x["gain"] for x in by_day.values()),
        "days": by_day,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--october-proposals", action="store_true")
    args = parser.parse_args()
    locked(OUT / "protocol.json", FIELDS)
    data = make_inputs()
    *_, events, packets = data
    canonical = OUT / "canonical"
    atomic_lines(
        canonical / "evidence_local.jsonl",
        ({"date": d, "symbol": s, **rec} for d, m in events.items() for s, rec in m.items()),
    )
    fixed, model = existing_orders(data)
    if not (RUN / "event_orders.jsonl").exists():
        atomic_lines(RUN / "event_orders.jsonl", [*fixed, *model])
    dev = {d: i for d, i in packets.items() if d[:4] in ("2024", "2025")}
    octo = {d: i for d, i in packets.items() if d.startswith("2026-10")}
    summary = {
        "development_days": len(dev),
        "eligible_development_days": sum(bool(p["map"]) for p in dev.values()),
        "october_days": len(octo),
        "eligible_october_days": sum(bool(p["map"]) for p in octo.values()),
        "verified_company_days": sum(len(m) for m in events.values()),
    }
    locked(
        canonical / "input_lock.json",
        {
            "summary": summary,
            "packets_sha256": {
                d: hashlib.sha256(_wire(p["packet"])).hexdigest() for d, p in packets.items()
            },
        },
    )
    print(summary, flush=True)
    if args.development or args.october_proposals:
        if (
            args.october_proposals
            and json_read(canonical / "development_gate.json")["dates_gaining"] < 1
        ):
            raise RuntimeError("Development gate is closed")
        sample = octo if args.october_proposals else dev
        ledger = StageLedger("propose")
        with ThreadPoolExecutor(max_workers=6) as pool:
            future = {d: pool.submit(canonical_request, ledger, d, v) for d, v in sample.items()}
            results = {d: f.result() for d, f in future.items()}
        if args.development:
            result = gate(data, results)
            write(canonical / "development_gate.json", result)
            print({k: v for k, v in result.items() if k != "days"}, flush=True)


if __name__ == "__main__":
    main()
