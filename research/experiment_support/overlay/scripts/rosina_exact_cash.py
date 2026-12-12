"""Adapter for the native Rosina portfolio loop under the matched execution contract."""
import math

import httpx
from openai import OpenAI
from net50_event_models import funded_execute
from net50_event_orders import StageLedger
from october_portfolio_study import cash_guard
from paired_portfolio_client import ENDPOINT, PortfolioTransport


def _client(ledger):
    transport=PortfolioTransport(ledger,seed=329)
    return OpenAI(api_key="metered-locally",base_url=ENDPOINT.removesuffix("/chat/completions"),
                  max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(transport.request)))


def make_client():
    return _client(StageLedger("paired"))


class MultiMonthLedger(StageLedger):
    """Cap both new native monthly portfolio arms together at $5 inside the shared ledger."""

    def __init__(self):
        super().__init__("paired")
        with self._transaction() as database:
            database.execute("CREATE TABLE IF NOT EXISTS native_portfolio_aug_sep "
                             "(digest TEXT PRIMARY KEY REFERENCES attempts(digest))")

    def _record_reservation(self, database, digest):
        super()._record_reservation(database, digest)
        database.execute("INSERT INTO native_portfolio_aug_sep VALUES (?)", (digest,))

    def _request_budget(self, database):
        shared = super()._request_budget(database)
        spent, study = database.execute(
            "SELECT COALESCE(SUM(COALESCE(a.charged_nanos,a.reserved_nanos)),0), "
            "COALESCE(SUM(CASE WHEN b.digest IS NOT NULL "
            "THEN COALESCE(a.charged_nanos,a.reserved_nanos) END),0) "
            "FROM attempts a LEFT JOIN native_portfolio_aug_sep b USING(digest)"
        ).fetchone()
        return min(shared, spent + 5_000_000_000 - study)


def make_multimonth_client():
    return _client(MultiMonthLedger())


def fixed_target(state, target, previous, seed):
    if target is None:
        nav=state["cash"]+sum(q*previous[s] for s,q in state["shares"].items())
        target={s:min(.4,q*previous[s]/nav) for s,q in state["shares"].items()}
    filled,_=cash_guard(state,target,previous,seed)
    total=math.fsum(filled.values())
    weights={s:v*.8/total for s,v in filled.items() if v>0}
    if len(weights)>5 or max(weights.values())>.4+1e-12 or abs(sum(weights.values())-.8)>1e-12:
        raise ValueError("Invalid fixed-cash projection")
    return weights, "exact20_projection" if weights.keys()!=target.keys() or any(abs(weights[s]-target[s])>1e-10 for s in weights) else "none"


def execute(*args):
    cases={bp:funded_execute(*args,bp) for bp in (0,5,10)}
    for _,_,row in cases.values():
        for key in ("return_hit","volatility_hit","both_hit"):
            row[key]=bool(row[key])
    state,filled,record=cases[5]
    record["cost_sensitivity"]={str(bp):{
        "portfolio_return":row["portfolio_return"],"both_hit":row["both_hit"],"return_hit":row["return_hit"],
        "cost_dollars":row.get("fees",0),"return_gap":row["return_gap"]}
        for bp,(_,_,row) in cases.items()}
    return state,filled,record
