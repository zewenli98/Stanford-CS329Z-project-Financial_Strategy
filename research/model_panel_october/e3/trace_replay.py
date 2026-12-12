"""Recover exact model-request bodies from the E3 manager replay and read-only historic receipts."""

import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import httpx
from openai import OpenAI

import manager
from prepare import CONTROLS

HERE = Path(__file__).resolve().parent
OUT = HERE / "traces"
RAW = manager.cross.FOLDER


class MissingReceipt(BaseException):
    """Stop the native retry loop immediately when a replay body has no saved answer."""


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ro(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)


def setup(out):
    out.executescript("""
        create table request(wire_digest text primary key, sha256 text not null,
            utf8_bytes integer not null, gzip_json blob not null);
        create table ledger_attempt(ledger text, ledger_rowid integer, attempt_key text,
            wire_digest text, status text, model text, held_nanos integer, charged_nanos integer,
            generation_id text, response_sha256 text, has_response integer,
            primary key(ledger,attempt_key));
        create table conversation(condition text, requested_seed integer, session text,
            batch integer, profiles_json text, ledger text, saved_order_file text,
            orders_equal integer, usage_equal integer, rounds integer,
            primary key(condition,requested_seed,session,batch));
        create table turn(condition text, requested_seed integer, session text, batch integer,
            round integer, ledger text, wire_digest text, response_key text,
            primary key(condition,requested_seed,session,batch,round));
        create index turn_digest on turn(ledger,wire_digest);
        create index attempt_digest on ledger_attempt(ledger,wire_digest);
    """)


def load_attempts(c, out, label):
    matches = {}
    counts = Counter()
    rows = c.execute("""
        select a.rowid,a.digest,a.status,a.model,a.reserved_nanos,a.charged_nanos,
               a.generation_id,r.data from attempts a left join responses r on a.digest=r.digest
        order by a.rowid
    """)
    for rowid, key, status, model, held, charge, generation, body in rows:
        digest = key.split(":")[0]
        assert len(digest) == 64
        encoded = (body.encode() if isinstance(body,str) else body) if body else None
        out.execute("insert into ledger_attempt values(?,?,?,?,?,?,?,?,?,?,?)",
                    (label,rowid,key,digest,status,model,held,charge,generation,
                     sha(encoded) if encoded else None,int(encoded is not None)))
        counts["attempts"]+=1
        if encoded is not None:
            assert digest not in matches, (label,digest)
            matches[digest]=key
            counts["with_response"]+=1
        else:
            counts["no_response"]+=1
    return matches,dict(counts)


class OfflineExchange:
    def __init__(self, out, databases, matched):
        self.out=out
        self.databases=databases
        self.matched=matched
        self.known=set()

    def begin(self, context, ledger, seed):
        self.context=context
        self.ledger=ledger
        self.seed=seed
        self.rounds=0

    def __call__(self, sdk_request):
        # Serialize exactly as the original charged transport did, retaining only the
        # POST JSON body. The fake SDK client's HTTP headers are never accessed or stored.
        body=json.loads(sdk_request.content)
        assert sdk_request.method=="POST" and body["model"]==manager.meter.MODEL
        rates=manager.meter.MODEL_RATES[body["model"]]
        body.update(seed=self.seed, provider=dict(only=["openai"],require_parameters=True,
                    allow_fallbacks=False,max_price=dict(prompt=rates[0],completion=rates[1],request=0)))
        wire=manager.meter._wire(body)
        digest=manager.meter._portfolio_digest(wire)
        exists=self.out.execute("select 1 from ledger_attempt where ledger=? and wire_digest=? limit 1",
                                (self.ledger,digest)).fetchone()
        if not exists:
            raise MissingReceipt("Reconstructed body differs from the contemporaneous digest: "+digest)
        if digest not in self.known:
            self.out.execute("insert into request values(?,?,?,?)",
                             (digest,sha(wire),len(wire),gzip.compress(wire,compresslevel=3,mtime=0)))
            self.known.add(digest)
        self.rounds+=1
        key=self.matched[self.ledger].get(digest)
        self.out.execute("insert into turn values(?,?,?,?,?,?,?,?)",
                         (*self.context,self.rounds,self.ledger,digest,key))
        if key is None:
            raise MissingReceipt("Contemporaneous attempt lacked a recorded provider answer: "+digest)
        (saved,)=self.databases[self.ledger].execute("select data from responses where digest=?",(key,)).fetchone()
        return httpx.Response(200,request=sdk_request,json=json.loads(saved))


def main():
    OUT.mkdir(exist_ok=True)
    dest=OUT/"requests.sqlite3"
    staged=OUT/"requests.building.sqlite3"
    # A previous fully published export remains intact if replay or verification fails.
    if staged.exists():
        staged.unlink()
    design,days,_,aliases=manager.inputs()
    new=set(manager.SCHEDULE)
    arms=[*design["historical_controls"],*design["new_arms"]]
    assert set(arms)==set(CONTROLS)|set(manager.NEW)
    source_files={"e3":manager.LEDGER,"crossover":RAW/"meter.sqlite3"}
    summary={}
    with ExitStack() as stack:
        out=stack.enter_context(sqlite3.connect(staged))
        setup(out)
        databases={}
        for key,path in source_files.items():
            db=ro(path)
            stack.callback(db.close)
            databases[key]=db
        matched={}
        for label,db in databases.items():
            matched[label],summary[label]=load_attempts(db,out,label)
        ex=OfflineExchange(out,databases,matched)
        mock=stack.enter_context(httpx.Client(transport=httpx.MockTransport(ex),trust_env=False))
        sdk=OpenAI(api_key="offline-placeholder",organization="offline",project="offline",
                   base_url="https://offline.invalid/v1",max_retries=0,http_client=mock)
        asks={m:manager.ask_for(m) for m in manager.MODES}
        missing=[]
        for condition in arms:
            for seed in manager.SEEDS:
                label="e3" if (condition,seed) in new else "crossover"
                original="B0_repeat" if (condition,seed)==("B0",330) else condition
                mode=condition if condition in manager.MODES else "native"
                for date,day in days.items():
                    for batch,users in enumerate(design["batches"]):
                        key=(condition,seed,date,batch)
                        if label=="e3":
                            path=manager.LOCAL/"orders"/str(seed)/str(batch)/f"{date}_{condition}.json"
                        else:
                            folder=RAW/(f"orders_{batch}" if batch else "orders")
                            path=folder/f"{date}_{original}.json"
                        saved=json.loads(path.read_bytes())
                        selected=[u for u in day["profiles"] if u["user"] in users]
                        assert [u["user"] for u in selected]==users
                        ex.begin(key,label,seed)
                        equal=False
                        usage_equal=False
                        try:
                            asks[mode]((date,original,{**day,"profiles":selected}),{329:sdk,330:sdk},aliases,HERE)
                            redone=manager.thread.record
                            equal=all(json.dumps(redone[f],sort_keys=True)==json.dumps(saved[f],sort_keys=True)
                                      for f in ("orders","seed_basket","submitted"))
                            usage_equal=redone["usage"]==saved["usage"]
                            assert equal and usage_equal, key
                        except MissingReceipt as exc:
                            missing.append({"context":key,"reason":str(exc)})
                        out.execute("insert into conversation values(?,?,?,?,?,?,?,?,?,?)",
                                    (*key,json.dumps(users),label,path.relative_to(manager.cross.ROOT).as_posix(),
                                     int(equal),int(usage_equal),ex.rounds))
                out.commit()
            print("Verified condition",condition,"unique bodies",len(ex.known),flush=True)
        assert out.execute("select count(*) from conversation").fetchone()[0]==11*2*31*5
        for label in summary:
            sql="""select count(*),sum(has_response),sum(1-has_response) from ledger_attempt a
                   where ledger=? and exists(select 1 from turn t where t.ledger=a.ledger and
                           t.wire_digest=a.wire_digest)"""
            seen=out.execute(sql,(label,)).fetchone()
            summary[label].update(attempts_with_proven_body=seen[0],priced_responses_mapped=seen[1],
                                  absent_responses_with_proven_body=seen[2])
        stats=dict(ledgers=summary,distinct_bodies=len(ex.known),conversations=11*2*31*5,
                   replayed_and_orders_verified=out.execute("select sum(orders_equal) from conversation").fetchone()[0],
                   condition_rounds=out.execute("select count(*) from turn").fetchone()[0],
                   unknown_provider_replies_are_not_imputed=True,missing=missing)
        for digest,plain_hash,size,blob in out.execute("select * from request"):
            wire=gzip.decompress(blob)
            assert sha(wire)==plain_hash and len(wire)==size and manager.meter._portfolio_digest(wire)==digest
        out.commit()
    out.close()
    staged.replace(dest)
    stats["database_sha256"]=sha(dest.read_bytes())
    write_json(OUT/"summary.json",stats)
    print(json.dumps(stats,default=str)[:3000],flush=True)


if __name__=="__main__":
    main()
