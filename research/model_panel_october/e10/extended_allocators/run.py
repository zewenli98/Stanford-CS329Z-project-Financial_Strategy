"""Offline forecast allocator extension, gated on full, verified native November inputs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE=Path(__file__).resolve().parent
PANEL=HERE.parents[1]
NATIVE=HERE.parent/"native"
PRIOR=PANEL.parent/"rosina_main_study/native"
E2=PANEL/"e2"
sys.path.insert(0,str(E2))
from engine import EXCESS, SPREAD, USER_RISK, Inputs, PAIRED, PROTOCOLS
from run import METHODS, account_frame, make_weights, month_starts, score_weights
from validate_fda import select as scalar_select

FIELDS={"risk":"risk","return_hit":"return","joint":"joint","portfolio_return":"ret",
        "cash":"cash","turnover":"turn"}
ALL=["FDA_low","FDA_beta","Rosina_B","low120_pair"]
PAIRS=[("FDA_low","Rosina_B"),("FDA_beta","Rosina_B"),("FDA_low","low120_pair"),
       ("FDA_beta","low120_pair"),("Rosina_B","low120_pair")]
KEY=["date","user","group"]
PROTOCOL=PROTOCOLS[0]
MONTH="2026-11"


def readjson(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def strategies(rules, paired):
    """Match all four strategies to the identical profile/date keys and verify rule parity."""
    records=rules.select(*KEY,"method",*FIELDS)
    joined=records.filter(pl.col("method")=="low120_pair").join(paired,on=KEY,validate="1:1")
    assert len(joined)==len(paired)
    for field, short in FIELDS.items():
        np.testing.assert_allclose(joined[field],joined["two_"+short],atol=2e-12,rtol=0)
    model=paired.select(*KEY,pl.lit("Rosina_B").alias("method"),
                        *[pl.col("b_"+short).alias(name) for name,short in FIELDS.items()])
    all_rows=pl.concat([records, model],how="vertical_relaxed").sort("method",*KEY)
    assert all_rows.select("method",*KEY).n_unique()==len(all_rows)
    assert len(all_rows)==4*len(paired)
    for s in all_rows.partition_by("method"):
        assert s.select(KEY).equals(model.sort(*KEY).select(KEY))
        assert (s["joint"]==(s["risk"]&s["return_hit"])).all()
    return all_rows


def historical():
    selected=(pl.col("method").is_in(METHODS)&(pl.col("signal")=="B")) | (
        (pl.col("method")=="low120_pair")&(pl.col("signal")=="none"))
    rules=pl.read_parquet(E2/"account_days.parquet").filter(
        (pl.col("protocol")==PROTOCOL)&pl.col("month").is_in(PAIRED)&selected)
    reference=pl.read_parquet(PRIOR/"profile_pairs.parquet").filter(
        (pl.col("protocol")==PROTOCOL)&pl.col("date").str.slice(0,7).is_in(PAIRED))
    series=strategies(rules,reference)
    assert series["date"].n_unique()==129 and len(series)==129*50*4
    return series


def verify_rule_accounts(inputs, sessions, predictions, choices, scored_accounts):
    """Reselect the stocks, then carry a separate dollar book for every user."""
    by_key={(r["method"],r["date"],r["user"]):r for r in scored_accounts.iter_rows(named=True)}
    biggest=0.0
    checks=0
    for method in METHODS:
        count,scale=choices[method,False,inputs.months[sessions[0]]]
        for user,required_excess in enumerate(EXCESS):
            positions=100000.0*inputs.seed[sessions[0]].copy()
            cash=0.0
            spread=SPREAD[USER_RISK[user]]
            for day,session in enumerate(sessions):
                book=scalar_select(method,predictions[day],inputs.beta[session],inputs.ok[session],
                                   scale*max(0.0,inputs.index_hat[session]+spread),False,count)
                weights=np.zeros(len(inputs.names))
                for index,weight in book.items():
                    weights[index]=weight
                previous=cash+sum(positions)
                before=positions*np.nan_to_num(inputs.gap[session])
                available=cash+sum(before)
                after=available*weights
                new_cash=available-sum(after)
                turnover=(sum(abs(after-before))+abs(new_cash-cash))/(2*available)
                cash=new_cash
                positions=after*np.nan_to_num(inputs.intraday[session])
                daily_return=(cash+sum(positions))/previous-1
                width=sum(weights*np.nan_to_num(inputs.real[session]))
                risk=width<=max(0,inputs.index_w[session]+spread)+1e-12
                hit=daily_return-inputs.index_r[session]>=required_excess
                row=by_key[method,inputs.dates[session],user+1]
                assert (risk,hit,risk and hit)==(row["risk"],row["return_hit"],row["joint"])
                error=max(abs(daily_return-row["portfolio_return"]),abs(width-row["portfolio_range"]),
                          abs(turnover-row["turnover"]),abs(cash/available-row["cash"]),
                          abs(sum(weights*weights)-row["hhi"]))
                assert error<1e-11
                biggest=max(biggest,error)
                checks+=1
    assert checks==2*50*len(sessions)
    return checks,biggest


def november_rules():
    manifest=readjson(NATIVE/"inputs/research_manifest.json")
    design=readjson(NATIVE/"design.json")
    if len(manifest["prefix"])!=20 or set(manifest["verified_native"])!=set(design["frozen_trigger_dates"]):
        raise SystemExit(f"Waiting for all November research dates: {len(manifest['verified_native'])}/11 verified.")
    panel=NATIVE/"inputs/research.csv"
    assert sha(panel)==manifest["signal_sha256"]
    assert manifest["known_nontrigger"]==9 and manifest["expected"]==11
    dates=manifest["prefix"]
    frame=pl.read_csv(panel)
    assert frame.select("target_session","symbol").n_unique()==frame.height==2000
    assert sorted(frame["target_session"].unique())==dates
    assert not frame.filter(~pl.col("target_session").is_in(list(manifest["verified_native"]))).filter(
        pl.col("predicted_range")!=pl.col("baseline_range")).height
    x=Inputs()
    market_key=str(Path("research/rosina_main_study/low_range/market.parquet"))
    at=np.flatnonzero(x.months==MONTH)
    assert list(x.dates[at])==dates
    wide=frame.pivot(on="symbol",index="target_session",values="predicted_range").sort("target_session")
    assert set(wide.columns)=={"target_session",*x.names}
    pred=wide.select(x.names).to_numpy()
    assert pred.shape==(20,100) and np.isfinite(pred).all() and pred.min()>0
    x.earnings[at]=np.isin(x.dates[at],list(manifest["verified_native"]))
    starts,seed=month_starts(x,at)
    assert len(starts)==1
    starting_basket=[x.names[j] for j in np.flatnonzero(seed[0])]
    frozen=pl.read_csv(E2/"frozen_parameters.csv").filter((pl.col("month")==MONTH)&(pl.col("protocol")==PROTOCOL))
    choices={}
    registered=readjson(HERE/"design.json")
    for row in frozen.iter_rows(named=True):
        key=row["method"]
        assert row["train_last"]==registered["tuning_cutoff"]
        assert (row["k"],row["kappa"])==tuple(registered["november_parameters"][key][f] for f in ("k","kappa"))
        choices[key,False,MONTH]=(row["k"],row["kappa"])
    assert len(choices)==2
    panels=[]
    for method in (*METHODS,"low120_pair"):
        w=make_weights(x,at,method,pred,False,choices)
        measures=score_weights(x,at,w,False,0,starts,seed)
        panels.append(account_frame(x,at,method,"none" if method=="low120_pair" else "B",
                                    PROTOCOL,pred,w,measures))
    controls=pl.concat(panels)
    scalar_rows,scalar_error=verify_rule_accounts(x,at,pred,choices,controls)
    return controls,dict(forecast_sha256=sha(panel),
                      parameter_sha256=sha(E2/"frozen_parameters.csv"),november_verified_research_dates=11,
                      independently_replayed_allocator_decisions=scalar_rows,
                      scalar_maximum_error=scalar_error,price_sha256=x.hashes[market_key],
                      starting_basket=starting_basket,
                      starting_aliases=[f"company_{index+1:04d}" for index in np.flatnonzero(seed[0])],
                      dates=dates)


def november(controls,rule_audit):
    check_path=NATIVE/"verification.json"
    if not check_path.is_file():
        raise SystemExit("Waiting for the verified 20-day native B portfolio and 1,000 account-days.")
    audit=readjson(check_path)
    manager=NATIVE/"profile_pairs.parquet"
    assert rule_audit["forecast_sha256"]==audit["forecast_sha256"]
    assert rule_audit["price_sha256"]==audit["independent_prices_sha256"]
    assert audit["comparator_account_days_sha256"]==sha(E2/"account_days.parquet")
    assert set(rule_audit["starting_aliases"])==set(audit["starting_basket"])
    assert sha(manager)==audit["pairs_sha256"] and audit["account_days"]==1000
    assert audit["dates"]==20 and audit["actual_research_dates"]==11
    assert audit["independent_return_and_hit_replays"]==2000
    pairs=pl.read_parquet(manager)
    assert pairs["protocol"].unique().to_list()==[PROTOCOL]
    return strategies(controls,pairs),dict(**rule_audit,manager_pairs_sha256=sha(manager))


def scored(data,scope):
    means=(data.group_by("method","date").agg(pl.col(*FIELDS).mean()).sort("method","date")
           .with_columns(pl.col("date").str.slice(0,7).alias("month")))
    contrasts=[]; monthly=[]
    for treat,base in PAIRS:
        left=means.filter(pl.col("method")==treat)
        right=means.filter(pl.col("method")==base)
        assert left["date"].to_list()==right["date"].to_list()
        delta=left.select(*FIELDS).to_numpy()-right.select(*FIELDS).to_numpy()
        dates=len(delta)
        rng=np.random.default_rng(329)
        boot=np.zeros((10000,len(FIELDS)))
        month_mean=[]
        for month in sorted(left["month"].unique()):
            vals=delta[np.array(left["month"].to_list())==month]
            sims=rng.integers(len(vals),size=(10000,len(vals)))
            boot+=vals[sims].sum(1)
            month_mean.append(vals.mean(0))
            monthly.append(dict(scope=scope,method=treat,reference=base,month=month,dates=len(vals),
                                **{name+"_pp":float(v*100) for name,v in zip(FIELDS,vals.mean(0),strict=True)}))
        m=np.array(month_mean)
        for i,metric in enumerate(FIELDS):
            low,high=np.quantile(100*boot[:,i]/dates,[.025,.975])
            contrasts.append(dict(scope=scope,method=treat,reference=base,metric=metric,dates=dates,
                                  accounts=dates*50,delta_pp=float(100*delta[:,i].mean()),lo_pp=low,hi_pp=high,
                                  equal_month_delta_pp=float(100*m[:,i].mean()),
                                  positive_months=int((m[:,i]>1e-12).sum()),tied_months=int((abs(m[:,i])<=1e-12).sum()),
                                  negative_months=int((m[:,i]<-1e-12).sum())))
    return pl.DataFrame(contrasts),pl.DataFrame(monthly),means


def verify_prior(prior):
    contrasts,_,_=scored(prior,"prior_six")
    ref=pl.read_csv(E2/"paired_vs_manager.csv").filter(
        (pl.col("scope")=="six_paired")&(pl.col("protocol")==PROTOCOL)&pl.col("method").is_in(METHODS)
        &(pl.col("signal")=="B"))
    both=contrasts.filter(pl.col("reference")=="Rosina_B").join(
        ref,left_on=["method","metric"],right_on=["method","outcome"],validate="1:1")
    assert len(both)==8
    for a,b in [("delta_pp","delta_vs_native_B"),("lo_pp","lo"),("hi_pp","hi")]:
        np.testing.assert_allclose(both[a],100*both[b],rtol=0,atol=1e-9)
    return len(both)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-prior",action="store_true",help="Check the six published months without creating outputs")
    parser.add_argument("--rules-only",action="store_true",help="Publish only complete November rule portfolios")
    args=parser.parse_args()
    if not args.verify_prior:
        controls,rule_audit=november_rules()
        controls.write_parquet(HERE/"november_rules.parquet")
        (HERE/"rules_verification.json").write_text(json.dumps(rule_audit,indent=2)+"\n",encoding="utf8")
        if args.rules_only:
            print("Verified",len(controls),"November rule account-days.")
            return
        current,audit=november(controls,rule_audit)
    prior=historical()
    count=verify_prior(prior)
    if args.verify_prior:
        print("Reproduced",count,"former point estimates and confidence intervals.");return
    current.write_parquet(HERE/"november_accounts.parquet")
    all_rows=pl.concat([prior,current])
    assert all_rows["date"].n_unique()==149
    results=[scored(current,"november"),scored(all_rows,"seven_selected")]
    for i,path in enumerate(["paired_contrasts.csv","monthly_deltas.csv","daily_means.csv"]):
        parts=[v[i] for v in results]
        if i==2: parts=[parts[1]]
        pl.concat(parts).write_csv(HERE/path)
    absolute=[]
    for scope,(_,_,days) in zip(("november","seven_selected"),results,strict=True):
        averages=days.group_by("method").agg(pl.len().alias("dates"),pl.col(*FIELDS).mean())
        absolute.append(averages.with_columns(pl.lit(scope).alias("scope")))
    pl.concat(absolute).select("scope","method","dates",*FIELDS).sort("scope","method").write_csv(
        HERE/"absolute_rates.csv")
    audit.update(scope=PROTOCOL,november_unique_account_days=1000,seven_unique_account_days=7450,
                 six_month_estimates_reproduced=count,shared_signal=True,
                 original_six_pairs_sha256=sha(PRIOR/"profile_pairs.parquet"))
    (HERE/"verification.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print("Verified all 20 November and 149 seven-month paired market days.")


if __name__=="__main__":
    main()
