# Reproducing the manager and signal experiments

All commands below start in the repository root with the project’s Python 3.12+ environment active. The experiment numbers follow the study design. Arm A gives the manager market history. Arm B also supplies the frozen premarket range forecast. Both arms use the same market sessions and user goals.

## Try the estimators on a fresh checkout

```sh
python -m pytest -q research/model_panel_october/test_offline.py
```

The tests use synthetic prices and goal-hit differences to compare the vectorized and scalar allocators, check the paired percentage-point interval and multiple-comparison correction, and score a perfect range forecast. They require the project dependencies and pytest. They use no archive, credentials or network.

## Replay saved experiments

The team's local archive stores the frozen inputs separately from this repository. Each ZIP in `research/trace_archive/packages/` uses paths relative to the repository root. Its companion `SHA256SUMS` lists the digest of each ZIP. Restore the inputs in a disposable checkout, preserving their paths and bytes. Keep the checkout's source files when extracting archives that also contain historical copies of the scripts. Replays write generated tables beside their inputs.

For a small end-to-end example, extract `research/model_panel_october/e4/forecast_panel.parquet` from `e4.zip`. Score it with the following command.

```sh
python research/model_panel_october/e4/score.py
```

This regenerates `e4/metrics.csv` and `e4/paired_tests.csv`, covering forecast error, stock ranking and paired loss differences. The files with those names inside the ZIP are the reference outputs.

| Experiment | Offline entry point, relative to this directory | Inputs for the replay |
|---|---|---|
| E1 · Six managers, history versus forecasts | `e1/verify_portable.py` replays positions at 0, 5 and 10 bp. `e1/analyze.py` estimates the paired model effects. | E1 accounts, orders, watchlist, usage and audit from `e1.zip`. Verification also needs the frozen low-range market from `previous_study.zip`. Analysis uses E2 account rows for controls. |
| E2 · Forecast-to-portfolio rules | `e2/run.py`, then `e2/validate_fda.py` for an independent scalar replay | Frozen prices, signal panels and training split from the earlier study, market and optimization archives. |
| E3 · Same-state signal and interface ablations | `e3/analyze.py` | Frozen signals, orders and execution inputs in `e3.zip`, plus the reference history-arm accounts in `previous_study.zip`. |
| E4 · Forecast baselines | `e4/score.py` | E4 forecast panel, as above. |
| E5 · Portfolio paths and target shortfalls | `e5/metrics.py`, then `e5/panel_metrics.py e1` and `e5/panel_metrics.py e3` | Archived accounts from E5, E1–E3 and the prior Rosina study. |
| E6 · Anonymization probes | `e6/score.py` | E6 contexts, model cards, answer records and ledger, the E2 monthly table, and earlier market, manager and crossover paths for the timing comparison. |
| E7 · Upstream researcher replacement | `e7/score.py` and `e7/verify.py` | E7 filing-day forecasts and evidence, native reference runs and forecast revisions from the earlier study. |
| E8–E9 · Prompt order and manager architecture | `e89/score.py --from-frozen` | Portable E8–E9 accounts from `e89.zip`. |
| E10 · November transfer and longer comparisons | `e10/native/score_study.py`, `e10/native/history_results.py`, `e10/extended_allocators/run.py` | November market, signal and manager paths from `e10.zip`, E2 parameters and account rows, and earlier paired manager/rule months. |

For the full replay, restore the matching experiment ZIPs along with `previous_study.zip`, `earlier_runs.zip`, `earlier_optimization.zip` and `market_sources.zip`. The earlier inputs use `research/rosina_main_study/`, `runs/`, `tmp/rosina-optimization/research_runs/`, and both market data directories. Some historical entry points also import helpers under `tmp/rosina-optimization/scripts/`. This command prepares those helpers from the repository root.

```sh
python research/experiment_support/prepare_runtime.py
```

The native manager uses Git history to load Rosina’s baseline commit `68868a0162d1232eb308f88293703710d97059a7`. Keep the pinned Git objects available when replaying it. Local Git attributes preserve the original line endings of registered designs and transport code used by SHA-256 checks. Restore archive inputs in binary form. The historical report renderers additionally read the archived Markdown report templates.

## Collecting new model responses

The replay commands above work with saved outputs. For new observations, the collection programs are `e1/run.py` (or its batch launcher), `e3/manager.py`, `e6/probe.py`, `e7/runner.py run` (or its batch launcher), `e89/run.py`, and the live stages of `e10/native/run_study.py`. E1's `smoke` and E7's `run` already send paid requests. Use a separately funded run directory and review the frozen model, provider, pricing, credentials and stage limits before invoking a collector. The historically registered limits and closed ledgers belong to the recorded study.
