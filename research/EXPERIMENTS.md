# Reproducing the portfolio experiments

The experiments ask whether a premarket forecast of a stock's intraday range helps the portfolio manager meet a simulated user's return target and risk cap on the same day. Arm A sees the portfolio and historical prices. Arm B also sees the forecast. The deterministic reference buys the two stocks with the lowest mean high–low range over the preceding 120 sessions. Return standard deviation is tested as a separate rule.

| Research question | Code and inputs |
| --- | --- |
| How do the original Rosina manager, same-start ablations and the 120-session rule compare across months? | [Rosina replay guide](rosina_main_study/RUNNING.md) |
| How do the October manager models respond to the same signal? What do signal ablations, forecast baselines and portfolio diagnostics explain (E1–E6)? | [Model-panel guide](model_panel_october/RUNNING.md) |
| What changes with the filing researcher, the manager's decision process and the November evaluation (E7–E10)? | [Model-panel guide](model_panel_october/RUNNING.md) |
| How do I reconstruct the helper code used by the historical runners? | [Runtime setup](experiment_support/README.md) |

## Reproduce four figures from the checkout

Run these commands from the repository root with Python 3.12+ and `uv`. The six CSVs listed below contain published results aggregated by group or date. Figure generation uses no credentials or model calls. The signal plot also recomputes all 15 displayed estimates and their bootstrap intervals from the daily rows.

```sh
uv run --with matplotlib python research/overleaf_signal_figure.py
uv run --with matplotlib python research/overleaf_allocator_figure.py
uv run --with matplotlib python research/overleaf_transfer_figure.py
uv run --with matplotlib python research/model_panel_october/month_figure.py
```

| Figure | Inputs under `research/model_panel_october/` | Output |
| --- | --- | --- |
| Signal ablations | `e3/by_day.csv`, `e3/contrasts.csv` | `research/overleaf_update/figures/signal_ablation.pdf` |
| Allocator versus Luna under two cash and fee protocols | `e2/paired_vs_manager.csv` | `research/overleaf_update/figures/allocator_protocols.pdf` |
| October and November Luna A/B contrasts | `e1/contrasts.csv`, `e10/native/history/summary.csv` | `research/overleaf_update/figures/luna_transfer.pdf` |
| Monthly joint-hit differences versus the 120-day rule | `month_pairs.csv` | `research/model_panel_october/monthly_comparisons.png` |

The monthly figure has two panels. The allocator has 35 complete months. Rosina has seven matched months with discretionary cash and zero fees, and six with 20% cash and a five-basis-point fee. Each point uses dates observed for both strategies in that comparison.

## Replay and verification

The stage guides identify the frozen market inputs, orders and ledgers needed for each historical replay. These live in the team's local experiment archive under `research/trace_archive/packages/`. Restore the inputs for the chosen experiment into their original relative paths. The runnable figures above use only the six aggregate files in Git.

```sh
uv run --extra dev pytest research/model_panel_october/test_offline.py
```

The test exercises the allocation rules, paired inference and forecast scoring with synthetic inputs. For an account-level check of the appendix estimates, restore the E2 and E3 account tables as described in the model-panel guide and run `python research/overleaf_evidence_check.py` in the project environment. Launching a fresh live model trial is a separate operation that requires provider credentials and incurs charges.
