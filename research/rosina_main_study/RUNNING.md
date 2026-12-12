# Replaying the Rosina experiments

These scripts evaluate Rosina at commit `68868a0162d1232eb308f88293703710d97059a7`. Run the commands below from the repository root in the project Python environment. The comparison uses the existing 50 simulated profiles. A stock's *range* is its daily high minus low, divided by low. The 120-day two-stock rule ranks stocks by the trailing mean of that range. The close-to-close return standard deviation is a separate sensitivity arm.

## Replay the price-only experiment

The frozen inputs are four files under `research/rosina_main_study/low_range/` in the team's `previous_study.zip` archive. Extract `input_manifest.json`, `market.parquet`, `archive_reference.csv` and `archive_net_reference.csv` into the same directory. You can also regenerate them with `low_range/freeze_market.py <historical-project-directory>` if you have the original market archives and reference runs.

```sh
python research/rosina_main_study/low_range/run.py --help
python research/rosina_main_study/low_range/run.py --input-dir research/rosina_main_study/low_range --output-dir runs/rosina-low-range-replay
```

The replay checks the input hashes and scores 11 allocation rules with two fill prices and three fees over 35 complete months and a partial final month. It writes orders, daily and monthly scores, a paired comparison and a parity audit. For the reference rule, `validation.json` should show zero stock-set mismatches across 233 sessions and 128 fill/session comparisons at five basis points. These are price-only results. The manager comparison below covers the six months with matching manager runs.

## Replay the manager and earnings studies

For these commands, restore the data members of `previous_study.zip` at their original repository-relative paths. When extracting, keep the Python files from your checkout. Most commands below write derived scores alongside their frozen inputs, so work on a copy of the archived data. The archive is held separately from Git.

| Question | Command under `research/rosina_main_study/` | Additional inputs or output |
| --- | --- | --- |
| Does the manager beat the two-stock rule with 20% cash in each arm? | `python research/rosina_main_study/paired_months.py` | Reads `paired_months/frozen_2026.parquet` and `sources.json`, three 2025 `rosina_B.parquet` files and the low-range market and daily panels. Outputs six matched months, the pooled comparison and leave-one-month-out results. |
| How does allowing the manager to choose cash affect the comparison? | `python research/rosina_main_study/native/score.py` | Reads `native/profile_pairs.parquet`, `native/free_orders.parquet` and their hash record in `native/source_audit.json`. Use `native/replay_orders.py` with the frozen low-range data to vary execution price and fees. |
| How much does showing the signal change a decision with the starting portfolio held fixed? | `python research/rosina_main_study/crossover/audit.py --full` | Recomputes scores from frozen orders, designs and account-day exports in `crossover/full/` plus `attribution/stock_days.csv.gz`. Include the `full/history20/` inputs to evaluate the 20-day history arm. |
| How much of the change comes from forecasts versus portfolio weights? | `python research/rosina_main_study/attribution/run.py` | Verifies three compressed CSV inputs against `attribution/inputs.json` and scores the aligned forecasts and orders. Requires pandas. |
| Do earnings revisions improve the forecast on additional earnings dates? | `python research/rosina_main_study/funnel/audit.py` | Reads study inputs, the historical optimization and market archive at `tmp/rosina-optimization/`, and the published midpoint report at `results/first30_2026-11-06/adaptive/report.json`. Writes stock-day forecasts, paired errors and the evidence audit. |

`plot_results.py`, `native/plot.py` and `low_range/plot_months.py` use Matplotlib and the scoring outputs at their original paths. To use `low_range/plot_months.py`, run the price-only replay with its default output directory or restore `low_range/monthly.csv`.

## Historical model runs

`june_2025/experiment.py`, `december_2025/experiment.py` and `october_2025/run_month.py` prepare the fixed-cash monthly trials. `native/run_native.py` runs the manager with discretionary cash. `crossover/run.py` and `crossover/all_profiles.py` run the same-starting-state ablations. Inspect the applicable CLI with `--help` for month, arm and stage choices.

For the historical runners, first run `python research/experiment_support/prepare_runtime.py` to prepare the helper code, then restore the historical market inputs, forecast panels and run data at the paths expected under `tmp/rosina-optimization/`. The saved experiments use Git history for the pinned Rosina code. Some recovery and trace-audit commands also read the original request ledgers. Preserve the existing directory structure when restoring those inputs. Preparing new model orders with `--live` requires an OpenRouter key and incurs provider charges. All replay commands above use saved data and run offline.
