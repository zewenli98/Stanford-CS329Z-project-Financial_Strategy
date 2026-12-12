# Financial Strategy · Rebalancing S&P 100 portfolios for individual investors

[中文版](readme.zhongwen.md)

**Does giving the same portfolio model a premarket forecast of each stock’s intraday range help more users meet both their return target and their risk limit?** The experiment gives each user two copies of the same starting account and runs them over the same historical trading days. Arm A rebalances using the user’s goals, holdings, cash, account history, and historical market data. Arm B also sees the forecast range and rank for each S&P 100 stock. Each account carries its own positions forward. The primary result is the difference between B and A in the percentage of account-days that meet both goals.

## The workflow from one user’s account

```mermaid
flowchart TD
    U["User sets a daily return target and range cap relative to the S&P 500"]
    U --> Q["Which portfolio could meet both goals?"]
    Q --> K["Estimate each stock’s range for the target session"]
    K --> F["Start with the 20-day mean range and apply the earnings multiplier when eligible"]
    F --> E{"Eligible earnings release before the cutoff?"}
    E -->|No| S["Publish forecast ranges and ranks for the full universe"]
    E -->|Yes| R1["Researcher records reported facts and evidence of an earnings surprise separately"]
    R1 --> R2["Verifier checks each quote and marks unsupported surprise labels as unknown"]
    R2 --> R3["Sentiment agent distinguishes quoted evidence of a surprise from inference"]
    R3 --> R4["Forecast agent proposes revisions. Average available role estimates with equal weights. The verifier checks evidence only."]
    R4 --> S
    U --> A["Arm A uses goals, account state, and market history"]
    U --> B["Arm B uses the same inputs plus forecast ranges and ranks"]
    S -->|Additional input| B
    U --> BH["buy_hold control keeps the initial shares throughout"]
    A --> W["The portfolio model submits target weights separately for each arm"]
    B --> W
    W --> T["Simulate fills at the average of open, high, low, and close with zero fees"]
    BH --> G
    T --> G["After the close, score each goal and measure the gap"]
    G --> M["Compare B and A on joint hit rate, resampling by trading day"]
    T --> H["Carry each account’s holdings, cash, and memory into the next session"]
    W -.->|Report only| C["Score holding, rebalancing halfway, and following the model at the same prices"]
    C -.-> I["Identify the largest stock-level range revision contribution and any crossing of the user’s cap"]
    S -.-> I
    T -.->|Report only| X["Recalculate return and joint hits with fees of 0, 5, or 10 basis points on traded value"]
    C -.-> X
```

### User goals and starting accounts

Research and trading use a frozen **S&P 100** stock universe. The **S&P 500 index** is the benchmark for both goals. Users specify how far above or below the index their return target and range cap should be. For example, suppose a user wants to beat the index return by 0.2 percentage points and allows a range 0.9 points wider than the index. On a day when the index returns 0.3% with a 1.0% range, the portfolio must return at least **0.5%** with a range of at most **1.9%** to meet both goals. Before the open, the model knows the user’s offsets. Scoring uses the actual index values after the close.

| Default setting | What it means for the user |
|---|---|
| 10 starting portfolios | Group stocks into five bands by historical range over the preceding 60 sessions and pick one stock from each band. Each portfolio starts with $100,000 split equally across the five stocks ($20,000 each). Fractional shares are allowed. |
| 50 user profiles per starting portfolio | Ten conservative and 40 aggressive profiles begin with identical shares and cash within each starting portfolio. Their accounts then follow their own goals. |
| 10 users per model batch | Each arm processes five batches per starting portfolio per day. Batching groups requests. Each user keeps separate holdings and memory. |
| 3 trading days, arms A and B, plus buy_hold | The default run produces 1,500 paired account-days. A and B each make 1,500 user decisions across 300 portfolio-model batches in total. A batch can include several tool calls. The buy_hold control keeps the initial shares throughout and uses no model calls. |
| Up to 5 stocks and a 40% target weight per stock | Both arms may select any stock with eligible market data in the shared universe and hold the balance in cash. Rank 1 denotes the widest forecast range. Stocks at any rank are eligible for purchase. |

### What the model knows and when

1. **Read the account before the open.** Load holdings, net asset value (NAV), and cash as of the previous close, together with previously scored account history. Price features use completed sessions through that close.
2. **Prepare one forecast for the day.** The research cutoff is 30 minutes before the target session opens (09:00 New York time on a regular trading day). Each stock starts with its mean range over the previous 20 sessions. A qualifying earnings release before the open or after the previous close adjusts that baseline. By default, research agents run on sessions with qualifying releases. Other sessions use the baseline forecast.
3. **Rebalance each account.** The same portfolio model submits target weights separately for A and B. B can consult forecast ranges and full-universe ranks. Stock-level explanations are available separately for researchers.
4. **Simulate execution.** The default backtest fills each stock at `(open + high + low + close) / 4` for the target day. The model sets its target weights before the open. Use `--fill-price open` for fills at the opening price. Both arms follow the same rules, allow cash and fractional shares, and pay zero fees in the main simulation. A separate calculation measures sensitivity to costs of 0, 5, and 10 basis points.
5. **Score after the close and carry the account forward.** Daily return is closing NAV divided by previous closing NAV, minus one. This includes gains or losses on the existing holdings up to execution. The portfolio range is a daily-bar approximation calculated by weighting each stock’s `(high − low) / low` by its weight at execution. Cash contributes zero. Each arm carries its resulting shares, cash, and account record into the next day.

## How much rebalancing helps a user meet both goals?

After each A or B account submits its weights, the experiment compares three choices from that account’s own pre-trade position. **Hold** keeps the current shares and cash. **Half rebalance** takes the midpoint between the previous closing weights and the model’s executable target weights, including cash. For example, if a stock starts at 30% and the model proposes 10%, the halfway target is 20%. **Model proposal** uses the actual simulated fill from that arm. Only the executed account carries forward.

Before the open, the comparison uses the information available to each arm to estimate return, headroom under the range cap, and turnover. After the close, all three plans are scored using the same fill prices and market outcomes. The terminal prints each plan’s joint, return, and range hit rates by arm, along with the number of comparable account-days. When the model replaces stocks, the halfway portfolio can exceed the five-stock limit. Its hypothetical result remains available. The three-way table includes account-days when all three plans satisfy the constraints and can be scored. A separate model-minus-hold comparison includes every account-day where those two endpoints can be scored, including stock replacement days. [Plan definitions and report fields](docs/portfolio_rebalance_workflow.md#三种调仓方案的旁路比较)

Each plan records `range_revision_impact`. Holding its weights and premarket risk cap fixed, the calculation compares the **earnings-adjusted baseline before agent research** with the **final published range forecast**. Each stock contributes `weight × (final range − baseline range)`. For example, revising a 20%-weight stock’s range from 4.23% to 4.40% raises the portfolio’s estimated range by **0.034 percentage points**. The report identifies the largest absolute contributors (including ties), their signed contributions, and whether the portfolio crosses the cap in either direction. It also checks whether reverting just one stock’s revision changes the portfolio’s status.

The report repeats the comparison with the same weights against the cap actually used to score the user after the close (`realized_cap_transition`). For each plan, the summary lists the stocks that most often contributed the largest revision, both overall and when the status changed. Arm A’s proposal is already submitted when this diagnostic uses the research forecast. Both arms’ actual hit rates use realized market data.

## How sensitive are the results to trading costs?

The main accounts trade with zero fees. Each account-day also records `traded_dollars`, the sum of equity purchases and sales at fill prices, excluding cash movements. At 0, 5, and 10 basis points, `cost_sensitivity` deducts `traded_dollars × fee rate` and recalculates daily return, return hits, and joint hits. The range calculation uses the same holdings at each fee rate. The report gives each arm’s hit rates, the paired B-minus-A difference, and the joint hit rates for the hold, half-rebalance, and model plans at each fee level. This checks whether greater turnover could erase an advantage for B at 5–10 basis points. Fee-adjusted outcomes appear only in this comparison. The main results and the following day’s accounts use zero fees.

## How to inspect a stock’s forecast

New research runs write a per-stock record to `event_context.json`. Three fields explain the numbers B sees.

| Field | What to look for |
|---|---|
| `market_baseline` | The stock’s historical range, any earnings adjustment to its baseline, and its rank before agent research. |
| `event_context` | The verified evidence cards cited by the final forecast, their source quotes and availability times, the researcher’s observations, and the sentiment agent’s assessment of range impact and uncertainty. |
| `ranking_impact` | Changes in the published range and rank, and the revisions proposed by individual roles. |

**The researcher records reported facts and evidence of an earnings surprise separately.** In an earnings card’s `earnings_fields`, `reported_changes` holds disclosed figures and year-over-year or quarter-over-quarter changes. The `guidance` field records changes to the company’s own outlook. The `vs_expectations` field records whether a metric came in above, in line with, or below consensus or analyst estimates. Each field requires a verbatim quote from verified source text. The verifier rejects the card if the quote cannot be found. If the quote exists but does not support the label, the verifier downgrades `vs_expectations` to `unknown` or guidance to `not_stated` and logs the change in `downgrades`. The sentiment agent labels `surprise_evidence` as `quote_backed` only when the verified comparison supports a surprise. Otherwise the code changes that label to `inferred`.

The same research directory contains `earnings_evidence.json`. Its `verified_fields` hold the researcher’s fields after verification. An independent rules-based scan provides a cross-check. Look up `quote_backed_fields` by stock and card ID to find reported figures, year-over-year changes, guidance, and comparisons with market expectations. Each entry includes the exact quote, its location, source, and availability time. A label of above, in line with, or below expectations requires an eligible quote that explicitly compares the same metric with market expectations. Growth from a year earlier, an increase in company guidance, or a model’s inference alone leaves the surprise unverified. When the scan cannot verify the comparison from a supported wording, it records `unknown`. Original card observations and research inferences have separate fields.

The researcher extracts the source text, the verifier checks the evidence, the sentiment agent assesses whether the evidence points to a wider or narrower range, and the forecast agent proposes a revision. The code gives equal weight to the role estimates available for aggregation. The verifier determines which evidence is admissible. A stock’s rank can move when other stocks’ forecasts change, even if its own forecast stays the same. [Research configuration, voting rules, and historical forecasting experiments](docs/adaptive-range-v1.md)

## Run the experiment and read the results

For the manager and forecast ablations, cross-month comparisons with the 120-day two-stock rule, and commands to reproduce the paper figures, see the [experiment guide](research/EXPERIMENTS.md).

Run these commands from the project root. The experiment requires Python 3.12+, `uv`, the local market and evidence archive at `data/2023-11-01_2026-10-30/`, and an `OPENROUTER_API_KEY` in the environment or the project’s `.env` file. Generate the earnings event index when preparing the archive for the first time.

```bash
uv sync --extra dev
uv run python scripts/label_earnings.py
uv run python scripts/run_llm_portfolio_rebalance.py
```

Running the experiment calls the models. To inspect the paired results from an existing report offline, run the following command.

```bash
uv run python scripts/run_portfolio_benchmark.py --report runs/llm_portfolio_next_open.json
```

The default filename `runs/llm_portfolio_next_open.json` is retained for compatibility. Check the report’s `execution` field for the fill rule actually used. Start with **Paired B-A** on the **Both goals** row. A positive value is the number of percentage points by which B’s joint hit rate exceeded A’s during the evaluation window. Then check the separate return and range hit rates to see which goal accounts for the difference. Accounts trading on the same day share market conditions, so the report resamples whole trading days to compute the interval.

The terminal also prints procedure accuracy after the hit rates, including when reading a report offline. Portfolio checks appear in `procedure.benchmarks` and research checks in `research_procedure.benchmarks`. Each score divides successful checks by the number performed. Examples include whether tool arguments matched their specification, whether a role opened the assigned file, and whether fills and scores followed their formulas. A step with no applicable checks shows `n/a`. The research section shows `(none)` when research did not run. These scores measure how faithfully the procedure was executed. Return and range forecast performance are evaluated separately.

For all account parameters, optional controls, report fields, and reproduction commands, see the [daily rebalancing workflow](docs/portfolio_rebalance_workflow.md).
