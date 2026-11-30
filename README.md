# Financial Strategy: range-aware daily rebalancing with LLM agents

## In one paragraph

Each simulated user holds a small stock portfolio and states two goals for every trading
day, both relative to the S&P 500: a return target and a cap on the portfolio's intraday
swing (its range). Cautious users accept a return below the index in exchange for a
range below the index's. Aggressive users ask to beat the index and allow a wider range. Every morning, before the
market opens, the system forecasts how wide each S&P 100 stock will swing that day. A
portfolio LLM then reads one user's goals, holdings and those forecasts and picks new
weights, which fill during the session at its typical price, (open + high + low + close) / 4.
After the close, code checks whether both goals were met.
The project asks one main question and tracks one intermediate one:

- **Main (final output): did each user get the return and risk they asked for?** Did
  the portfolio beat the S&P 500 by the user's target, did its range stay under the
  user's cap, and how far from each goal did it land? The report compares the portfolio
  model with the range forecast (B) against the same model without it (A).
- **Intermediate: how accurate was the range forecast?** This is reported as the
  accuracy of a middle step. It matters only because it feeds the portfolio decision.

"Range" always means `(high − low) / low` for one regular session. A value of 0.04 means
the high was about 4% above the low. It measures how wide the day was, not whether the
price went up.

## From the user, back to the user

```mermaid
flowchart TD
    U["1. THE USER ASKS<br/>'Beat the S&P 500 by X% tomorrow,<br/>and keep my portfolio's range under the S&P 500's range + Y%.'<br/>Starting from my shares and cash."]

    U --> R["2. HOW DO WE CONTROL THIS USER'S RISK?<br/>The range cap is about tomorrow,<br/>so we need tomorrow's range for every stock we might hold."]

    R --> F

    subgraph F["3. PREDICT TOMORROW'S RANGE (once per day, shared by all users)"]
        direction TB
        L1["mean20<br/>each stock's average range over the last 20 sessions"]
        L2["earnings multiplier<br/>x2.17 if results came out before the open<br/>x1.86 if after the previous close"]
        subgraph AG["4 research subagents (one pass per company)"]
            direction TB
            P2["Researcher<br/>reads filings, returns a quoted evidence card"]
            P3["Verifier<br/>rejects cards whose quote or facts don't check out"]
            P4["Sentiment<br/>scores how the card widens or narrows the range"]
            P5["Forecaster<br/>proposes a new range from accepted cards"]
            P2 --> P3 --> P4 --> P5
        end
        L1 --> L2 --> AG
        AG --> OUTF["predicted range and rank for each stock<br/>= starting point x (1 + mean of 3 equal votes)"]
    end

    OUTF -.->|"intermediate output"| ACC["Intermediate accuracy:<br/>forecast vs realized range"]

    OUTF --> D["4. DECIDE FOR THIS USER<br/>Portfolio model weighs the return target against the range cap<br/>at most 5 stocks, 40% each, rest cash<br/>(group B sees the forecast, group A does not)"]
    D --> X["5. TRADE<br/>buys and sells fill during the session<br/>at (open + high + low + close) / 4"]
    X --> G["6. GRADE THIS USER after the close<br/>return target met? by how much?<br/>range cap met? by how much?"]
    G -->|"FINAL OUTPUT goes back to the user<br/>and becomes their memory for the next day"| U
```

The chain starts with the user's question. Controlling the user's risk requires a view of
tomorrow's range, and that is the only reason the forecast and its subagents exist. The
forecast feeds the decision, the decision is graded against the user's two goals, and
that grade is the final output. The forecast's own accuracy is reported only as an
intermediate result.

In code, this is the outer LangGraph in
[user_workflow.py](src/financial_strategy/portfolio/user_workflow.py), with three nodes:
`read_user` → `estimate_range` → `rebalance`. The research subagents run only inside
`estimate_range`. Grading happens at the end of `rebalance`.

### One trading day, in time order

- Previous close: the last prices any model sees.
- 09:00 New York: the research cutoff. Filings up to this moment are visible.
- Before 09:30: the range forecast, then one portfolio decision per user.
- During the session: buys and sells fill at the day's typical price,
  (open + high + low + close) / 4.
- After the close: each user is graded. Shares, cash and results carry to the next day.

Details:

- Price features (such as the 20-day average range) stop at the previous completed
  session. The target day's prices are never shown to any model.
- Evidence (SEC filings, company releases, Fed statements) is visible if it was
  available by 09:00 on the target day. That way, earnings released after the previous
  close or before the open are included, and both kinds move the target day.
- **Trading.** The portfolio model submits target weights, for example 30% AAPL, 25%
  MSFT, the rest cash. Old holdings are sold and new ones bought at each stock's
  `(open + high + low + close) / 4` for that day, a stand-in for spreading orders over the
  session. Fractional shares are allowed and there are no fees. `--fill-price open` fills
  at the open instead.
- **Return.** Closing account value ÷ previous closing account value − 1. This includes
  the old holdings' move up to the fill. The S&P 500's return is also close to close.
- **Risk.** The portfolio's range is Σ weight × (high − low) / low of each holding, with
  cash counting as 0, using the weights at the fill. The user's cap is the S&P 500's
  range that day plus Y%. Because the portfolio is graded on the new weights for the
  whole session, this is an approximation when orders fill gradually, and summing ranges
  slightly overstates the true portfolio range.

## Step 1: the range forecast

The forecast is built in three layers. Each layer's output is saved in the run directory
(`runs/adaptive_<id>/`).

### Layer 1: `mean20`

Each stock's average range over its last 20 sessions. No model, no learned weights.

### Layer 2: earnings multiplier

On the day a company's quarterly results first hit the market, its range is typically
about twice normal. Earnings are detected from SEC 8-K filings that contain **Item 2.02
(Results of Operations)**. If such a filing was accepted after the previous close and by
the 09:00 cutoff, that company's starting forecast becomes:

| Release time (New York) | Day it moves | Starting forecast |
|---|---|---|
| Before the 09:30 open | the same day | `mean20 × 2.17` |
| After the 16:00 close | the next trading day | `mean20 × 1.86` |

The scaled companies are listed in `earnings_adjustments.json`.

**Where 2.17 and 1.86 come from.** `scripts/label_earnings.py` finds every earnings 8-K
for the 100 stocks in the archive and records the session each one moves. For every
release from November 2023 through August 2026 it computes

```
ratio = realized range on the session it moves ÷ mean20 just before that session
```

and takes the median ratio for each release time:

| Release time | Releases (2023-11 to 2026-08) | Median ratio |
|---|---|---|
| Before the open | 577 | **2.17** |
| After the close | 484 | **1.86** |

The cutoff is the end of August because September and October 2026 are the test months.
The multipliers therefore use no information from the period they are tested on. For
comparison, the median ratio is about 1.0 on the session before the release and about
1.2 on the session after it. The median is used rather than the mean because a few huge
moves would pull the mean up, and the median minimizes typical absolute error.

### Layer 3: agent research

A LangGraph research graph reads the archived filings and can revise any stock's
starting forecast, up or down, within ±100%. Every company gets one research pass with
the same open question: look for evidence that affects tomorrow's range. Four subagents
handle it:

| Role | Job |
|---|---|
| **Researcher** | Reads that company's filings with search and read tools. Returns one evidence card: an exact quoted span plus its estimate of the change in range (`range_change`, from −1 to +1). |
| **Verifier** | Checks that the quote really appears in what was read and the facts match. A rejected card cannot move a forecast. |
| **Sentiment** | Scores each accepted card's effect on the range (`range_impact`, from −1 to +1) and its uncertainty. |
| **Forecaster** | Proposes a new range for each stock, citing accepted cards. |

The verifier has no vote; it decides which cards exist. The other three vote a relative
change for each stock that has an accepted card, and the votes count equally:

```
new forecast = starting forecast × (1 + mean of the votes), kept within 0 … 2 × starting forecast
```

| Vote | Relative change |
|---|---|
| Researcher | `range_change` on the card |
| Sentiment | `range_impact × (1 − uncertainty)` |
| Forecaster | proposed range ÷ starting forecast − 1 |

A role with nothing to say about a stock is left out of the mean rather than counted as
zero. Each role is told when layer 2 has already scaled a stock, so it judges only
whether the results are more or less surprising than a typical report, instead of adding
the earnings jump again. Every vote is saved in `forecast_adjustments.jsonl`.

An earlier design had a fifth role, a planner, that wrote research questions with
outcome probabilities and cast its own vote. It never opened the filings, so its vote was
a guess: on the 22 test days it called the direction right 51% of the time, and dropping
its vote made the forecast slightly more accurate. Coverage of every company was already
guaranteed by the harness, so the planner was removed (`use_planner: false`) to save model
calls. If research
fails, the forecast falls back to layer 2.

### Intermediate result: forecast accuracy (September–October 2026, the 22 trading days with earnings)

The test covers every September and October session on which at least one of the 100
stocks had earnings: 5 days in September and 17 in October, 100 stocks per day. The
table gives the mean absolute error of the forecast against the realized range (lower is
better):

| | Stock-days | `mean20` | + earnings multiplier | + agent research |
|---|---|---|---|---|
| Earnings stocks | 77 | 0.0281 | 0.0149 | **0.0146** |
| All other stocks | 2,123 | 0.0076 | 0.0076 | 0.0076 |
| All | 2,200 | 0.0083 | 0.0079 | **0.0079** |

The earnings multiplier cuts the error on earnings stocks by 47%. Agent research on top of
it helps slightly: of the 41 earnings stocks it moved, 25 got better and 16 got worse,
and their average error fell by another 2%. That split is not yet statistically
significant (a sign test gives p ≈ 0.2), so more days are needed. Research costs about
$0.45 per day. Before the 09:00 cutoff and the multiplier existed (cutoff at the previous close),
the agents could not see the earnings that moved the target day and never beat `mean20`.

## Step 2: the portfolio experiment

### Users

- **50 users in two groups.** Both goals are graded every day against the S&P 500. A
  user's return target and range allowance always share a sign:

  | Group | Users | Daily return target vs the S&P 500 | Daily range cap |
  |---|---|---|---|
  | Cautious | 10 = 5 × 2 | −0.4%, −0.2%, −0.1%, −0.05%, −0.02% | index range − 0.4% or − 0.2% |
  | Aggressive | 40 = 8 × 5 | +0.05%, +0.1%, +0.2%, +0.3%, +0.4%, +0.5%, +0.65%, +0.8% | index range + 0.5%, 0.9%, 1.3%, 1.8% or 2.5% |

  A cautious user says "I can trail the market a little, but my portfolio must swing less
  than the market." An aggressive user says "beat the market, and I accept more swing for
  it." Mixed signs are excluded: nobody asks for less return with more risk, and more
  return with less risk is not a fair ask. The cautious allowances are kept small because
  the index's own daily range is only about 1%. The aggressive allowances are about the
  10/25/50/75/90% quantiles of a random five-stock portfolio's range minus the index range.
  Holding cash is allowed; cash earns 0 and has a range of 0.
- **10 starting portfolios.** Each has five S&P 100 stocks, one from each fifth of
  trailing range, with $100,000 split equally. All 50 profiles start from the same shares
  in a given starting portfolio, and their accounts diverge after the first trade.
- **Rules for the model:** at most five stocks, at most 40% in one stock, the rest in
  cash. Only the 100 S&P 100 stocks can be held.

### What is compared

Every account is run in parallel under several strategies, all starting from identical
shares:

| Strategy | What decides | Sees the range forecast? |
|---|---|---|
| **B** `llm_with_range` | portfolio LLM | yes: forecast and rank for each stock |
| **A** `llm_history_only` | the same portfolio LLM | no: price history only |
| `buy_hold` | rule, no model | keeps the starting shares and never trades |

**B − A** is the main result: what the forecast is worth to the portfolio decision.
**B − buy_hold** shows whether daily rebalancing helps the user at all compared with
leaving the starting portfolio alone. Optional strategies can be added with `--arms`:
`cash` (sell everything and stay in cash), `historical_screen` (a trailing-return rule), `llm_baseline_range` (B0, sees plain
`mean20` in the forecast columns) and `llm_history_repeat` (A′, a second independent copy
of A to measure run-to-run noise).

### What the report outputs

The report JSON opens with a `headline` section, in this order:

1. **`user_goals`: the final result**, for each strategy:
   - `joint_hit_rate`: the share of account-days that met **both** goals, beating the
     S&P 500 by at least the target **and** keeping the range under the cap;
   - `return_hit_rate` and `range_hit_rate`: each goal on its own;
   - `mean_return_gap`: excess return minus target, where positive means beaten;
   - `mean_range_gap`: cap minus portfolio range, where positive means room left;
   - `…_shortfall_when_missed`: how far short the account fell on the days it missed.
   - `user_goals_by_group`: the same numbers for cautious and aggressive users separately.
2. **`forecast_vs_no_forecast`**: B − A on matching accounts for each of the above, with
   95% intervals that resample whole trading days. Accounts on the same day share one
   market, so they are not independent.
3. **`intermediate_forecast_accuracy`**: the forecast's error against realized ranges,
   compared with `mean20`.

Every account-day is also stored in full (`strategy_account_days`), with holdings,
trades, cash and both gaps.

## How to run

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), the local archive
`data/2023-11-01_2026-10-30/`, and `OPENROUTER_API_KEY` in an untracked `.env`.

```bash
uv sync --extra dev
uv run pytest
```

Label earnings dates. This makes no model calls and writes
`data/2023-11-01_2026-10-30/company/earnings_events.json`. It prints the before, on and
after ratios above:

```bash
uv run python scripts/label_earnings.py
```

Run the portfolio experiment. The default is 3 trading days; this example runs September
and October 2026:

```bash
uv run python scripts/run_llm_portfolio_rebalance.py --days 43 --end-session 2026-10-30 --output runs/llm_portfolio_sep_oct.json
```

Useful flags:

- `--arms` chooses strategies.
- `--agent-research earnings` (default) runs agent research only on sessions with an
  earnings 8-K visible by the cutoff. On other sessions the forecast is the history
  baseline with no model calls. Pass `all` to research every session.
- `--workers` sets concurrent portfolio-model conversations (default 8).
- Each day writes `<output>.checkpoint.pkl`. Rerunning the same command resumes from it.
- A completed research run with an identical config is reused; `--no-reuse-research`
  forces a fresh one.

Score saved research forecasts against realized ranges, with no model calls:

```bash
uv run python scripts/score_saved_forecasts.py --start 2026-10-01 --end 2026-10-30
```

Model, prices, concurrency, the ±100% bound and the earnings multipliers are set in
`configs/adaptive_range_100_compact_live.yaml`. Detailed parameters are in
[portfolio_rebalance_workflow.md](docs/portfolio_rebalance_workflow.md) and
[adaptive-range-v1.md](docs/adaptive-range-v1.md).

## Data

- **Stocks:** the S&P 100 as of 2026-09-21 (`universe/sp100_symbols.json`); Alphabet
  appears once, as `GOOGL`.
- **Prices:** daily bars, November 2023 to October 2026.
- **Company evidence:** about 15,000 SEC filings (8-K, 10-Q, 10-K) and company releases.
  The EDGAR feed truncates very large filers, so some bank histories start only in 2026.
- **Macro evidence:** 25 FOMC statements (rebuild with `scripts/backfill_fomc_statements.py`).

## Repository layout

```text
src/financial_strategy/   gateway, research agents, earnings detection, portfolio simulation, scoring
configs/                  research and model configuration
scripts/                  experiment entry points and data maintenance
tests/                    unit tests and a self-contained integration fixture
docs/                     detailed workflow documentation
reports/                  project report and bibliography
```

## Reproducibility and safety

- `.env`, `data/`, `runs/` and `cache/` are git-ignored and stay local.
- No model sees evidence published after the cutoff or prices from the target day.
  Realized highs and lows are opened only after a forecast is published and hash-checked.
- Every accepted research claim is tied to a quoted source span and a verification decision.
- This is a research prototype. It does not place trades, and no output is investment advice.
