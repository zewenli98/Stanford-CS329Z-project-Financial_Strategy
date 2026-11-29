# What this project does

**Research question.** After today's close, how should this one user's shares and cash change, so that tomorrow's portfolio return can beat the S&P 500 by the amount they asked for, and tomorrow's high-low range stays under the cap they can accept?

Tomorrow's range is `(high − low) / low`. A prediction of 0.04 means the high is expected to sit about 4% above the low. It is a width, not a bet that the close goes up or down. The user's cap is a limit on that width, so the decision has to look the width up.

Two [LangGraph](https://langchain-ai.github.io/langgraph/) graphs do the work. The outer graph is one user on one day: `read_user` → `estimate_range` → `rebalance`. The inner graph runs only inside `estimate_range`. It has three nodes, `plan` → `allocate` → `research`, and `research` loops back to `plan` while budget remains. Four subagents live in that inner graph. A fifth role, sentiment, scores each accepted card, and code applies that score to the range.

```mermaid
flowchart TD
    Q["Research question<br/>Change this user's shares and cash<br/>so tomorrow beats the S&P 500 by their return target<br/>and tomorrow's high-low range stays under their cap"]
    IN["USER INPUT<br/>return target versus the S&P 500<br/>range cap versus the S&P 500<br/>shares already held<br/>cash<br/>results of their earlier days"]
    Q --> IN
    IN --> READ

    subgraph OUTER["Outer LangGraph — one user, one day"]
        READ["read_user<br/>Code. No model call.<br/>Holds this user's input."]
        READ -->|"the same account:<br/>targets, shares, cash, memory"| REB
        READ -->|"the cap is about tomorrow's range,<br/>so this node has to estimate it"| BASE

        subgraph INNER["estimate_range — inner LangGraph, the S&P 100, once per day"]
            BASE["plan starts here<br/>Code writes the market baseline:<br/>each stock's average range over the last 20 sessions"]
            BASE -->|"starting predicted range,<br/>one number per stock"| PLAN

            PLAN["SUBAGENT 1 — Planner<br/>role macro_evidence<br/>LangGraph node: plan<br/>Does not open the filing text"]
            PLAN -->|"questions<br/>company id, 2 or 3 outcomes,<br/>a probability for each outcome"| ALLOC

            ALLOC["allocate<br/>Code, not a subagent<br/>LangGraph node: allocate<br/>Pays only for questions that fit the day's dollar budget"]
            ALLOC -->|"one funded question<br/>one assigned company<br/>passages already retrieved"| RES

            RES["SUBAGENT 2 — Researcher<br/>role company_evidence<br/>LangGraph node: research<br/>Tools: search, read, features, timeline, cards"]
            RES -->|"one evidence card<br/>a quote from a filing or release,<br/>plus a guess about tomorrow's range<br/>or an abstention"| VER

            VER["SUBAGENT 3 — Verifier<br/>role verifier<br/>Still inside the research node<br/>The quote must be a span this question already read"]
            VER -->|"accepted card<br/>or a rejected card, which cannot move a forecast"| SEN

            SEN["Sentiment<br/>role sentiment_analysis<br/>Fifth role, not one of the four subagents<br/>Sees only the accepted card. Does not search."]
            SEN -->|"range_impact, from -1 to +1<br/>uncertainty, from 0 to 1"| FOR

            FOR["SUBAGENT 4 — Forecaster<br/>role synthesis<br/>May change a range only by citing that accepted card"]
            FOR -->|"a new predicted range"| APPLY["Code applies the sentiment score<br/>new = range x (1 + 0.20 x impact x (1 - uncertainty))<br/>then keeps it within 20% of the baseline"]
            APPLY -->|"updated ranges"| RANK["Rank every researched stock<br/>Rank 1 = widest predicted range"]
            RANK -->|"budget left and a new question"| PLAN
        end

        RANK -->|"when the loop stops:<br/>rank and predicted range for each researched stock<br/>Rank 1 = widest. The user may hold only these names."| REB

        REB["rebalance<br/>Portfolio model, not one of the four subagents<br/>openai/gpt-5.6-luna, at most 6 tool rounds<br/>Receives the user input plus the ranks<br/>Tools: get_index, screen, get_symbols, submit_portfolios"]
        REB -->|"at most 5 stock weights<br/>weights sum to at most 1<br/>one name at most 40%<br/>the rest is cash"| FILL["Code fills the orders at today's close<br/>fractional shares, no fees"]
        FILL -->|"share counts and cash"| GRADE["Next session, code grades the account<br/>return versus the S&P 500 plus the user's target<br/>range versus the user's cap"]
    end

    GRADE --> OUT["USER OUTPUT<br/>new share counts<br/>cash left<br/>return target: hit or missed<br/>range cap: hit or missed"]
    OUT -->|"that output is the next day's memory"| IN
```

An arrow is the object that moves. The four subagents are the numbered boxes. Sentiment is drawn between the verifier and the forecaster because its score is what the formula multiplies into the range. The portfolio model is outside that graph: it is the `rebalance` node, and it is the only model that sees this user.

| Who | What it is handed | What it hands back |
|---|---|---|
| **1. Planner** `macro_evidence` | The starting ranges for the 100 S&P 100 names, one recent filing lead per company, and the money left | Questions. Each question names a masked company, two or three outcomes, and a probability for each. It does not open the filing. The harness also assigns one research pass to every company in the pool. |
| **2. Researcher** `company_evidence` | One funded question, that company's current range, and the frozen archive. It may read only the assigned company and the shared macro file. | One card: a quote with its character span, and a separate guess about tomorrow's range. Or it abstains. |
| **3. Verifier** `verifier` | That card, and the spans the researcher already read for this question | Accept, or a list of problems. A card that fails once can be repaired once. A rejected card cannot change a forecast. |
| **Sentiment** `sentiment_analysis` | Accepted cards only, including the quote already on the card | `range_impact` from −1 (narrower) to +1 (wider), and uncertainty from 0 to 1. Uncertainty 1 means the score does not move the range. This is not a call on whether the price goes up. |
| **4. Forecaster** `synthesis` | The current ranges of the stocks named on the new cards, those cards, and the sentiment scores | A new range for each stock it can justify with a card. Code then applies `range × (1 + 0.20 × impact × (1 − uncertainty))` and clamps the result to within 20% of the 20-session baseline. |
| **Portfolio model** | This user's input, and the ranks and predicted ranges for the researched pool. Company ids are masked as `company_0001`. It pages that pool with `get_index`, `screen`, and `get_symbols`. A name outside the pool cannot be bought. | At most five weights and a cash weight. If the submission is unusable, the account keeps yesterday's shares that are still inside the pool. |

The default live config asks the Planner to write those questions. Researcher, verifier, sentiment, and forecaster then run on the funded question. The same-day range used for the user's cap is `(high − low) / low`, the same ratio these agents estimate. The user's return is the next close divided by today's close, minus one, and the grading code computes that after the session. It is not one of the five agents' outputs.

The inner graph runs once per decision day. Every user that day reuses the same ranks. Ten users share one portfolio-model call. If the research fails, the published range stays at the 20-session baseline.

## What one experiment run contains

- **Users.** 50 target profiles: 10 daily return spreads times 5 daily range spreads, both measured against the S&P 500.
- **Starting accounts.** 10 seed portfolios. Each seed picks one stock from each quintile of trailing range: five names, $100,000 split equally, fractional shares allowed. All 50 profiles that share a seed start from the same shares. After the first day their accounts diverge.
- **Days.** 3 decision days by default. Each day the 100 S&P 100 names are researched once, and the user may hold only names from that day's forecast. Each seed's 50 users go to the portfolio model in 5 batches of 10. That is 1,500 user-day decisions. The random seed is 329. The daily research budget cap is $80.

The report is `runs/llm_portfolio_rebalance.json`. `watchlist_run_id` points at that day's forecast directory: the full ranking, the predicted ranges, the evidence cards, and the per-step accuracy scores. The script is [run_llm_portfolio_rebalance.py](scripts/run_llm_portfolio_rebalance.py). Parameters and scoring are in [portfolio_rebalance_workflow.md](docs/portfolio_rebalance_workflow.md).

## Run the daily rebalance

From the repository root, with Python 3.12+, `uv`, the local archive `data/2023-11-01_2026-10-30/`, and `OPENROUTER_API_KEY`. The default run calls the live model and researches the S&P 100 names in `universe/sp100_symbols.json`. Alphabet is included once, as `GOOGL`.

```bash
uv sync
uv run python scripts/run_llm_portfolio_rebalance.py
```

Each user's daily holdings, share trades, cash, turnover, and the two target hits are in that JSON file.

## How the range forecast is scored on its own

The user's decision uses the full ranking of the researched pool as a risk reference. The range node is also scored on its own, as a ranking of next-session range. Two research designs are compared with the same frozen market baseline:

- **Prediction A** adds a bounded correction to the baseline's ranking score after a claim has been verified. A learned residual is used only after it passes a chronological check. Until then, the correction is a direct rule on verified non-neutral assessments.
- **Prediction B** is the LangGraph inside the range node: the five roles read the pre-close archive and revise the baseline range directly, then the sentiment score scales that revision inside the 20% band.

NDCG@10, described further down, asks whether the ten widest predicted ranges were actually the ten widest. That metric judges the forecast. It does not limit which stocks a user may hold.

## Run the bundled prototype

Requirements:

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)

Install the project and run the test suite:

```bash
git clone https://github.com/zewenli98/Stanford-CS329Z-project-Financial_Strategy.git
cd Stanford-CS329Z-project-Financial_Strategy
uv sync --extra dev
uv run pytest
```

Run the bundled point-in-time multi-agent prototype. This configuration uses the checked-in
integration fixture and recorded model responses, so it requires no API key:

```bash
uv run financial-strategy screen --config configs/adaptive_range_v1.yaml
```

The command prints a run ID and publishes an immutable run under `runs/`. Inspect:

- `range_predictions.json` for every stock's predicted range, widest first. The user workflow reads this file;
- `watchlist.json` for the ten widest names, used only to score the forecast;
- `research_questions.jsonl` and `research_cards.json` for agent research;
- `rejected_cards.json` for failed verification;
- `tool_traces.jsonl` and `model_calls.jsonl` for the audit trail;
- `manifest.json` and `manifest.json.sha256` for artifact integrity.

Replay the published run without making a live provider call:

```bash
uv run financial-strategy replay RUN_ID
```

Replace `RUN_ID` with the identifier printed by the screening command.

## One-day live demo on Windows

Run both prediction heads with fresh OpenRouter model calls for one session from the
frozen historical archive. First run `uv sync --extra dev` and restore the local archive
listed below under **Run the 100-stock research experiment**; the full demo dataset is not
bundled with GitHub. Run these commands from the repository root:

```powershell
.\scripts\run_live_demo.ps1 -DryRun
.\scripts\run_live_demo.ps1
.\scripts\run_live_demo.ps1 -Date 2026-08-27 -RequireDifferences
.\scripts\run_live_demo.ps1 -Head A -Date 2026-08-27
.\scripts\run_live_demo.ps1 -Head B -Date 2026-08-27
```

If Windows blocks direct script execution, use this form for a fresh live run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_live_demo.ps1" -RequireDifferences
```

Append `-Date 2026-07-31` to choose another archived session. Each invocation starts fresh
model calls. To rebuild the final comparison from an existing saved run without inference:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_live_demo.ps1" -ReportRunId YOUR_RUN_ID
```

Replace `YOUR_RUN_ID` with the launch ID printed by your earlier run. The ground-truth
column appears automatically in normal runs, regardless of `-RequireDifferences`.

The default session is **2026-08-27**, with **three Head B batches** and both heads.
Put `OPENROUTER_API_KEY` in an untracked `.env` in this checkout or the shared main
repository, or pass `-EnvFile C:\path\to\.env` explicitly. Existing environment
credentials take precedence. Credential files are read without copying their contents.
The script uses this checkout's `.venv` and `src` code, enables UTF-8, and prepares the 100-stock
subset when needed. Preparation leaves source data and tracked configurations unchanged
and skips outcome labels. `-DryRun` checks input coverage and prints the no-agent baseline
without a provider call or an API key.

`-Head Both` is the default. Head A runs the existing company/macro research,
verification, and verified-correction ranking workflow. Head B runs adaptive research
and direct range revision. They share the session, cutoff, data, and frozen market weights.
The learned ridge model retains its configured promotion status. When it is disabled,
the bounded direct correction uses verified non-neutral assessments. Distinct filing
exhibits and retrieved body chunks are preserved. Exact, unique claim/event references
are normalized to their existing document IDs before deterministic and semantic
verification, so a separate citation-repair script is not needed. A's unitless scores
are displayed separately from B's percentage-range forecasts.

The default budget settings are $0.80 for A and $0.80 for B. `-HeadABudgetUsd` controls
A's existing post-response usage guard; it is not a strict pre-dispatch spending cap.
`-BudgetUsd` controls B's reserved, configured-price research cap, calculated from the dated
model prices in `configs/adaptive_range_100_compact_live.yaml`. Adjust research coverage
with `-MaxBatches`; its default is three. This runs live inference on an archived session; it does
not fetch today's prices or news. Dates without complete historical inputs stop before
live inference. A three-minute recording may need edits around model waiting time.

Each invocation uses separate response caches for A and B and a new run ID. It prints
both top tens, A's market score/residual/final score and verification counts, B's baseline
and revised ranges, and a side-by-side M/A/B/ground-truth membership table.
Ground truth ranks the same full prediction universe by realized session (high-low)/low,
with actual ranges shown as percentages. Target-session bars are opened only after
published predictions pass integrity checks. Missing high/low coverage is reported
explicitly rather than displaying a partial universe as the true top ten. A's cost display covers
successful responses with reported usage; failed/unreported usage may also be billed.
Full audit files stay under `runs/`. The launch configurations, per-head status and
summary, and `comparison.csv` stay under `runs/demo_launches/`. The CSV includes A's market
score and correction and B's baseline and forecast ranges. `summary.json` records changed
forecasts and whether all three top-ten orders differ. A's run ID has an `a_`
prefix; B retains the launch run ID. Each head has its own replay command. A failed head
is labeled and leaves its comparison column empty, while the other head can still finish.
Reusing a supplied `-RunId` is refused.
To add ground truth to an existing saved presentation without paid inference, run
`.\scripts\run_live_demo.ps1 -ReportRunId YOUR_RUN_ID`. This refreshes only
`comparison.csv` and `ground_truth.json`; published predictions and the original
summary stay unchanged. New full runs also include ground truth in `summary.json`.
To rehearse without paid inference, use `-Offline`. Baseline fallback is explicitly
identified if no live provider response completes.

`-RequireDifferences` validates the demonstration without changing model outputs. It exits
with code 3 if completed live research does not produce three distinct M/A/B orders;
the audit is retained. Live model judgments can vary, so August 27's earlier ranking is
not hardcoded or guaranteed. An unchanged result can still be a valid research outcome.

## Run the 100-stock research experiment

The full historical study uses local datasets that are intentionally excluded from GitHub.
The expected local paths are:

```text
data/2023-11-01_2026-10-30/
data/research100_v1/
```

The local macro snapshot includes 25 official FOMC statement texts from November 1, 2023
through October 28, 2026 under `macro/documents/fomc_statement_*.txt`, with corresponding
`fed_statement` evidence records. They were collected from the Federal Reserve's annual
FOMC release archives. Rebuild or verify this corpus with
`python scripts/backfill_fomc_statements.py`; no API key is required.

Given the parent archive, create the fixed 100-stock subset:

```bash
uv run python scripts/prepare_research100.py --compact
```

For live Prediction B, create an untracked `.env` file:

```dotenv
OPENROUTER_API_KEY=your-key
```

Then run the matched 30-session comparison between M and M plus the full multi-agent direct
revision workflow:

```bash
uv run python scripts/run_live_range_study.py \
  configs/adaptive_range_first30_live_evaluation.yaml \
  --receipt runs/prediction_b_first30/receipt.json
```

The runner refuses to overwrite an existing receipt to prevent accidental paid reruns.
Provider, model, concurrency, point-in-time inputs, frozen M weights, and the 20% revision
bound are defined in `configs/adaptive_range_100_compact_live.yaml`.

## Forecast ranking evaluation

NDCG@10 is the forecast's own ranking score: did the ten widest predictions match the ten widest realized ranges? The portfolio experiment trades only from the names researched that day. The report also includes:

- mean realized range among the selected top 10;
- precision@10 for stocks whose realized range exceeds 4%;
- mean absolute forecast error;
- top-k overlap and regret;
- accepted and rejected evidence cards;
- changed forecasts and final forecast revisions;
- per-session paired differences between the multi-agent arm and M.

Labels are opened only after prediction artifacts are published and hash-verified. Missing
high/low labels are reported rather than replaced with another target.

## Repository layout

```text
src/financial_strategy/   Core gateway, ranking, agent, verification, and evaluation code
configs/                  Maintained prototype and research configurations
scripts/                  Data preparation, training, live evaluation, and audit entry points
tests/                    Unit tests plus a self-contained integration fixture
docs/                     Detailed adaptive workflow documentation
reports/                  ICLR-style project report and bibliography
```

## Reproducibility and safety

- `.env`, `.env.*`, `data/`, `runs/`, and `cache/` are ignored and must remain local.
- The gateway admits only market bars and evidence available before the daily cutoff.
- The evaluator opens target-session highs and lows only after prediction publication.
- Every accepted claim is tied to a source span and verification decision.
- Failed agent operations fall back to the quantitative control.
- The software is a research prototype. It does not place trades. A portfolio allocation
  is an estimate from trailing prices, not a promise that the return or volatility target
  will be realized.

For implementation details, see [the adaptive workflow guide](docs/adaptive-range-v1.md).
