# October 2026 paired rebalance, 50 users

One starting portfolio and the 50 target profiles (10 cautious, 40 aggressive), scored on all 22 sessions from 2026-10-01 through 2026-10-30. A sees account history and trailing prices. B also sees the premarket range forecast and its rank. Both arms call the portfolio model. Research agents run on the 16 sessions with a visible earnings 8-K. The raw report stays local at `runs/llm_portfolio_october_50users.json`.

Matched account-days: 1,100. Portfolio-model spend: $1.07.

| Goal | A history | B + forecast | Paired B − A |
|---|---:|---:|---:|
| Both goals | 19.1% | 29.0% | +9.9 pp |
| Return target | 46.0% | 45.8% | −0.2 pp |
| Range cap | 39.7% | 67.8% | +28.1 pp |

Charging 0 / 5 / 10 bp on traded stock dollars leaves the both-goals gap at +9.9 / +10.2 / +10.1 pp. The gain is in the range cap, not the return target.
