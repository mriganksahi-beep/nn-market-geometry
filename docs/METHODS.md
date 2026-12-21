# Methods

This appendix states precisely what the README describes in words. The full record of every hypothesis, review, change and result, in the order they happened, is the [research log](PLAN.md).

## 1. Universe and target

- **Stocks.** Point-in-time Nifty 500 members (CNX 500 before 2015). Every January and July, the members are ranked by average daily traded value over the previous 126 sessions, measured the day before the selection takes effect; lessons 1–3 keep the top 100, lessons 4 onward the top 200.
- **Target.** For a signal at the close of day *t*, the return from the close of *t*+1 to the close of *t*+6 (five sessions), from prices adjusted for splits, bonuses and demergers. A stock that stops trading is held as cash at its last price. Models are trained on the target's rank within the day, transformed to a normal distribution, so that a few extreme moves cannot dominate.
- **Inputs.** The ten characteristics of the checklist, each ranked within the day: momentum over twelve months skipping the most recent one; the return over the last month and the last week; 60-day volatility; the largest daily return in 21 days; 60-day illiquidity (the average price move per rupee traded); the 60-day median traded value and its trend (the 20-day median relative to the 120-day median); the price relative to its 52-week high; and the price relative to its 200-day average (the data layer's `features.py`). The chart reader sees the last 60 daily bars (open, high, low, close, volume-weighted average price and volume, adjusted for corporate actions), standardised across the day's stocks.

## 2. Measuring skill

- **Information coefficient (IC).** Each day, the Spearman rank correlation between a model's scores and the targets of that day's stocks. A model's skill is the average over all test days.
- **Uncertainty.** Circular block bootstrap of the daily series with 60-session blocks (2,000 resamples), so that runs of similar days are not treated as independent. Differences between two models are computed day by day on the same stocks and then resampled.
- **Several tests at once.** When a lesson has *k* primary tests, each is judged at the 1 − 0.05/*k* level (Bonferroni). In the last week of development the family was the seven primary tests of lessons 7–10, judged at 99.29%. In the lessons, secondary tests are reported without verdicts; in the holdout, the four secondary tests were judged together by Holm's step-down procedure. A result is *confirmed* only if its interval excludes zero in the direction stated beforehand.

## 3. Training without looking ahead

- **Walk-forward.** For each test year *Y* (2016–2023 in development; 2024–2026 in the holdout), models are trained only on data before *Y*'s validation block, the last 126 sessions of the previous year. Training targets that would end inside the validation block or the test year are removed (a purge of five sessions for the five-day target).
- **Training recipe (lesson 2).** The number of training passes is chosen on three earlier validation blocks with two random starts each; several networks are then trained with that number and their standardised scores averaged (twenty in lesson 2's own tests; five from lesson 4 on; three for the wide hybrid of lesson 7).
- **Checks.** Every notebook was run first on artificial markets with known answers; every module was reviewed independently before use on real data; unit tests cover the loss, the yardstick, the universe, the purge and each lesson's code.

## 4. The models

- **Checklist (ridge-10).** A linear regression on the ten ranked characteristics, with its penalty chosen on the validation block.
- **Hybrid (lesson 4c).** A recurrent network (GRU, 32 units) reads the 60-bar chart; its summary is joined with the ten characteristics and passed through a final linear layer. Trained to maximise a smooth stand-in for the day's rank correlation (the correlation between its scores and the normal-transformed ranks of the outcomes).
- **Wide hybrid (lesson 7).** The same network trained on all point-in-time Nifty 500 members, then briefly fine-tuned on the top 200.
- **Attention-v2 (lesson 5b).** On top of the frozen hybrid, attention heads let each stock draw on its peers: stocks that moved with it over 60 and 250 days, stocks that tended to move first, its industry, its business group, and 28 overseas market series.
- **Stack (lesson 10).** The equal-weighted average of the three networks' standardised scores.
- **Cost-aware layer, K2 (lesson 9).** The hybrid's final layer only, retrained to maximise the return after costs of a smooth version of the top-tenth portfolio.

## 5. Portfolios and costs

- **Simple buffer (reference).** Buy the top 10% of the ranking; keep a stock while it stays in the top 30%; rebalance weekly.
- **No-trade band (lesson 9).** A rule of the form: hold the top *e*% (5%, 10% or 15%); keep while in the top *k*% (20%–50%); for the most expensive third of stocks, keep longer and, optionally, buy only from the best half of the places. Seventy-two such rules were compared; in development each year used the rule that had done best in earlier years only. For the holdout and live trading, the rule that did best over 2016–2023 was frozen: hold the top 5%, keep while in the top 50%, and for expensive stocks keep while in the top 70% and buy only from the first half of the places.
- **Costs.** Each purchase and sale pays a cost per side set by the stock's third of the day's universe by 126-session average traded value: 0.18%, 0.28% or 0.53% (0.13% of taxes, exchange fees and brokerage, plus 0.05%, 0.15% or 0.40% for the spread and market impact; the data layer's `costs.py`). Results are reported as return over the equal-weighted universe, after costs, annualised.
- **In development,** returns are averaged over five overlapping weekly portfolios started on consecutive days, which uses every day's information. **In live trading** there is a single portfolio per idea, decided at the last close of each week and executed at the next close.

## 6. The holdout and the live record

The holdout (January 2024 to November 2026, 717 sessions with complete five-day outcomes) was opened once, on 21 December 2026, by a notebook that refused to run without an explicit switch, recorded the time and fingerprints of its code, data and frozen specification, and refused any later "resume" that did not match them. Its tests, levels and the power of each test were written down beforehand ([freeze](../results/final_freeze/RESULTS.md)). Live paper trading continues the same rules on new data; its log is append-only and each weekly run checks a fingerprint of the log before adding to it.
