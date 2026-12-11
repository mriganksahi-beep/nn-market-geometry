# Research plan

*Written 9 December 2026, before any model in this repository was run on NSE data. Changes are recorded at the end, with their dates.*

## The question

Can neural networks give economically interpretable insight into how Indian large-cap stocks move together, and does that insight predict which stocks will outperform their peers over the following week?

The long-run idea is to treat the market on each day as a set of points on a unit hypersphere, one per stock, where the angle between two stocks measures how alike they behave. Short-term shocks deform this geometry; slow-moving anchors (three months to three years) describe where each stock structurally belongs. Two kinds of deformation should mean different things:

- **Temporary dislocation.** A stock pulled away from long-standing peers by short-term flows should snap back.
- **Migration.** A stock whose recent neighbourhood has drifted away from its long-run one, consistently across horizons, is being re-rated into a new group and should keep moving.

Network architecture is treated as a hypothesis about the market: a graph layer claims that peers matter, a recurrent layer claims that the path matters, a spherical embedding claims that behaviour is a direction. Each piece is kept only if it improves out-of-sample prediction over the simpler model below it.

## What counts as an insight

A pattern read from inside a network (attention weights, embeddings, neurons) is reported as an insight only if:

1. **The model predicts.** It has positive out-of-sample IC beyond the rung below it. Otherwise its internal structure is a fit to noise.
2. **The pattern is stable:** it appears in the average of many networks trained from different random starts, and recurs across most walk-forward years.
3. **The pattern holds up when tested.** Removing what the model says it relies on changes its predictions more than removing something at random, and the pattern agrees with known events where these exist.

A pattern that fails (1) but passes (2) and (3) may be reported as a *description* of market structure, labelled as such.

## Fixed design

| | |
|---|---|
| Data | Adjusted NSE prices and point-in-time Nifty 500 membership from [india-ml-vs-factors](https://github.com/mriganksahi-beep/india-ml-vs-factors) (package `imvf`), whose features, labels and walk-forward windows are reused, not reimplemented |
| Universe | On the first session of each January and July, the 100 point-in-time Nifty 500 members with the highest average traded value over the previous 126 sessions, measured at the previous close. A stock stays in the universe for six months while it remains a member and trades. Reason: the edge found in the 500-stock paper sat in illiquid stocks that are expensive to trade, and stale prices in illiquid stocks create false lead–lag patterns that a graph model would "discover" |
| Target | The 5-day forward return, entered at the close of t+1 (as in `imvf`), turned each day into a Gaussian rank. 20-day returns are kept for comparison with the paper |
| Loss | Minus the daily Pearson correlation between continuous scores and the Gaussian-rank target (differentiable, close to Spearman). Evaluation uses true daily Spearman IC |
| Validation | Expanding walk-forward: one model per test year 2016–2023, a 126-session validation block before each, labels purged at both boundaries (`imvf.research.models.make_window` / `split_masks`) |
| Training start | 2011 (features need about a year of history from January 2010). A 2014 start, matching the paper, is run as a declared robustness check |
| Holdout | 2024 onward stays sealed. It is opened once, after a frozen specification is written, as in `india-ml-vs-factors` |
| Uncertainty | Circular block bootstrap of daily ICs (60-session blocks); differences computed day by day on identical days |
| Trial log | Every configuration evaluated is appended to the trial log, so the number of attempts is known when the best is judged |

Architecture choices are made on the validation blocks only, never on test-year IC.

## The ladder

| Rung | Model | Question |
|---|---|---|
| 0 | The four classic factors, 1-week and 1-month reversal, fixed peer reversal | What does the simple version already capture? |
| 1 | Hand-built geometry features (dislocation from anchor peers at 60/250/500/750 days, neighbourhood migration, market-wide correlation as an interaction only) with ridge and LightGBM | Does multi-horizon geometry carry information? |
| 2 | MLP on the canonical features | Does a network add anything over ridge on the same inputs? |
| 3 | Graph attention over anchor-peer graphs, one head per horizon | Do learned peer weights beat correlation weights? |
| 4 | + GRU over the last 10 days | Does the path of the deformation matter beyond its current state? |

## Lessons

| # | Topic | Notebook |
|---|---|---|
| 1 | Neurons, layers, loss, training; MLP vs ridge | `notebooks/lesson1_mlp.ipynb` |
| 2 | Training discipline: overfitting, noisy validation, ensembles, honest probes (ALE), which interactions recur | `notebooks/lesson2_training_discipline.ipynb` |
| 3 | Embeddings and geometry: the unit sphere, cosine = correlation, anchor graphs | `notebooks/lesson3_geometry.ipynb` |
| 3b | Out-of-sample check of a lesson 3 pattern on ranks 101–200 | `notebooks/lesson3b_compression_reversal.ipynb` |
| 4 | Information: a published feature library, trees, and a sequence network on raw daily history | `notebooks/lesson4_information.ipynb` |
| 5 | Relations: cross-sectional attention (which stocks inform which) | |
| 6 | Market intelligence: market-guided gating and pattern routing | |
| 7 | Integration, interpretation, and the single opening of the sealed holdout | |

From lesson 4 the ladder above is superseded by the roadmap in the 11 December 2026 entry below: lessons 1–3 showed that hand-built inputs, not the model, were the binding limit, so lessons 4–6 add information, learned relations and market state in that order, each tested against the best model of the step before.

## Comparing loss functions (later)

Different losses weight different stocks and days, so comparing them asks where in the cross-section the predictable signal lies. To keep this from becoming a search for the best number, before any run we fix the 3–4 losses to compare (correlation, pairwise, listwise, top-weighted correlation), what each is expected to show and why, and a diagnostic that would confirm the explanation. For example, a top-weighted loss that wins must win in the top decile. Comparisons use validation blocks only, and every result is reported. "The loss does not matter" is an acceptable finding.

## Changes

- **9 December 2026 (lesson 2, before its NSE run).** The rule for reading interactions out of a network requires a minimum size (0.10 cross-sectional SD) as well as recurrence across years. On synthetic data with one planted interaction, recurrence alone passed 33 of 45 pairs. The training recipe for lessons 3–7 is decided by lesson 2's pre-registered rule.
- **10 December 2026 (lesson 2 NSE run).** By the pre-registered rule, the training recipe for lessons 3–7 is: number of epochs chosen per test year by averaging validation curves over three inner blocks × two seeds (searched up to 30 epochs), then 20 networks trained for that many epochs and averaged. Probes use ALE; patterns read from networks must recur (leave-one-year-out correlation ≥ 0.5, at least 6 of 8 years) and reach 0.10 cross-sectional SD.
- **10 December 2026 (independent code review).** Two reviewers, working separately, both found the pipeline sound (universe, labels, purge, holdout, IC, bootstrap) and both found that the 2D ALE interaction maps were wrong for correlated features. Fixed to follow Apley and Zhu (2020), with a regression test. Also fixed: lesson 2's early-stopping test now compares two epochs on the same days (paired), every signal scored on test years is logged, the loss has a finite gradient for constant scores, any network whose weights become non-finite stops the run, and the panel's sessions are checked against the market calendar. Lesson 2 Part E and lesson 2b are rerun with the corrected maps; their first NSE results are superseded. With the corrected maps, the synthetic check put two artefact pairs at 0.106 and 0.116 against 0.26 for the planted pair, so the strength bar was raised from 0.10 to 0.15, again before any NSE run.
- **10 December 2026 (lesson 3 design).** Residual returns remove the market only (beta to the equal-weighted Nifty 500); removing the top five statistical factors as well was rejected because it would strip out the industry co-movement that defines peers, and dislocation already subtracts the peers' shared move. Principal components are used only as a descriptive lens. Peers come from the top-100 universe only. Ridge's geometry inputs were trimmed to six on the synthetic dry run (each extra input fits a little noise), and the dry run showed P1 cannot detect gains below roughly 0.013–0.015 IC; both recorded before any NSE run.
- **10 December 2026 (independent review of lesson 3, before any NSE run).** No look-ahead or misalignment found; P1 and the single-signal ICs cleared. Fixed: migration now compares 3-month and 3-year peer sets drawn from the same candidates (stocks placed in both windows), so recent listings cannot inflate it; P2 breaks ties in migration at random (fixed seed) instead of by ticker order; S1 and S3 compare signals on the same stocks each day; compression is standardised over the trailing 500 sessions; the own move is scaled by the number of days actually summed; the industry-share check counts only labelled peers, like its chance baseline; summary statistics exclude 2024+; the geometry cache is keyed to the code and settings; S4 uses the standard 60-session bootstrap blocks; P1, P2, S1 and S3 are logged as trials. Tests added, including one confirmed to fail on the old migration code.
- **10 December 2026 (lesson 3b, before its NSE run).** Lesson 3 found, descriptively, that dislocation reversal was stronger on days when the top 100 moved together more than usual. Because that pattern was spotted on the 2016–2023 results of the top 100, it is tested on stocks that played no part in spotting it: Nifty 500 members ranked 101–200 by liquidity (same rule, same dates, disjoint on every day), with their own peers and their own compression. Primary test: compressed-minus-dispersed mean daily IC of reversing 1-year dislocation, joint block bootstrap over 60-day blocks; it replicates only if the 95% interval is above zero. The test is independent in stocks but not in time (same years); a robustness check excludes February–June 2020. Dry runs on synthetic markets with stress regimes lasting months: the test finds a planted effect (+0.020, interval +0.006 to +0.032) and does not find one where none was planted (+0.001, −0.013 to +0.014). Synthetic stress spells were lengthened from about 25 to about 100 sessions after the first dry run showed that 25-day spells are too short to register in a 63-day correlation window.
- **10 December 2026 (lesson 3b result).** The compression effect did not replicate by the pre-registered rule (+0.016, interval −0.004 to +0.034); peer-relative weekly reversal itself did replicate (IC +0.020, +0.011 to +0.029). Registered now for the sealed 2024–2026 holdout, to be opened once at the end of the project: in both the top-100 and ranks 101–200 universes, the compressed-minus-dispersed difference in daily IC of reversing 1-year dislocation (each universe's own compression_z > 0), joint block bootstrap over 60-day blocks; the effect is confirmed only if both intervals are above zero.
- **11 December 2026 (lesson 4 design, before any lesson 4 code or run).** Direction: lessons 4–7 look for cross-sectional predictive power by methods with a published track record, not for any particular pattern. Nothing in lessons 4–6 is designed around reversal or compression; the compression test stays sealed as registered above. Settings that change from here on:
  - *Universe:* the top 200 by the same liquidity rule (more stocks per day narrows every interval). Results are also reported on the 100 most liquid and on ranks 101–200, from the same predictions.
  - *Inputs.* (a) The ten canonical features (the lessons 1–3 reference). (b) **Alpha158**, Qlib's published library of 158 daily price-volume features, reimplemented from its definitions on adjusted open, high, low, close, volume and VWAP (value traded / volume), each ranked across stocks daily as before. (c) **Alpha360-style sequences:** the last 60 trading days of close, open, high, low, VWAP and volume, each divided by today's close (volume by today's volume), logged, standardised across stocks each day and clipped at ±3. Nothing is added to or removed from the published library after seeing results.
  - *Models (fixed before any run, settings from published defaults or from lesson 2's recipe, never tuned on test years).* ridge-10 (ridge on the ten features); ridge-lib (ridge on Alpha158); lgbm-lib (LightGBM on Alpha158 with Qlib's published Alpha158 parameters: learning rate 0.2, 210 leaves, depth 8, L1 205.7, L2 581.0, column sample 0.888, subsample 0.879, early stopping after 50 rounds on the validation block, at most 1,000 rounds, squared error on the Gaussian-rank target); mlp-lib (the lesson 1–2 MLP, 32×32, on Alpha158); gru-seq (one GRU layer of 32 units over the 60-day sequence, dropout 0.2 before the output). Qlib's GRU is 64 units × 2 layers; that size costs about 9× more per batch on a 2-core CPU, so the smaller network is used and the deviation is recorded here. Both networks use lesson 2's recipe (epochs chosen on three inner blocks × two seeds, searched up to 30 epochs for the MLP and 20 for the GRU) with ensembles of 5 networks.
  - *Primary tests (5-day target, top 200, 2016–2023), three comparisons, Bonferroni-adjusted (98.3% block-bootstrap intervals on daily IC differences):* **Q1a** ridge-lib − ridge-10 (does the library carry information a linear model can use?); **Q1b** lgbm-lib − ridge-10 (with a nonlinear learner?); **Q2** gru-seq − lgbm-lib (does a network reading raw history beat the strongest published classical model on the library?). Each is confirmed only if its interval is above zero. Secondary, reported without decision: mlp-lib − ridge-lib, gru-seq − ridge-10, every model's IC on the top 100 and ranks 101–200, year by year, and a 20-day target for the three non-network models.
  - *Portfolios:* every model is also judged as a portfolio, not only by IC: deciles formed daily and held 5 days (equivalent to five staggered weekly portfolios), top-minus-bottom spread, top decile minus the equal-weighted universe, one-way turnover, and net returns after Indian costs (imvf's per-side cost: STT, exchange and stamp charges, brokerage, plus impact by liquidity tercile).
  - *Interpretation, generic and descriptive only:* LightGBM importance grouped by Alpha158 family; for the GRU, how much accuracy falls when each input field, or each band of past days, is shuffled across stocks. No pattern is hunted for in these.
  - *Roadmap:* lesson 5 adds learned cross-stock attention to the best lesson 4 model; lesson 6 adds market state (MASTER-style gating, TRA-style routing); lesson 7 freezes the specification and opens the 2024–2026 holdout once. NSE delivery percentage is a separate later test, added to the best model as one new input.
  - *Dry runs:* a synthetic market with open, high, low and volume, in which next-week returns depend on where each close sat within its day's range over the past five days (information the ten close-only features cannot see), and a null version with nothing planted.
  - *Efficiency:* the inner validation curves for a given block are identical whichever test year they serve, so each block is trained once and reused (lesson 2 trained each block up to three times).
