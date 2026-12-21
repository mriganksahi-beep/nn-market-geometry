# Neural networks and the geometry of Indian stock markets

*Mrigank Shekhar Sahi · research in progress, started December 2026 · [research plan](docs/PLAN.md)*

This project asks whether neural networks can give economically interpretable insight into how India's large-cap stocks move together, and whether that insight predicts which stocks will outperform their peers over the following week.

The long-run model treats the market on each day as a set of points on a unit hypersphere, one per stock, where the angle between two stocks measures how alike they behave. Short-term shocks deform this geometry, and slow-moving anchors (three months to three years) describe where each stock structurally belongs. A stock pulled away from its long-run peers by short-term flows should snap back; a stock whose neighbourhood is drifting consistently across horizons is being re-rated into a new group.

The project builds up to that model one piece at a time. Each network component (a graph layer, a recurrent layer, a spherical embedding) is a claim about how the market is organised, and is kept only if it improves out-of-sample prediction over the simpler model below it. Patterns read from inside a network are reported as insights only if the model predicts, the pattern is stable across seeds and years, and removing what the model relies on actually changes its predictions ([docs/PLAN.md](docs/PLAN.md)).

It is also a course in neural networks, written as it is worked through: each lesson pairs a short explanation with a notebook that runs on real NSE data.

## Status

| Lesson | Topic | Status |
|---|---|---|
| 1 | Neurons, layers, loss and training: an MLP against ridge ([notes](docs/lessons/01_neural_network_basics.md), [notebook](notebooks/lesson1_mlp.ipynb)) | Done: the network ties ridge ([results](results/lesson1/RESULTS.md)) |
| 2 | Training discipline: overfitting, noisy validation, ensembles, honest probes ([notes](docs/lessons/02_training_discipline.md), [notebook](notebooks/lesson2_training_discipline.ipynb)) | Done: recipe adopted; early stopping was noise; no interaction large enough to recur ([results](results/lesson2/RESULTS.md)) |
| 2b | Do the network's interactions predict? Ridge with interactions chosen without look-ahead ([notebook](notebooks/lesson2b_interaction_test.ipynb)) | Done: no interaction qualified; even hindsight-chosen ones add nothing to ridge ([results](results/lesson2b/RESULTS.md)) |
| 3 | Stocks as points on a sphere: anchor graphs, dislocation, migration; does the geometry carry information? ([notes](docs/lessons/03_embeddings_and_geometry.md), [notebook](notebooks/lesson3_geometry.ipynb)) | Done: geometry adds nothing to ridge, stable-neighbourhood idea not supported; peer-relative reversal exists, concentrated in compressed markets ([results](results/lesson3/RESULTS.md)) |
| 3b | Is weekly reversal stronger when stocks move together? A test on stocks ranked 101–200, which played no part in spotting the pattern ([notebook](notebooks/lesson3b_compression_reversal.ipynb)) | Done: does not replicate by the pre-registered rule (+0.016, CI −0.004 to +0.034); peer-relative reversal itself replicates ([results](results/lesson3b/RESULTS.md)) |
| 4 | Information: Qlib's Alpha158 library, LightGBM, and a GRU reading raw 60-day bars; top 200, portfolios after costs ([notes](docs/lessons/04_information.md), [notebook](notebooks/lesson4_information.ipynb)) | Done: library adds nothing over the ten features (Q1a, Q1b not confirmed); GRU on raw bars beats LightGBM (Q2 confirmed, +0.007) and matches ridge-10; nothing survives costs at weekly turnover ([results](results/lesson4/RESULTS.md)) |
| 4b | Combining the GRU with ridge-10; trading less (smoothing, holding buffer) ([notebook](notebooks/lesson4b_combine_and_trade.ipynb)) | Done: predictions only 0.46 correlated; combo IC 0.053 beats ridge-10 (C1 confirmed) but not the GRU significantly (C2 not), so "combining adds" not concluded; the holding buffer cuts turnover 33%→5% a week and turns ridge-10 net positive, but no rule is significant after costs (T1 not confirmed) ([results](results/lesson4b/RESULTS.md)) |
| 4c | One network reading the chart and the checklist: GRU memory joined with the ten features ([notebook](notebooks/lesson4c_hybrid.ipynb)) | Done: hybrid IC 0.055, highest so far, uses both bars and features; H1 (vs combo) +0.002 and H2 (vs GRU) +0.009 not confirmed; beats ridge-10 +0.009 ([results](results/lesson4c/RESULTS.md)) |
| 5 | Relations: attention over co-movement, lead-lag and industry links, on top of the frozen hybrid, against a self-only twin ([notebook](notebooks/lesson5_relations.ipynb)) | Done: attention IC 0.057, highest so far, but R1 (vs twin) +0.002 and R2 (vs hybrid) +0.002 not confirmed; only the industry head does work (peers' recent returns; less liquid stocks listen to more liquid industry peers) ([results](results/lesson5/RESULTS.md)) |
| 5b | Smarter relations: overseas markets as speakers, Indian business groups, 250-day co-movement ([notebook](notebooks/lesson5b_smarter_relations.ipynb)) | Done: attention-v2 IC 0.059, highest so far; R1b (vs twin) +0.004 and R2b +0.004 not confirmed; overseas head learned sensible links (metals to base metals, IT to Infosys ADR and US tech) but added nothing at a weekly horizon; groups nothing; industry still the main source ([results](results/lesson5b/RESULTS.md)) |
| 6 | Market intelligence: a gate that reads the market's state and decides how much to trust the checklist, the chart and peers ([notebook](notebooks/lesson6_market_state.ipynb)) | Done: M1 (gate − fixed blend) −0.001 and M2 −0.002 not confirmed; knowing the market's state did not help; the best fixed blend leans 59% on peers ([results](results/lesson6/RESULTS.md)) |
| 7 | Learning from more stocks: train on the whole Nifty 500, fine-tune on the top 200 ([notebook](notebooks/lesson7_more_stocks.ipynb), [results](results/lesson7/RESULTS.md)) | P1 +0.003, not confirmed (98.75%); gain in ranks 101–200 |
| 8 | Path signatures: a transparent mathematical chart reader ([notebook](notebooks/lesson8_signatures.ipynb), [results](results/lesson8/RESULTS.md)) | S2 −0.0004, not confirmed; the chart reader mainly reads volatility and trend |
| 9 | Trading smarter: ensemble uncertainty, a learned no-trade band, a cost-aware final layer ([notebook](notebooks/lesson9_trade_smarter.ipynb), [results](results/lesson9/RESULTS.md)) | K1 +6.0% a year net, **confirmed** (98.75%); K2 +5.9% (secondary); U1 not confirmed |
| 10 | Last arrangements: 5- and 20-day blend, neutralisation against statistical industries, a stack of the three best models ([notebook](notebooks/lesson10_last_arrangements.ipynb), [results](results/lesson10/RESULTS.md)) | Stack IC 0.059, **confirmed**; K1 re-confirmed at 99.29%; T1, T2 not confirmed |
| Final | Freeze the specification ([freeze](notebooks/final_freeze.ipynb)), then open the sealed 2024–2026 holdout once ([holdout](notebooks/final_holdout.ipynb)) ([results](results/final_holdout/RESULTS.md)) | **Holdout opened 21 Dec: F1 IC 0.053 confirmed; F2 beats the checklist, confirmed; F3 trading +4.1% a year, not confirmed** |

## Data and design

Prices and point-in-time Nifty 500 membership come from the companion repository [india-ml-vs-factors](https://github.com/mriganksahi-beep/india-ml-vs-factors), built only from public NSE sources and checked against 19 archived official index lists. Its features, labels and walk-forward windows are imported, not reimplemented, so its protections against look-ahead carry over.

- **Universe.** The 100 most liquid point-in-time Nifty 500 members, re-selected every January and July from traded value known the day before.
- **Target.** Each stock's rank by its return over the next 5 trading days, entered one day after the signal.
- **Validation.** One model per test year 2016–2023, each trained only on earlier years with purged boundaries. 2024 onward is sealed until a frozen final test.

## Running it

Open a notebook in Colab (File → Open notebook → GitHub → `mriganksahi-beep/nn-market-geometry`) and choose Runtime → Run all. The first cell clones this repository and india-ml-vs-factors. With `DRY_RUN = True` the notebook runs on synthetic data with a planted signal and needs nothing else. With `DRY_RUN = False` it reads the adjusted prices that india-ml-vs-factors' `run_all.ipynb` keeps on Google Drive.

```
src/nmg/      universe, tensors, metrics, models, train, evaluate, probe
notebooks/    lesson notebooks (built from notebooks/src/*.py by scripts/build_notebooks.py)
docs/         research plan and lesson notes
results/      outputs of each run, with RESULTS.md summaries
tests/        checks on the loss, the yardstick, the universe and the purge
```

Local tests: clone both repositories side by side, then `pytest` from this one.

## Declaration of AI use

The code, notebooks and documentation were written with Claude (Anthropic) under the author's direction; commits co-authored by Claude are marked as such. Research design, judgements and conclusions are the author's.

## License

MIT for code and documentation. Market data are not included.
