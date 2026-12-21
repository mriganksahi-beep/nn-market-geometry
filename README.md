# Can neural networks read the Indian stock market?

### Ranking skill, trading costs, and a single test on unseen years

*Mrigank Shekhar Sahi · Working paper, December 2026 · Research carried out independently, in my own time, in Gurgaon*

**[Live paper trading →](live/README.md)** · [Research log](docs/PLAN.md) · [Methods](docs/METHODS.md) · [Data notice](DATA_NOTICE.md)

---

## Summary

This project asks whether neural networks can rank India's most traded stocks by their return over the following week, and whether that skill survives the costs of trading on it. Over ten lessons I asked one question at a time on the years 2016 to 2023, writing each test down before running it, and kept 2024 to 2026 sealed for a single final check.

Two claims survived that check. First, a network that reads both a stock's recent price chart and a short checklist of classic stock characteristics ranks next week's returns with real skill on three years it never saw. Second, it ranks them better than the checklist alone, by the same margin it showed in development. A third claim did not survive: that a patient, cost-aware way of trading this skill earns more than a simpler one. The gain pointed the right way but was too small to separate from luck in three years, and no version of the strategy was shown to beat the market after costs.

The broader lesson concerns where predictive power comes from. The only gain in ranking skill that lasted came from a genuinely different view of each stock: its raw price chart, read alongside the checklist. More of the same kind of information, information drawn from other stocks, and more elaborate machinery added nothing that lasted. The strategy and its closest alternatives now trade on paper every week, so that the questions three years could not settle are answered by data that did not exist when the strategy was fixed.

---

## 1. The question

A stock's price over the next week is mostly noise. Still, decades of research suggest that part of it can be anticipated from what is already visible: how the price has moved, how much the stock trades, how volatile it has been. The standard way to use this information is a short checklist of such characteristics, combined as a weighted sum.

A neural network can, in principle, do more. It can read the raw price history directly instead of a pre-computed summary, find characteristics that matter only in combination, and learn how stocks influence one another. The question is whether these abilities produce better predictions on data the network has not seen, or whether they mainly let it memorise noise. India's large stocks are a good place to ask: the market is large and actively traded, but it has received far less of this kind of study than the United States.

## 2. The data and how each idea is judged

The data are built from public NSE sources by a companion repository, [india-ml-vs-factors](https://github.com/mriganksahi-beep/india-ml-vs-factors): daily prices for every listed company from 2010, adjusted for splits and bonuses, and the Nifty 500 membership as it stood on each day. Using the membership of the day, rather than today's list, matters. Today's list contains only the survivors, and a model tested on survivors looks better than it is.

From the Nifty 500 I keep the 200 stocks with the highest value traded each day, which are the easiest to buy and sell; the first three lessons used the top 100. The selection is renewed every January and July using only information available beforehand. These 200 stocks are the *universe*, and their equal-weighted average is the benchmark for every portfolio in this study. Each day, every model ranks the universe by its expected return over the next five trading days, with the trade assumed to happen one day after the signal.

**The yardstick.** Each day I compare a model's ranking with the ranking of the returns that actually followed, using a rank correlation, often called the information coefficient. A value of zero means no skill and one means a perfect ranking. In published research, values of a few hundredths are already regarded as useful: the ranking is right only slightly more often than not, but over hundreds of stocks and hundreds of weeks the advantage adds up.

**The test.** A model for each year from 2016 to 2023 is trained only on the years before it, with a gap so that nothing about the test period leaks into training. Each lesson's hypotheses, and the exact rule for calling a result confirmed, were written in the [research log](docs/PLAN.md) before the code was run. Uncertainty is measured by resampling blocks of sixty trading days, so that a run of good weeks is not mistaken for many independent ones, and when a lesson tests several ideas at once, the bar for each is raised accordingly. Every lesson was first run on artificial data with known answers. From lesson 3 on, every piece of code was also reviewed independently before it touched real data; the first review, after lessons 1 and 2, found an error in lesson 2, which was corrected and rerun. The years 2024 to 2026 were not looked at until the very end.

## 3. What was tried, and what each step taught

The lessons follow an argument: each result shaped the next question.

**Can a network beat a simple model when both see the same information?** Lesson 1 gave a small network and a weighted sum the same ten characteristics, among them momentum, volatility, the size of recent moves and liquidity. They tied, with rank correlations of 0.038 and 0.035. Lesson 2 looked for combinations of characteristics that the network might be exploiting and found none that held up. Lesson 3 tried a richer picture of the market, placing stocks on a sphere according to how alike they behave, and found that this geometry added nothing to the ten characteristics. The conclusion was clear: given the same inputs, extra flexibility buys nothing. If a network is to help, it must be given something new.

**Does new information help?** Lesson 4 offered two kinds. The first was a published library of 158 engineered characteristics. It did not help; if anything, predictions were slightly worse (0.039 against 0.046, a difference within the range of chance), probably because most of the extra characteristics add noise. The second was the raw sixty-day chart of prices and volumes, read by a recurrent network, a network that reads a sequence one day at a time and keeps a running summary. It matched the checklist (0.047), and it did so by a different route: its rankings were only modestly correlated with the checklist's (0.46). Averaging the two views raised the rank correlation to 0.053, a confirmed improvement over the checklist, although not over the chart reader alone. A single network that reads both the chart and the checklist reached 0.055. This combination of two different views of the same stock is the gain that later held on the sealed years.

**Do relations between stocks help?** If stocks influence one another, a model that listens to a stock's peers should do better. Lessons 5 and 5b added an attention layer that let each stock draw on its peers: stocks that move with it, stocks that tend to move first, its industry, its business group, and overseas markets. The best version reached 0.059, but its improvement over the same network without peers (+0.004) could not be told apart from chance. The network learned sensible links to overseas markets, but by the time a trade could be placed, Indian prices had already absorbed them.

**Does the state of the market help?** Lesson 6 built a gate that read the market's condition (its volatility, its trend, and how well each signal had worked recently) and decided how much to trust each view. A fixed blend did just as well. Seven years of predictions appear to be too few to learn when to switch.

**Do more examples help?** If the problem is too little data, more data should help. Lesson 7 trained the network on all Nifty 500 members, about two and a half times as many stocks, before scoring the top 200. The rank correlation rose to 0.058, with the gain concentrated in the less traded half of the universe, but the improvement fell just short of the bar set in advance.

**What does the chart reader actually see?** Lesson 8 replaced the recurrent network with a transparent mathematical summary of the chart, its *path signature*, whose terms can be read in words. It came close to the network's skill (0.043 against 0.047) and showed what the chart mostly conveys: calmer stocks tend to do better, as do stocks that have held a steady upward path, while bursts of trading on volatile days tend to precede weaker returns.

**Can the skill be turned into money?** A ranking is not yet a return. Rebuilding a portfolio of the top-ranked stocks every week loses about as much to trading costs as the ranking earns. Lesson 9 tested three remedies. Trading only the stocks on which five independently trained networks agreed did not help; surprisingly, the networks' skill was highest exactly where they disagreed most, because disagreement marks stocks with large recent moves. A *no-trade band*, which buys only the very best-ranked stocks but keeps holding them until they fall well down the ranking, with extra patience for stocks that are expensive to trade, cut costs by more than half and improved the return after costs by about 6% a year. This was a confirmed result. Retraining only the network's final layer to maximise the return after costs, rather than ranking accuracy, reached a similar place by a different route. Lesson 10 then confirmed that averaging three differently built networks improved the ranking (to 0.059). It also showed that about 30% of the network's daily ranking is explained by a few broad bets, above all a preference for calmer, less market-sensitive stocks. These bets are a known and rewarded pattern rather than an accident: removing them lowered the skill (from 0.055 to 0.043) without improving the return earned per unit of risk.

## 4. The test that counts

After the tenth lesson the specification was frozen: the average of the three networks as the signal, and the no-trade band, with its rule fixed on 2016–2023, as the way to trade it. Before opening the sealed years, I recorded how likely each test was to succeed if the effect were real. The test of skill had a 97% chance. The other two were close to coin flips, because three years is a short time in which to measure a small edge. The sealed years were then opened once, with every model retrained by exactly the development recipe.

| | Question | Result on 2024–2026 | In development | Verdict |
|---|---|---|---|---|
| **F1** | Does the network rank stocks with skill? | 0.053 (0.016 to 0.084) | 0.059 | **Confirmed** |
| **F2** | Does it rank them better than the classic checklist? | +0.014 (0.001 to 0.026) | +0.014 | **Confirmed** |
| **F3** | Does the no-trade band earn more than the simple weekly portfolio, after costs? | +4.1% a year (−0.9% to +9.8%) | +6.7% a year | Not confirmed |

*The ranges are stricter than usual (98.3% rather than 95%) because three tests were run at once. Full results: [holdout](results/final_holdout/RESULTS.md).*

The skill held. It was present in each of the three years (0.064, 0.057 and 0.037), among the 100 most traded stocks as well as the next hundred, and it vanished, as it should, when the rankings were shuffled. The network's lead over the checklist matched its development value almost exactly, although that test was expected to fail about half the time.

The trading result is weaker. The no-trade band again cut costs sharply, by about two-thirds, but its concentrated book of ten stocks also earned less before costs than the broader portfolio, and the net improvement could not be separated from luck. No version of the strategy was shown to beat the universe after costs: the frozen strategy returned −0.7% a year relative to it, the simple weekly portfolio −4.8%. The most promising was the network retrained on the return after costs. It beat the simple portfolio by 8.4% a year and was the only version ahead of the universe (+3.5% a year), but it was one of four tests named in advance as subsidiary and judged together at a stricter bar, and at that bar it too falls short. The improvements that lessons 7 and 10 found in development did not reappear: the three networks were almost interchangeable in the sealed years.

## 5. What this shows, and what it does not

The central result is that the ranking skill is real. A network that reads a stock's chart and its basic characteristics together ranks India's most traded stocks better than chance, and better than the classic checklist, on years it never saw. Its sources are, for the most part, understandable: a preference for calmer stocks, a reading of the trend, and a reading of how trading activity has behaved.

What it does not show is a way to make money. The edge is real but small and short-lived, so its value depends almost entirely on how it is traded. Trading less clearly helps, but three years were not enough to confirm by how much. Two warnings belong here. First, many ideas were tried on the same eight years. Allowing for that search, the development results alone do not establish that the best strategy's returns are more than the luckiest of many draws, and the fading of the development-only gains in the sealed years is consistent with that warning. Second, the skill was weaker in 2026 (0.037) than before, and one year cannot tell whether this is noise or the beginning of decay.

The broader lesson concerns where predictive power comes from. Attempts to make the network cleverer, through combinations of characteristics, geometry, attention to peers, switching between regimes, a monthly view, and the removal of unintended bets, added nothing. More of the same kind of information, whether a large library of characteristics or signals from other stocks and from overseas, added nothing either. More examples helped during development but not in the sealed years. What lasted was a different view of each stock, its chart read alongside its characteristics. With data this noisy, a model can only learn what is repeated many times, and what it lacks is new information, not flexibility.

## 6. Limitations

- **Costs are modelled, not observed.** Each trade pays a cost set by how easily the stock trades, from 0.18% to 0.53% of its value per purchase or sale. The no-trade band's advantage grew when these costs were doubled, which is reassuring, but a particular investor's real costs may differ.
- **Returns exclude dividends.** This understates high-yield stocks by roughly one to two percent a year. Because every result is measured against the universe, the effect on each strategy depends on its yield relative to the universe, and it probably understates the calmer stocks these models favour.
- **Capacity is modest.** Because part of the edge lies in less traded stocks, a rough estimate puts the strategy's capacity at about ₹170 crore before its own trading would move prices.
- **The index membership must be maintained.** The Nifty 500 list is carried forward between the index's twice-yearly reviews and must be refreshed after each one.

## 7. What comes next

### Live paper trading

Three years were enough to confirm the skill but not to settle the trading questions, and the sealed years have now been used: anything tested on them from here on would be shaped by knowing what they contain. The only clean source of new evidence is the future. From December 2026, the frozen strategy and its three closest alternatives (the simple weekly portfolio, the cost-aware network, and the classic checklist as a benchmark) trade on paper every week, by exactly the rules tested here. Each week's decisions use data up to that week's last close, are recorded by the weekly run before they are executed on paper at the next session's close, pay modelled costs, and are never edited afterwards. Each run records a fingerprint of the log, and the commit history shows when every entry was published. A firm answer to the trading questions will take four years or more.

**[See the live results →](live/README.md)**

A weekly notebook ([`live_weekly`](notebooks/live_weekly.ipynb)) downloads the week's NSE data, retrains the models once a year by the same recipe, records the new decisions and publishes the updated page. Ideas from later projects will join as further paper portfolios, each starting from the week it is frozen.

### Next research

The results point in two directions. The ranking needs new information, especially for the largest stocks, where price data alone have run out of road: news text read by language models, delivery volumes and options positioning are the next data to collect. Trading needs the cost-aware approach developed further, since training the network on what is actually earned, rather than on ranking accuracy, was the most promising result in the sealed years. Each new idea will be written down before it is tested and judged on new data as it arrives.

---

## Reproducing this work

Every notebook runs in Google Colab: open it from GitHub (File → Open notebook → GitHub → `mriganksahi-beep/nn-market-geometry`) and choose Runtime → Run all. The first cell fetches this repository and the data layer. The data themselves live on the user's own Google Drive and are built by the data layer's scripts; they are not distributed here (see the [data notice](DATA_NOTICE.md)). The notebooks are written as plain Python in `notebooks/src/` and converted by `scripts/build_notebooks.py`; the tests run with `pytest` from a clone placed next to the data layer.

| Lesson | Question | Result |
|---|---|---|
| [1](notebooks/lesson1_mlp.ipynb) | Does a network beat a weighted sum of the same ten characteristics? | A tie: 0.038 against 0.035 ([results](results/lesson1/RESULTS.md)) |
| [2](notebooks/lesson2_training_discipline.ipynb), [2b](notebooks/lesson2b_interaction_test.ipynb) | Does the network exploit combinations of characteristics? | None that held up |
| [3](notebooks/lesson3_geometry.ipynb), [3b](notebooks/lesson3b_compression_reversal.ipynb) | Does the market's geometry add information? | No ([results](results/lesson3/RESULTS.md)) |
| [4](notebooks/lesson4_information.ipynb) | Do a large library of characteristics or the raw chart help? | The library does not (0.039); the chart matches the checklist by a different route (0.047) ([results](results/lesson4/RESULTS.md)) |
| [4b](notebooks/lesson4b_combine_and_trade.ipynb), [4c](notebooks/lesson4c_hybrid.ipynb) | Does combining the chart and the checklist help? | Better than the checklist (0.053, confirmed), though not confirmed against the chart alone; one network reading both, 0.055 ([results](results/lesson4c/RESULTS.md)) |
| [5](notebooks/lesson5_relations.ipynb), [5b](notebooks/lesson5b_smarter_relations.ipynb) | Do peers, business groups and overseas markets help? | 0.059, not distinguishable from chance ([results](results/lesson5b/RESULTS.md)) |
| [6](notebooks/lesson6_market_state.ipynb) | Does reading the market's state help? | No ([results](results/lesson6/RESULTS.md)) |
| [7](notebooks/lesson7_more_stocks.ipynb) | Do more stocks to learn from help? | 0.058, just short of the bar ([results](results/lesson7/RESULTS.md)) |
| [8](notebooks/lesson8_signatures.ipynb) | What does the chart reader see? | Calm, trend and bursts of trading; a transparent reader nearly matches it ([results](results/lesson8/RESULTS.md)) |
| [9](notebooks/lesson9_trade_smarter.ipynb) | Can the skill be traded after costs? | The no-trade band adds about 6% a year over simple weekly trading, confirmed ([results](results/lesson9/RESULTS.md)) |
| [10](notebooks/lesson10_last_arrangements.ipynb) | Do a monthly view, removing unintended bets or averaging three networks help? | Averaging does, confirmed (0.059); the others do not ([results](results/lesson10/RESULTS.md)) |
| [Freeze](notebooks/final_freeze.ipynb), [holdout](notebooks/final_holdout.ipynb) | Does it hold on 2024–2026? | The skill and the lead over the checklist are confirmed; the trading gain is not ([freeze](results/final_freeze/RESULTS.md), [holdout](results/final_holdout/RESULTS.md)) |

```
src/nmg/        models, training, evaluation, trading rules, the freeze and the live trader
notebooks/      one notebook per lesson, the freeze, the holdout and the weekly live run
docs/           the research log (every hypothesis, review and result, in order) and the methods
results/        each run's results, with a RESULTS.md summary
live/           the live paper-trading page and its append-only log
tests/          checks on every module
```

## Declaration of AI use

The code, notebooks and documents were written with Claude (Anthropic) working under my direction; commits co-authored by Claude are marked as such. The research questions, the decisions at each step, and the conclusions are mine.

## Licence

The code and documents are released under the MIT licence ([LICENSE](LICENSE)). No market data are included in this repository.
