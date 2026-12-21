# Can neural networks read the Indian stock market?

### Ranking skill, trading costs, and a single test on unseen years

*Mrigank Shekhar Sahi · Working paper, December 2026 · Research carried out independently, in my own time, in Gurgaon*

**[Live paper-trading record →](live/README.md)** · [Methods](docs/METHODS.md) · [Research log](docs/PLAN.md) · [Data notice](DATA_NOTICE.md)

---

## Summary

This project asks whether neural networks can rank India's most traded stocks by their return over the following week, and whether that skill survives the cost of trading on it. The ideas were developed on the years 2016 to 2023, one question at a time, with each test written down before it was run. The years 2024 to 2026 were kept sealed and used once, at the end, to test the final result.

Two claims survived that test. A network that reads both a stock's recent price chart and a short checklist of its basic characteristics ranks next week's returns with real skill on years it never saw, and it ranks them better than the checklist alone. A third claim did not survive: that a patient, cost-aware way of trading this skill earns more than a simpler one. The gain pointed the right way, but three years were too few to tell it apart from luck, and no version of the strategy was shown to beat the market after costs.

The argument of the project is about where predictive power comes from. Making the network more flexible or more elaborate added nothing that lasted. What lasted was a genuinely different view of each stock: its raw price chart, read alongside the checklist.

---

## 1. The question

A stock's price over the next week is mostly noise. Still, decades of research suggest that a small part of it can be anticipated from what is already visible: how the price has moved, how much the stock trades, and how volatile it has been. The standard way to use this information is a short checklist of such characteristics, combined as a weighted sum.

A neural network can, in principle, do more. It can read the raw price history instead of a pre-computed summary, find characteristics that matter only in combination, and learn how stocks influence one another. The question is whether these abilities produce better predictions on data the network has not seen, or whether they mainly let it memorise noise. India's large stocks are a good place to ask, because the market is large and actively traded but has received far less of this kind of study than the United States.

## 2. How each idea is judged

**The stocks.** The data are built from public NSE sources by a companion repository, [india-ml-vs-factors](https://github.com/mriganksahi-beep/india-ml-vs-factors): daily prices for every listed company since 2010, adjusted for splits and bonuses, together with the Nifty 500 membership as it stood on each day. Using each day's membership, rather than today's list, matters, because today's list contains only the survivors, and a model tested on survivors looks better than it is. From the Nifty 500 I keep the 200 stocks with the highest value traded, which are the easiest to buy and sell. These 200 stocks are the *universe*, and their equal-weighted average is the benchmark for every portfolio in this study.

**The yardstick.** Each day, every model ranks the universe by its expected return over the next five trading days. I compare this ranking with the ranking of the returns that actually followed, using a rank correlation. A value of zero means no skill and a value of one means a perfect ranking. In published research, values of a few hundredths are already regarded as useful: the ranking is right only slightly more often than not, but across hundreds of stocks and hundreds of weeks the small advantage adds up.

**The discipline.** The model for each year is trained only on the years before it, so that it never sees the period on which it is judged. Before any code was run, each lesson's hypotheses and the exact rule for calling a result confirmed were written in the [research log](docs/PLAN.md). Every lesson was first run on artificial data with known answers, and from the third lesson on, the code was reviewed independently before it touched real data. The years 2024 to 2026 were not looked at until the very end. The [methods appendix](docs/METHODS.md) gives the details.

## 3. Flexibility alone does not help

The first question was the simplest. If a network and a weighted sum are given the same ten characteristics (among them momentum, volatility, the size of recent moves and liquidity), does the network's flexibility let it rank better?

It did not. In lesson 1 the two models tied, with rank correlations of 0.038 and 0.035. The figure below shows why. When each characteristic is varied on its own, the network's response (blue) is almost a straight line, just like the weighted sum's (orange); where the two differ, the network has simply learnt to rely less on a characteristic. The flexibility was available but unused.

![How the network and the weighted sum respond to each characteristic](results/lesson1/response_curves.png)

*Each panel varies one of the ten characteristics from its lowest to its highest value across the stocks of a day, holding the others at their middle value, and shows how the predicted score moves. The names are short labels for the characteristics; they are defined in the [methods appendix](docs/METHODS.md).*

Two further lessons tested whether the flexibility might pay off in a less obvious way. Lesson 2 looked for combinations of characteristics that the network might exploit and found none that held up. Lesson 3 gave the network a richer picture of the market, placing stocks on a map according to how alike their returns behave. The map is meaningful (banks cluster together, as do software and metal companies), but it added nothing to the ten characteristics.

![Stocks placed on a map by how alike their returns behave](results/lesson3/lens_market_map.png)

*Each point is a stock, placed so that stocks whose returns, net of the market's, moved together over the preceding year sit close together; the three panels show the map at the end of 2016, 2019 and 2023; colours mark industries.*

The conclusion of these three lessons was clear. Given the same information, extra flexibility buys nothing, so if a network is to help, it must be given something new.

## 4. A different view of each stock does help

Lesson 4 offered two kinds of new information. The first was a published library of 158 engineered characteristics, a larger version of the checklist. It did not help; if anything, predictions were slightly worse, probably because most of the extra characteristics add noise. The second was the raw sixty-day chart of each stock's prices and volumes, read by a recurrent network (a network that reads a sequence one day at a time and keeps a running summary of what it has seen).

The chart reader matched the checklist, but it did so by a different route: its rankings were only modestly correlated with the checklist's. Two views that are each useful and only partly alike should combine well, and they did. Averaging the two raised the rank correlation from 0.046 to 0.053, a confirmed improvement over the checklist, and a single network that reads both reached 0.055. This combination of two different views of the same stock is the gain that later held on the sealed years.

![Ranking skill of each idea in the development years](docs/figures/skill_by_idea.png)

*Average daily rank correlation over 2016–2023 for the 200 most traded stocks. The dashed line marks the checklist.*

A gain is more trustworthy when it can be explained, so lesson 8 asked what the chart reader actually sees. It replaced the network with a transparent mathematical summary of the chart, whose terms can be read in words. This summary came close to the network's skill (0.043 against 0.047) and showed what the chart mostly conveys: calmer stocks tend to do better, as do stocks that have held a steady upward path, while bursts of trading on volatile days tend to precede weaker returns. Lesson 10 found the same tendency from another angle. About 30% of the network's daily ranking is explained by a few broad preferences, above all for calmer and less market-sensitive stocks. Removing these preferences lowered the skill without improving the return earned for each unit of risk, which suggests that they are part of the signal rather than an accident.

## 5. Refinements add little that lasts

With a two-view network in hand, the next lessons asked whether more elaborate versions of it would do better. Each was a reasonable idea, and each was tested against the network it tried to improve.

- **Relations between stocks (lessons 5 and 5b).** If stocks influence one another, a network that listens to a stock's peers (stocks that move with it or ahead of it, its industry, its business group, and overseas markets) should do better. The best version reached 0.059, but its improvement over the same network without peers could not be told apart from chance. The network learnt sensible links to overseas markets, but by the time a trade could be placed, Indian prices had already absorbed them.
- **The state of the market (lesson 6).** A gate that read the market's condition and decided how much to trust each view did no better than a fixed blend. Seven years of predictions appear to be too few to learn when to switch.
- **More examples (lesson 7).** Training on all Nifty 500 members, about two and a half times as many stocks, raised the rank correlation to 0.058, but the improvement fell just short of the bar set in advance.
- **Averaging (lesson 10).** Averaging three differently built networks gave a small but confirmed improvement in development, to 0.059. This average became the final signal.

These refinements are visible in the lower part of the figure above. They moved the rank correlation by a few thousandths, which is within the range of chance for any one of them, and, as section 7 shows, none of these gains reappeared in the sealed years.

## 6. Skill is not yet money

A ranking is not yet a return. The obvious way to use one is to rebuild, every week, a portfolio of the top-ranked stocks, but each purchase and sale costs between 0.18% and 0.53% of its value, depending on how easily the stock trades. Rebuilding the portfolio weekly loses about as much to these costs as the ranking earns, as the left-hand bars of the figure below show.

Lesson 9 therefore asked how to trade less without giving up the skill, and tested two remedies. The first is a *no-trade band*: buy only the very best-ranked stocks, but keep holding them until they fall well down the ranking, with extra patience for stocks that are expensive to trade. It cut costs by more than half and improved the return after costs by about 6% a year, a confirmed result. The second retrains the network's final layer to maximise the return after costs, rather than ranking accuracy, so that the model itself learns to prefer stable, cheap-to-hold positions. It reached a similar place by a different route.

![Returns before costs, costs paid and returns after costs](docs/figures/costs.png)

*Annual return over the equal-weighted universe. The left panel shows the development years and the right panel the sealed years, which section 7 discusses.*

## 7. The test on unseen years

After the tenth lesson the specification was frozen: the average of three networks as the signal, and the no-trade band, with its rule fixed on 2016–2023, as the way to trade it. Before opening the sealed years, I recorded how likely each test was to succeed if the effect were real. The test of skill had a 97% chance; the other two were close to coin flips, because three years is a short time in which to measure a small edge. The sealed years were then opened once, with every model retrained by exactly the development recipe.

| | Question | Result on 2024–2026 | In development | Verdict |
|---|---|---|---|---|
| **F1** | Does the network rank stocks with skill? | 0.053 (0.016 to 0.084) | 0.059 | **Confirmed** |
| **F2** | Does it rank them better than the checklist? | +0.014 (0.001 to 0.026) | +0.014 | **Confirmed** |
| **F3** | Does the no-trade band earn more than the simple weekly portfolio, after costs? | +4.1% a year (−0.9% to +9.8%) | +6.7% a year | Not confirmed |

*The ranges are stricter than usual (98.3% rather than 95%) because three tests were run at once. Full results: [holdout](results/final_holdout/RESULTS.md).*

The skill held. It was present in each of the three years, among the 100 most traded stocks as well as the next hundred, and it vanished, as it should, when the rankings were shuffled. The network's lead over the checklist matched its development value almost exactly, although that test was expected to fail about half the time.

![Ranking skill of the checklist and the frozen network, by period](docs/figures/unseen_years.png)

The trading result is weaker, as the right-hand panel of the figure in section 6 shows. The no-trade band again cut costs sharply, by about two-thirds, but its concentrated book of ten stocks also earned less before costs than the broader portfolio, and the net improvement could not be separated from luck. No version of the strategy was shown to beat the universe after costs. The most promising was the network retrained on the return after costs, which was the only version ahead of the universe (+3.5% a year); but it was one of four tests named in advance as secondary and judged together at a stricter bar, and at that bar it too falls short. Finally, the refinements of section 5 did not reappear: the three averaged networks were almost interchangeable in the sealed years.

## 8. What this shows, and what it does not

The central result is that the ranking skill is real. A network that reads a stock's chart and its basic characteristics together ranks India's most traded stocks better than chance, and better than the classic checklist, on years it never saw. Its sources are, for the most part, understandable: a preference for calmer stocks, a reading of the trend, and a reading of how trading activity has behaved.

What it does not show is a way to make money. The edge is real but small and short-lived, so its value depends almost entirely on how it is traded. Trading less clearly helps, but three years were not enough to confirm by how much. Two warnings also belong here. First, many ideas were tried on the same eight years, and once that search is allowed for, the development results alone do not establish that the best strategy is more than the luckiest of many draws; the fading of the development-only gains in the sealed years is consistent with that warning. Second, the skill was weaker in 2026 than before, and a single year cannot tell whether this is noise or the beginning of decay.

The broader lesson concerns where predictive power comes from. Attempts to make the network cleverer (combinations of characteristics, geometry, attention to peers, switching between regimes) added nothing that lasted, and neither did more information of the same kind. What lasted was a different view of each stock. With data this noisy, a model can learn only what is repeated many times, and what it lacks is new information, not flexibility.

Because the sealed years have now been used, any further test on them would be shaped by knowing what they contain. The trading questions they left open are therefore being answered on data that did not exist when the strategy was fixed: the frozen strategy and its three closest alternatives trade on paper every week, and their record is published here.

**[Live paper-trading record →](live/README.md)**

## 9. Limitations

- **Costs are modelled, not observed.** Each trade pays a cost set by how easily the stock trades, from 0.18% to 0.53% of its value per purchase or sale. The no-trade band's advantage grew when these costs were doubled, which is reassuring, but a particular investor's real costs may differ.
- **Returns exclude dividends.** This understates high-yield stocks by roughly one to two percent a year. Because every result is measured against the universe, the effect on each strategy depends on its yield relative to the universe; it probably understates the calmer stocks these models favour.
- **Capacity is modest.** Part of the edge lies in less traded stocks, and a rough estimate puts the strategy's capacity at about ₹170 crore before its own trading would move prices.

---

## Reproducing this work

Every notebook runs in Google Colab: open it from GitHub (File → Open notebook → GitHub → `mriganksahi-beep/nn-market-geometry`) and choose Runtime → Run all. The first cell fetches this repository and the data layer. The market data are built by the data layer's scripts and are not distributed here (see the [data notice](DATA_NOTICE.md)). The tests run with `pytest`, and the summary figures are drawn by `scripts/make_figures.py` from the results files.

| Lesson | Question | Result |
|---|---|---|
| [1](notebooks/lesson1_mlp.ipynb) | Does a network beat a weighted sum of the same ten characteristics? | A tie: 0.038 against 0.035 ([results](results/lesson1/RESULTS.md)) |
| [2](notebooks/lesson2_training_discipline.ipynb), [2b](notebooks/lesson2b_interaction_test.ipynb) | Does the network exploit combinations of characteristics? | None that held up |
| [3](notebooks/lesson3_geometry.ipynb), [3b](notebooks/lesson3b_compression_reversal.ipynb) | Does a map of the market add information? | No ([results](results/lesson3/RESULTS.md)) |
| [4](notebooks/lesson4_information.ipynb) | Do a large library of characteristics or the raw chart help? | The library does not (0.039); the chart matches the checklist by a different route (0.047) ([results](results/lesson4/RESULTS.md)) |
| [4b](notebooks/lesson4b_combine_and_trade.ipynb), [4c](notebooks/lesson4c_hybrid.ipynb) | Does combining the chart and the checklist help? | Yes, against the checklist (0.053, confirmed); one network reading both, 0.055 ([results](results/lesson4c/RESULTS.md)) |
| [5](notebooks/lesson5_relations.ipynb), [5b](notebooks/lesson5b_smarter_relations.ipynb) | Do peers, business groups and overseas markets help? | 0.059, not distinguishable from chance ([results](results/lesson5b/RESULTS.md)) |
| [6](notebooks/lesson6_market_state.ipynb) | Does reading the market's state help? | No ([results](results/lesson6/RESULTS.md)) |
| [7](notebooks/lesson7_more_stocks.ipynb) | Do more stocks to learn from help? | 0.058, just short of the bar ([results](results/lesson7/RESULTS.md)) |
| [8](notebooks/lesson8_signatures.ipynb) | What does the chart reader see? | Calm, trend and bursts of trading; a transparent summary nearly matches it ([results](results/lesson8/RESULTS.md)) |
| [9](notebooks/lesson9_trade_smarter.ipynb) | Can the skill be traded after costs? | The no-trade band adds about 6% a year over weekly rebuilding, confirmed ([results](results/lesson9/RESULTS.md)) |
| [10](notebooks/lesson10_last_arrangements.ipynb) | Do a monthly view, removing broad preferences or averaging three networks help? | Averaging does, confirmed (0.059); the others do not ([results](results/lesson10/RESULTS.md)) |
| [Freeze](notebooks/final_freeze.ipynb), [holdout](notebooks/final_holdout.ipynb) | Does it hold on 2024–2026? | The skill and the lead over the checklist are confirmed; the trading gain is not ([freeze](results/final_freeze/RESULTS.md), [holdout](results/final_holdout/RESULTS.md)) |

```
src/nmg/        models, training, evaluation and trading rules
notebooks/      one notebook per lesson, the freeze and the holdout
docs/           the research log (every hypothesis, review and result, in order), the methods and the figures
results/        each run's results, with a RESULTS.md summary
live/           the live paper-trading record
tests/          checks on every module
```

## Declaration of AI use

The code, notebooks and documents were written with Claude (Anthropic) working under my direction; commits co-authored by Claude are marked as such. The research questions, the decisions at each step and the conclusions are mine.

## Licence

The code and documents are released under the MIT licence ([LICENSE](LICENSE)). No market data are included in this repository.
