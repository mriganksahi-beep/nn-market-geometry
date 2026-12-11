# Lesson 4: Information

*Companion to `notebooks/lesson4_information.ipynb`. Design pre-registered in `docs/PLAN.md` (11 December 2026).*

## 1. Why this lesson exists

Lessons 1–3 tried a linear model, a network, and hand-built geometry. All of them saw the same ten summaries of closing prices, and all of them landed in the same place (IC about 0.035–0.041). When different models agree on the same inputs, the limit is most likely the inputs. So this lesson changes the **information** and holds the question fixed: which stocks will do better than the others over the next five days?

It does not look for any particular pattern. It takes methods that have a published track record of finding cross-sectional predictive power and asks whether they work on India's most liquid stocks.

## 2. Three kinds of input

**The ten canonical features** (momentum, reversal, volatility, liquidity, distance from highs and moving averages) are the reference.

**Alpha158** is Microsoft Qlib's library of 158 daily price-volume features. It has three parts:
- *Candle shape (9).* Where today's close sat between the open, the high and the low. For example, KSFT = (2·close − high − low) / open is positive when the stock closed near its high.
- *Today's prices relative to the close (4):* open, high, low and VWAP.
- *29 rolling operators, each over 5, 10, 20, 30 and 60 days.* Trend slope and how well a straight line fits; the position of today's close within the period's range (RSV); quantiles; how long ago the high and low were set; the share of up days; gains as a share of all moves; correlation of price with volume; how unusual today's volume is; and more.

It was built by other people for Chinese stocks. That is its value here: nothing in it was shaped by anything we have found. Every operator was checked against a straightforward reference implementation, and a stock split leaves all 158 values unchanged.

**Raw sequences** (Alpha360-style) give the model each stock's last 60 daily bars directly: close, open, high, low, VWAP and volume, each relative to today's close (volume relative to today's volume). Nobody decides what to compute from them. The model has to learn its own features.

## 3. The models, and why they are compared in this order

| model | what it is |
|---|---|
| ridge-10 | a straight line through the ten features (lessons 1–3) |
| ridge-lib | a straight line through the 158 |
| lgbm-lib | **LightGBM**: hundreds of small decision trees, each fitted to the errors the earlier trees still make. A tree splits the stocks on one input at a time, so thresholds and interactions come naturally. It is the classical benchmark that has beaten most networks in this literature. It uses Qlib's published settings, not tuned by us. |
| mlp-lib | the lesson 1–2 network on the 158 |
| gru-seq | a **GRU** reading the 60 bars |

**How a GRU reads a price path.** It walks through the bars oldest first, carrying a running summary (32 numbers). At each new bar, two learned *gates* decide how much of the summary to keep and how much to replace with what the new bar shows. After the last bar, the summary becomes a score. The same weights read every stock, so it learns *kinds of path*, not facts about companies.

**The logic of the comparisons.** Q1 asks whether the extra information helps at all, first for a linear model (Q1a) and then for trees (Q1b). Q2 then asks whether a network reading raw history beats the *strongest classical model* on the library. A network that only beats ridge on ten features has proved nothing: it must beat what a careful non-neural researcher would already use.

## 4. Honesty devices in this lesson

- **Three primary tests, decided in advance, each widened for multiplicity:** 98.3% intervals instead of 95% (Bonferroni: 5% shared across three tests).
- **Same predictions, different universes.** Each model is trained once on the top 200, then also scored on the 100 most liquid stocks and on ranks 101–200. This shows where in the liquidity range any skill sits.
- **Portfolios after costs.** An IC turns into deciles held five days, with turnover and Indian trading costs charged on every name that enters or leaves. A significant IC that disappears after costs is not useful.
- **Checkpoints fingerprinted to the code.** After any code change, old models are never silently reloaded.
- **Dry runs on synthetic markets** where the answer is known. A *null* market has nothing planted, so nothing may be confirmed. In the *planted* markets, each test confirmed every real edge of about 0.009 IC or more, and missed edges of about 0.006 or less. That is roughly the resolution of this design.

## 5. Reading the interpretation section

For LightGBM, the notebook shows which Alpha158 families supply most of its splitting gain. For the GRU, it shuffles one part of the input across stocks (one field, such as the high, or one band of days, such as the last five) and measures how much IC is lost. In the planted dry run this pointed exactly at the planted inputs (the high and low over the last few days) and correctly gave volume nothing. These are descriptions of the models, not findings about the market. They become findings only if the model predicts and the pattern is stable across years (`docs/PLAN.md`, "What counts as an insight").
