# Lesson 3: Stocks as points on a sphere

*Companion to `notebooks/lesson3_geometry.ipynb`. No neural network in this lesson: it builds the geometry that later networks will use, and asks whether that geometry carries information on its own.*

## 1. Why this lesson exists

Lessons 1–2b established that ten numbers describing a stock on its own hold some information about next week's relative return, and that a straight line already captures all of it. A network's flexibility found nothing more. If a network is to add anything, it must be given information that a stock's own features do not contain. The most obvious candidate is **the stock's position relative to the others**: who it moves with, and whether it is behaving like them this week.

## 2. Residual returns: taking the market out

On most days, most stocks rise or fall together because the whole market moves. That shared movement says nothing about which stock will do *better than the others*, and it swamps everything else. So each stock's daily return is first cleaned of the market:

> residual return = return − beta × market return

The market is the equal-weighted return of the day's Nifty 500 members; beta is the stock's sensitivity to it over the last year. What is left is the part of the move that belongs to the stock (and to its industry).

The **own move** `z5` is the sum of the last five residual returns, divided by the stock's usual residual volatility. A `z5` of +2 means "this stock outperformed the market this week by twice what it typically does".

## 3. A stock is a point; an angle is a correlation

Take one stock's residual returns over the last 250 days. Subtract their average and divide by their standard deviation, then scale the 250 numbers so that, treated as a vector, it has length one. The stock is now a **point on a sphere** in 250 dimensions.

The dot product of two such points equals the correlation of the two stocks' residual returns. Since both points have length one, that dot product is the cosine of the angle between them:

> cos(angle between stock A and stock B) = correlation of their residual returns

So stocks that move together are close on the sphere (small angle, correlation near 1), unrelated stocks sit at right angles (correlation 0), and opposite stocks sit far apart. The notebook checks this identity numerically on two real stocks.

This is the core idea of an **embedding**: turning an object (here, a stock's behaviour) into a point in a space where distance means similarity. Every neural network in later lessons will produce embeddings of this kind; the difference is that a network learns what the space should be, while here it is defined by hand.

## 4. Four spheres, four time scales

The same construction over different windows gives different views of the market:

| Anchor | Window | What it captures |
|---|---|---|
| 3 months | 63 days | who the stock moves with now (noisy: a correlation from 63 days has a standard error of about 0.13) |
| 1 year | 250 days | its recent structural peers |
| 2 years | 500 days | slower structure |
| 3 years | 750 days | where it has long belonged |

In each sphere, a stock's **15 nearest points are its peers**, weighted by how strongly they correlate with it. These are the **anchor graphs**. They are rebuilt every week from past data only.

## 5. The quantities tested

- **Peer move:** what the stock's peers did this week (their weighted average `z5`).
- **Dislocation:** the stock's own move minus its peers' move. "The banks rose; this bank fell."
- **Migration:** how different the stock's 3-month peers are from its 3-year peers (0 = same set, 1 = no overlap).
- **Twist:** how much less the stock now moves with its long-run peers.
- **Compression:** the average correlation across all stocks. When it is high, everything moves together and individual behaviour matters less.

Why dislocation might predict: part of a stock's weekly move is shared with its peers (industry news, which tends not to reverse) and part is its own (often order flow, which tends to reverse). Subtracting the peers' move removes the shared part and leaves a cleaner measure of the part that might reverse. Research on US stocks has found that reversal measured relative to industry peers is stronger than raw reversal; whether that holds among India's most liquid stocks is the question.

Why migration might matter: if a stock's neighbourhood is stable, a dislocation is probably temporary and should snap back. If its neighbourhood is shifting (it is being re-rated into a new group), the "dislocation" may be the first sign of a lasting move. This is the central claim of the project's hypersphere idea, tested as P2.

## 6. Why the market alone is removed, not statistical factors

An alternative is to remove the top few principal components of returns (the main statistical factors) as well as the market. That was considered and rejected for the main design. In Indian large caps, much of what makes two stocks peers *is* shared industry movement, which the top factors capture; removing it would thin out the peer structure the lesson relies on. And dislocation already subtracts the peers' shared move. So principal components are used here as a **lens** to look at the market, not as a filter.

## 7. The lens

Four descriptive views, none of which feeds any prediction:

1. **Do correlation peers recover industries?** The geometry is never told any industry, so if a stock's peers mostly share its NSE industry, the geometry is measuring something real.
2. **The market's main statistical factors:** how much variance each explains, which stocks sit at each end, and how stable each factor is from year to year. Expect the first (the market) to be very stable and the fourth and fifth much less so.
3. **A map of the sphere:** multidimensional scaling places stocks in 2D so that distances best preserve the chords between their points on the sphere. Industries should form clusters.
4. **The largest migrations each year**, by name, to be read against what is known about those companies.

## 8. How to read the verdicts

- **P1 has limited power.** In the dry run, a planted gain of about 0.012 IC was not detected at 95%, because both models' ICs swing from year to year. A "no evidence" verdict means "no gain larger than roughly 0.013–0.015", not "no gain".
- **P2 is the project's central claim** in its simplest form. If it fails here, it may still hold in a learned geometry (lessons 4–7), but the burden of proof rises.
- **The secondary questions** are several tests at once; any one of them can come out positive by chance. They describe; P1 and P2 decide.
