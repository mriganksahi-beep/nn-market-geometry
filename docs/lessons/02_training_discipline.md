# Lesson 2: Training discipline

*Companion to `notebooks/lesson2_training_discipline.ipynb`.*

Lesson 1 built a network that ranks stocks about as well as ridge. This lesson asks how far its training and its explanations can be trusted, and fixes what cannot.

## 1. Overfitting: memorising instead of learning

A network with 1,441 weights can fit far more than the faint, repeatable pattern in stock returns. It can also fit the particular noise of its training years: which stocks happened to jump in March 2015, say. That noise never repeats, so whatever the network learns from it is useless on new days.

The symptom is a widening gap: IC keeps rising on the days the network trains on while it stalls or falls on days it has never seen. Part A of the notebook makes the gap appear on purpose, by removing the brakes.

The brakes are:

- **Capacity.** Fewer neurons means fewer ways to memorise.
- **Dropout.** Each training step switches off a random share of neurons, so no single neuron can hold a memorised quirk; the network has to spread what it knows.
- **Weight decay.** Every weight is pulled slightly towards zero at every step. A weight survives only if the data keep pushing it away from zero, which noise does not do consistently.

Too many brakes cause the opposite failure, underfitting: the network cannot even learn the repeatable pattern. The right setting sits between, and finding it is a matter of evidence, not taste.

## 2. The yardstick is noisy too

Early stopping watches IC on a 126-day validation block and keeps the best epoch. That only works if the yardstick is precise enough to tell epochs apart.

With about 100 stocks, one day's IC has a standard deviation of roughly 0.15–0.20. The mean of 126 days has a standard error of about 0.15 / √126 ≈ 0.013, and more than that, because overlapping 5-day returns make neighbouring days alike. In lesson 1's learning curves, validation IC moved by about a hundredth from epoch to epoch, which is the same size as that standard error. If so, early stopping was picking the luckiest epoch rather than the best one. Part B measures whether that is true on the real data.

The general point: **any choice made by looking at a noisy score is partly a choice of noise.** The fix is to make the score less noisy before choosing.

## 3. Choosing with more evidence

The new recipe chooses the number of epochs once per test year, from six validation curves instead of one: three different validation blocks (the half-year before the test year, and the half-years before each of the two previous years), each with two networks. Their average curve is smoothed and its peak sets the epoch count. Every block lies before the test year, so the choice uses no information the model could not have had.

This is the same idea as inner cross-validation: tune on data inside the training period, in several pieces, and leave the test period untouched.

## 4. Ensembles: averaging away each network's private noise

Two networks trained on identical data from different random starting weights end up with different weights and somewhat different scores. Part of what each learns is common (the repeatable pattern) and part is private (where its random start led it). Averaging N networks keeps the common part and shrinks the private part: if the private errors were independent, their variance would fall by a factor of N.

So ensembles make scores more *reliable* (two independent ensembles agree more as they grow, which Part C measures) but cannot make them more *informative*. An ensemble's IC rises a little at most; it cannot find signal that no single network sees.

## 5. Asking about stocks that exist

Lesson 1 asked: what happens to the score if a stock's traded value moves from lowest to highest while every other feature stays at the median? But traded value and illiquidity move almost in opposite lockstep. A stock with the highest traded value and median illiquidity does not exist, and the network's answer about it is a guess outside anything it was trained on.

**Accumulated local effects (ALE)** ask a narrower, answerable question. Take real stocks whose traded value sits in a narrow band. Nudge each one's traded value from the bottom of the band to the top, leaving its other features as they actually are, and average the change in score. Do this band by band and add the changes up. Every question is asked about stocks that exist, moved only slightly.

The two-feature version measures pure interaction (what the two features do together beyond what each does alone) cell by cell on a grid, and leaves a cell blank when too few stocks live there. Blank corners are information: they show where the market has no stocks to learn from.

## 6. When is a pattern in a network real?

A network will always show interaction patterns; the question is whether they belong to the market or to the network. Part E asks of every feature pair:

1. **Does it recur?** Its map, from the networks trained for each test year, must resemble the average of the other years.
2. **Is it big enough to matter?** At least a tenth of a cross-sectional standard deviation of the score.

The second condition was added after the synthetic dry run, before any real-data run. With one interaction planted, shape agreement alone passed 33 of 45 pairs: networks draw small, consistent interaction-like shapes every year because of how they are built. Only size separated the planted interaction (0.25) from the artefacts (at most 0.09). This is the reason for dry runs: a test checked on data where the truth is known.

Even a pair that passes is a *description* of how the network scores stocks. It becomes an insight about the market only if a model that uses it predicts better out of sample, which these networks so far do not.

## 7. What carries forward

If the new recipe does not lose IC (the rule is fixed in the notebook before running), lessons 3–7 use it: epochs chosen on three inner blocks, 20 networks averaged, ALE for every probe, and the recurrence-and-size rule for every pattern read from inside a network.
