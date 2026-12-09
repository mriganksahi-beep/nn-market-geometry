# Lesson 1: What a neural network actually is

*Companion to `notebooks/lesson1_mlp.ipynb`.*

## 1. You have already built one

A ridge model takes a stock's 10 features on a given day and produces a score:

> score = w₁·mom_12_1 + w₂·rev_1m + … + w₁₀·ma_200 + b

That is a neural network with no hidden layers: inputs, one weighted sum, one output. Everything that follows adds two ideas to it.

## 2. The neuron: a weighted sum, then a bend

A neuron does what ridge does and then passes the result through a simple nonlinear function. The usual one is ReLU: keep the number if it is positive, otherwise output zero.

> h = ReLU(w·x + b)

The bend is what makes "only when" rules possible. Suppose short-term reversal works only in less liquid stocks. A linear model can only add effects up. A single neuron can express the condition:

> h = ReLU(reversal_rank − liquidity_rank)

This is positive only when reversal is strong *and* liquidity is weak. Nobody writes the rule; training finds weights that create it, if the pattern exists in the data. The lesson's dry run plants exactly this rule in synthetic data and checks that the network recovers it.

## 3. Layers: neurons become learned factors

Put 32 neurons side by side and each learns its own detector. That is a hidden layer. A second layer combines the detectors into the final score:

```
10 features → [32 neurons] → [32 neurons] → 1 score
```

This is a multilayer perceptron (MLP). One useful reading: the hidden layer is a set of factors the model invents for itself, and the output layer is a factor model built on them. The notebook's neuron table checks which inputs each invented factor tracks and whether it predicts on its own.

## 4. The loss decides what "good" means

The network needs a single number that says how wrong it is. Squared error on returns is the textbook choice and a poor one here: daily returns are mostly noise, and the goal is to rank stocks, not forecast the size of their returns. The loss is computed one day at a time:

> loss on day t = − correlation(scores of all stocks that day, their Gaussian-ranked 5-day returns)

Correlation ignores the scale of returns and the direction of the whole market (both sides are demeaned within the day), weights calm and turbulent days equally, and matches the IC used to judge every model. One trading day is one training example.

**Why not Spearman directly?** Spearman ranks the scores, and a rank has no usable gradient: nudging a weight slightly either changes no rank (gradient zero) or swaps two (a jump). So only the target is ranked (it is data, and needs no gradient) and the scores stay continuous. The result is almost Spearman, and trainable.

## 5. How it learns: gradient descent and backpropagation

1. Start with random weights.
2. Feed in a batch of days and compute the loss.
3. For each weight, ask: if it moved slightly, would the loss rise or fall? That sensitivity is the gradient.
4. Move every weight a small step downhill. The step size is the learning rate.
5. Repeat over all training days; one full pass is an epoch.

Backpropagation is the chain rule applied efficiently: it works backward from the loss through each layer and gives every weight its share of the blame. PyTorch does it in `loss.backward()`.

## 6. The real problem in finance: overfitting

The lesson's MLP has about 1,400 weights. The signal is tiny: an IC of 0.05 means about 99.75% of the cross-sectional variation in returns is unexplained. A network will memorise the noise of its training years and predict nothing afterwards unless restrained:

- **Small networks.** Few neurons, few layers.
- **Weight decay.** A penalty on large weights, the same idea as ridge's.
- **Dropout.** Neurons are switched off at random during training, so no single one can memorise.
- **Early stopping.** Training stops when validation IC stops improving.
- **Ensembles.** Five networks from different random starts are averaged; their individual noise partly cancels.

The learning curves in the notebook show overfitting directly: IC on training days keeps rising after IC on the validation block has peaked.

## 7. Architecture is a hypothesis about the market

Every design builds in an assumption (an *inductive bias*):

| Design | Assumption |
|---|---|
| MLP | Each stock can be scored from its own features alone |
| Graph layer (lesson 4) | A stock is influenced by its peers' moves |
| Recurrent layer (lesson 5) | The order of recent days matters, not just today |
| Unit-sphere embedding (lesson 3) | A stock's behaviour is a direction; similarity is an angle |

The hypersphere model is a specific claim about how the market is organised, written as a network. Building it one piece at a time, and keeping a piece only if it improves out-of-sample prediction, turns the network into a way of testing claims about the market.
