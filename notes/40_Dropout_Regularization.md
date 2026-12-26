# Dropout Regularization

## 1. Core Idea

**Dropout** is a regularization technique for reducing overfitting (high variance) by randomly dropping out (zeroing out) nodes—along with their incoming and outgoing connections—during each training step.

* On each pass (or training example/iteration), a coin-flip-like mask decides which hidden units remain active, training a smaller sub-network.
* Different iterations/examples drop out different subsets of units so the network cannot over-rely on any single feature or neuron.

---

## 2. Implementing Dropout ("Inverted Dropout")

The standard implementation is **inverted dropout**, illustrated for layer $l = 3$ with `keep_prob` (the probability of keeping a unit, e.g., `keep_prob = 0.8`, meaning a $0.2$ chance of dropping a unit):

```python
import numpy as np

keep_prob = 0.8
d3 = np.random.rand(a3.shape[0], a3.shape[1]) < keep_prob  # boolean mask matching a3
a3 = np.multiply(a3, d3)                                   # or: a3 *= d3
a3 /= keep_prob                                            # inverted dropout scaling
```

### Why Divide by `keep_prob`?
If a layer has $50$ units and `keep_prob = 0.8`, roughly $10$ units are zeroed out on average, reducing the expected value of the next layer's pre-activation $z^{[4]} = W^{[4]} a^{[3]} + b^{[4]}$ by about $20\%$. Dividing `a3` by `keep_prob` restores $\mathbb{E}[a^{[3]}]$ during training so no extra scaling adjustment is needed at test time.

* In NumPy, `d3` is a boolean array (`True`/`False`), which element-wise multiplication treats as `1`/`0`.
* The same mask `d[l]` applies consistently across the forward and backward passes for that layer on that iteration.
* Setting `keep_prob = 1.0` disables dropout.

---

## 3. Making Predictions at Test Time

At test time, **do not apply dropout** (no random masks and no dividing by `keep_prob`):

```math
z^{[1]} = W^{[1]} a^{[0]} + b^{[1]}, \qquad a^{[1]} = g^{[1]}(z^{[1]})
```

```math
z^{[2]} = W^{[2]} a^{[1]} + b^{[2]}, \qquad a^{[2]} = g^{[2]}(z^{[2]})
```

Continue through the final layer to compute $\hat{y}$. Avoiding random masks at test time prevents adding noise to predictions, while inverted dropout keeps activation scales aligned with training expectations.
