# Understanding Dropout

## 1. Intuition: Spreading Out Weights

Beyond viewing dropout as training smaller sub-networks on each pass, a second intuition comes from a single neuron's perspective:

* Because random inputs can be dropped on any iteration, a unit cannot rely heavily on a single feature or upstream activation.
* As a result, weights are encouraged to spread out across inputs rather than concentrating on one connection.
* Formally, dropout acts somewhat like an **adaptive form of L2 regularization**, shrinking weight magnitudes in a way that depends on input/activation scales.

---

## 2. Layer-Specific `keep_prob` and Practical Usage

You do not have to use the same `keep_prob` in every layer:

* **Larger weight matrices (higher overfitting risk):** May use a smaller `keep_prob` (for example, `0.5` on a wide middle layer).
* **Smaller or less-prone layers:** Can use a higher `keep_prob` (for example, `0.7` or `0.9`).
* **No dropout on a layer:** Set `keep_prob = 1.0` (common for the output layer and often for the input layer, or only apply dropout to selected layers to avoid expanding the hyperparameter search space too much).
* **Computer vision context:** High input dimensionality makes overfitting common, so dropout is used frequently there—though if a model is not overfitting, adding dropout is unnecessary.

---

## 3. Debugging Caveat: Cost $J$ Is Not Well-Defined

A major practical drawback of dropout is that **the cost function $J$ is no longer cleanly defined or monotonically decreasing on every iteration**, because random masks alter the active sub-network.

* **Recommended workflow:** Temporarily disable dropout (`keep_prob = 1.0`), verify that $J$ decreases monotonically across gradient descent steps to confirm optimization and backpropagation are bug-free, and then re-enable dropout.
