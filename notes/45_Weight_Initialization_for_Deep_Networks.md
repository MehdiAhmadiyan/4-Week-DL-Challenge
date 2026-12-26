# Weight Initialization for Deep Networks

## 1. Core Intuition: Scaling Variance with Fan-In

For a single neuron computing a linear combination of $n$ inputs (ignoring bias for simplicity):

```math
z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n
```

If $n$ is large, summing many terms makes $z$ prone to growing very large unless each weight $w_i$ is correspondingly smaller. Choosing the variance of $W^{[l]}$ inversely proportional to the number of incoming units $n^{[l-1]}$ helps keep activations and gradients from exploding or vanishing too quickly across deep layers.

---

## 2. Common Initialization Schemes

| Activation / Reference | Variance of $W^{[l]}$ | Scaling Factor in NumPy |
| :--- | :--- | :--- |
| **ReLU** (He initialization) | $\frac{2}{n^{[l-1]}}$ | `np.random.randn(*shape) * np.sqrt(2 / n_prev)` |
| **$\tanh$** (Xavier initialization) | $\frac{1}{n^{[l-1]}}$ | `np.random.randn(*shape) * np.sqrt(1 / n_prev)` |
| **Alternative (Bengio et al.)** | $\frac{2}{n^{[l-1]} + n^{[l]}}$ | `np.random.randn(*shape) * np.sqrt(2 / (n_prev + n_curr))` |

---

## 3. Practical Guidelines

* **Default choice:** Use the He scaling ($\sqrt{2 / n^{[l-1]}}$) for ReLU networks, and Xavier scaling ($\sqrt{1 / n^{[l-1]}}$) for $\tanh$ networks when inputs/activations are roughly zero-mean and unit-variance.
* **Hyperparameter tuning:** A multiplier on the initialization variance can be treated as a hyperparameter, though it is typically lower priority than learning rate, architecture size, or regularization.
* **Not a complete cure:** Careful initialization significantly reduces vanishing/exploding gradients early in training, but very deep networks still benefit from modern optimization and normalization techniques.
