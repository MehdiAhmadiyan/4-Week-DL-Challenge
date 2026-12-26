# Why Regularization Reduces Overfitting

## 1. Intuition 1: Shrinking Weight Matrices Simplifies the Network

When you add L2 regularization (Frobenius norm penalty) to the cost function:

```math
J(W, b) = \frac{1}{m} \sum_{i=1}^{m} \mathcal{L}(\hat{y}^{(i)}, y^{(i)}) + \frac{\lambda}{2m} \sum_{l=1}^{L} \|W^{[l]}\|_F^2
```

increasing $\lambda$ penalizes large weights and pushes $W^{[l]}$ toward smaller magnitudes.

* **Common misconception:** A large $\lambda$ completely zeroes out hidden units, turning the network into a tiny graph.
* **What actually happens:** Hidden units are generally **not** completely eliminated; rather, their influence is attenuated so the overall network behaves like a simpler model—moving from a jagged **high-variance** boundary toward a smoother **"just right"** fit (and if $\lambda$ is extreme, toward **high bias**).

---

## 2. Intuition 2: Near-Linear Activation Regimes (The $\tanh$ Example)

Consider a network using $g(z) = \tanh(z)$:

* For small values of $z$ near $0$, $\tanh(z)$ is approximately **linear**; non-linearity only becomes strong when $|z|$ grows large.
* Because $z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$, smaller weights $W^{[l]}$ keep $z^{[l]}$ in a narrower range.
* If every layer operates mostly in a linear regime, the composed network approximates a much simpler, nearly linear function rather than a highly curved decision boundary capable of memorizing noise or isolated outliers.

---

## 3. Debugging Tip: Plot the Full Regularized Cost $J$

When verifying that gradient descent is working properly, plot cost $J$ against the number of iterations and confirm it **decreases monotonically** after each step.

* With L2 regularization, **include the regularization term in the plotted $J$**.
* Plotting only the unregularized loss average can show temporary non-monotonic bumps even when the full objective $J$ is decreasing as expected.
