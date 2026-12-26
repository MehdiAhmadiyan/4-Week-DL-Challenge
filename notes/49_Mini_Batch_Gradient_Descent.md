# Mini-Batch Gradient Descent

## 1. Why Mini-Batch Gradient Descent?

Vectorization speeds up computation across $m$ training examples, but when $m$ is very large (e.g., $5{,}000{,}000$ or $50{,}000{,}000$), **batch gradient descent** must process the entire dataset before taking even a single parameter update. **Mini-batch gradient descent** splits $(X, Y)$ into smaller subsets called mini-batches so updates can start much sooner.

---

## 2. Notation and Matrix Shapes

For a dataset with $X \in \mathbb{R}^{n_x \times m}$ and $Y \in \mathbb{R}^{1 \times m}$:

* $x^{(i)}$: $i$-th training example
* $z^{[l]}$: pre-activation at layer $l$
* $(X^{\{t\}}, Y^{\{t\}})$: $t$-th mini-batch

With $m = 5{,}000{,}000$ divided into $5{,}000$ mini-batches of $1{,}000$ examples each:

* $X^{\{1\}}, X^{\{2\}}, \dots, X^{\{5000\}}$ each have shape $(n_x, 1000)$
* $Y^{\{1\}}, Y^{\{2\}}, \dots, Y^{\{5000\}}$ each have shape $(1, 1000)$

---

## 3. Algorithm (One Epoch)

For each mini-batch $t = 1, \dots, 5000$:

1. **Forward propagation on $(X^{\{t\}}, Y^{\{t\}})$:**

```math
\begin{aligned}
Z^{[1]} &= W^{[1]} X^{\{t\}} + b^{[1]}, \quad A^{[1]} = g^{[1]}(Z^{[1]}) \\
&\;\;\vdots \\
A^{[L]} &= g^{[L]}(Z^{[L]})
\end{aligned}
```

2. **Mini-batch cost (with optional L2 regularization):**

```math
J^{\{t\}} = \frac{1}{1000} \sum_{i=1}^{1000} \mathcal{L}(\hat{y}^{(i)}, y^{(i)}) + \frac{\lambda}{2 \cdot 1000} \sum_{l=1}^{L} \|W^{[l]}\|_F^2
```

3. **Backpropagation and parameter update:** Compute gradients with respect to $J^{\{t\}}$ using $(X^{\{t\}}, Y^{\{t\}})$, then update:

```math
W^{[l]} := W^{[l]} - \alpha \, dW^{[l]}, \qquad b^{[l]} := b^{[l]} - \alpha \, db^{[l]}
```

---

## 4. Epochs vs. Steps

An **epoch** is a single pass through the entire training set:

* **Batch gradient descent:** $1$ epoch $= 1$ gradient descent step.
* **Mini-batch gradient descent** (with $5{,}000$ mini-batches): $1$ epoch $= 5{,}000$ gradient descent steps.

Training loops repeat over multiple epochs until convergence or approximate convergence.
