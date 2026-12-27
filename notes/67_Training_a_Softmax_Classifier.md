# Training a Softmax Classifier

## 1. Understanding Softmax vs. Hard Max

Given the output-layer logits $z^{[L]} \in \mathbb{R}^{C \times 1}$, the Softmax activation computes $t = e^{z^{[L]}}$ element-wise and normalizes across classes:

```math
a^{[L]} = g^{[L]}(z^{[L]}) = \frac{t}{\sum_{j=1}^{C} t_j}
```

* **Hard max:** Sets the entry at the largest logit to $1$ and all others to $0$ (e.g., $[1, 0, 0, 0]^T$).
* **Softmax:** Produces a smooth probability distribution over all $C$ classes (e.g., $[0.842, 0.042, 0.002, 0.114]^T$ for $z^{[L]} = [5, 2, -1, 3]^T$).
* **Binary special case ($C = 2$):** Softmax reduces to logistic regression because the two probabilities must sum to $1$, making one entry redundant.

---

## 2. Loss Function and Vectorized Cost

For a single example with one-hot target $y \in \mathbb{R}^{C \times 1}$ and predicted probabilities $\hat{y} = a^{[L]} \in \mathbb{R}^{C \times 1}$:

```math
L(\hat{y}, y) = -\sum_{j=1}^{C} y_j \log \hat{y}_j
```

If the true class is $c$ (so $y_c = 1$ and all other $y_j = 0$), this simplifies to $L(\hat{y}, y) = -\log \hat{y}_c$, pushing the model to maximize $\hat{y}_c$.

Across $m$ examples, the cost is:

```math
J(W^{[1]}, b^{[1]}, \dots) = \frac{1}{m} \sum_{i=1}^{m} L(\hat{y}^{(i)}, y^{(i)})
```

In vectorized form, both $Y$ and $\hat{Y}$ have shape $(C, m)$ with examples stacked horizontally.

---

## 3. Backpropagation Initialization

With Softmax at layer $L$ and cross-entropy loss, backpropagation starts with:

```math
dz^{[L]} = \hat{y} - y
```

where $dz^{[L]}$ has shape $(C, m)$ across a batch (or $(C, 1)$ for a single example). In modern deep learning frameworks, defining the forward pass and loss lets automatic differentiation handle the backward gradients automatically.
