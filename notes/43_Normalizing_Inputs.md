# Normalizing Inputs

## 1. Two-Step Normalization Procedure

Normalizing input features is a standard preprocessing step that accelerates neural network training. Given $m$ training examples $x^{(1)}, x^{(2)}, \dots, x^{(m)} \in \mathbb{R}^{n_x}$:

1. **Subtract the mean (zero-centering):**

```math
\mu = \frac{1}{m} \sum_{i=1}^{m} x^{(i)}, \qquad x^{(i)} := x^{(i)} - \mu
```

2. **Normalize variances (unit variance):**

```math
\sigma^2 = \frac{1}{m} \sum_{i=1}^{m} \left(x^{(i)}\right)^2 \quad (\text{element-wise}), \qquad x^{(i)} := \frac{x^{(i)}}{\sigma}
```

### Applying the Same Parameters to Dev and Test Sets
Always normalize dev and test examples using the **exact same $\mu$ and $\sigma^2$ computed from the training set**, rather than recomputing statistics separately on evaluation splits. Both sets must undergo the identical transformation.

---

## 2. Why Normalization Speeds Up Optimization

When input features live on dramatically different scales (for example, $x_1 \in [1, 1000]$ while $x_2 \in [0, 1]$), the cost surface $J(w, b)$ becomes **elongated and narrow**.

* **Unnormalized contours:** Gradient descent oscillates back and forth across steep directions, forcing a small learning rate $\alpha$ and many iterations.
* **Normalized contours:** Features share comparable variance, making $J$ more symmetric/spherical so gradient descent can take larger, more direct steps toward the minimum.

### Practical Rule of Thumb
* **Different scales across features:** Normalization is strongly beneficial.
* **Already similar scales** (e.g., $x_1 \in [0, 1]$, $x_2 \in [-1, 1]$, $x_3 \in [1, 2]$): Less critical, though normalizing rarely hurts.
