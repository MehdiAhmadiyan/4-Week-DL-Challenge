# Gradient Checking

## 1. Flattening Parameters and Gradients

To verify backpropagation numerically across an $L$-layer neural network, reshape and concatenate all parameter matrices and vectors into a single flat vector $\theta$:

```math
W^{[1]}, b^{[1]}, \dots, W^{[L]}, b^{[L]} \longrightarrow \theta
```

so the cost function can be written as $J(\theta)$. Using the exact same ordering, reshape and concatenate the corresponding gradients into a vector $d\theta$ of the same dimension:

```math
dW^{[1]}, db^{[1]}, \dots, dW^{[L]}, db^{[L]} \longrightarrow d\theta
```

The goal of **gradient checking** (grad check) is to verify whether $d\theta$ actually matches $\nabla_\theta J(\theta)$.

---

## 2. Two-Sided Numerical Gradient Approximation

For each coordinate $i$, nudge $\theta_i$ by $+\varepsilon$ and $-\varepsilon$ while holding all other entries fixed, then compute the two-sided finite difference:

```math
d\theta_{\text{approx}}[i] = \frac{J(\theta_1, \theta_2, \dots, \theta_i + \varepsilon, \dots) - J(\theta_1, \theta_2, \dots, \theta_i - \varepsilon, \dots)}{2\varepsilon}
```

Each entry $d\theta_{\text{approx}}[i]$ should approximately equal $d\theta[i] = \frac{\partial J}{\partial \theta_i}$.

---

## 3. Relative Difference Metric and Thresholds

Compare the full vectors $d\theta_{\text{approx}}$ and $d\theta$ using the normalized Euclidean distance ratio:

```math
\text{difference} = \frac{\|d\theta_{\text{approx}} - d\theta\|_2}{\|d\theta_{\text{approx}}\|_2 + \|d\theta\|_2}
```

*(Note the denominator uses the sum of the two norms—not the norm of a sum—so the ratio stays well-scaled even if gradients are very small or very large.)*

With $\varepsilon = 10^{-7}$:

| Ratio Range | Interpretation | Action |
| :--- | :--- | :--- |
| $\approx 10^{-7}$ or smaller | Great | Backpropagation gradient computation is very likely correct. |
| $\approx 10^{-5}$ | Borderline | Inspect individual components to ensure no large discrepancies exist. |
| $\ge 10^{-3}$ | Concerning | Likely bug in forward/backward propagation; inspect per-index mismatches. |
