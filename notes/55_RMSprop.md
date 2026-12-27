# RMSprop

## 1. Intuition: Per-Dimension Scaling

On elongated loss contours—where oscillations are large along one direction (illustrated as $b$ or a subset of weights) and progress should stay fast along another (illustrated as $w$)—standard gradient descent is forced to use a small learning rate $\alpha$.

**RMSprop** (Root Mean Square prop) addresses this by maintaining an exponentially weighted average of **squared gradients** for each parameter direction:

* Directions with steep, oscillating gradients accumulate a **larger** $S$, dividing the update by a larger square root and damping oscillations.
* Directions with gentler gradients accumulate a **smaller** $S$, allowing comparatively faster movement.

---

## 2. Algorithm and Implementation

Initialize accumulators to zero matrices/vectors matching $W$ and $b$:

```text
S_dW = 0, S_db = 0
On iteration t:
    Compute dW, db on the current mini-batch
    S_dW = beta_2 * S_dW + (1 - beta_2) * (dW ** 2)
    S_db = beta_2 * S_db + (1 - beta_2) * (db ** 2)
    W := W - alpha * dW / (sqrt(S_dW) + epsilon)
    b := b - alpha * db / (sqrt(S_db) + epsilon)
```

Here, $(\cdot)^2$ is element-wise squaring, and $\beta_2$ is distinct from the momentum hyperparameter $\beta$ so they can be tuned independently.

---

## 3. Numerical Stability and Practical Notes

* **Epsilon term:** Adding a small constant (commonly $\varepsilon = 10^{-8}$) inside the denominator prevents division by zero or numerical instability when $S_{dW}$ or $S_{db}$ is very small.
* **Larger effective learning rate:** Damping oscillations along steep axes often permits a larger $\alpha$, speeding up convergence.
* **Next step:** Combining momentum's velocity smoothing with RMSprop's adaptive scaling leads directly to the **Adam** optimization algorithm.
