# Exponentially Weighted Averages

## 1. Definition and Recurrence

**Exponentially weighted averages** (also called exponentially weighted moving averages in statistics) smooth noisy sequences to reveal underlying trends. Starting from $V_0 = 0$, the update rule for a series $\theta_1, \theta_2, \dots$ is:

```math
V_t = \beta V_{t-1} + (1 - \beta) \theta_t
```

In the London daily temperature example (e.g., $\theta_1 = 40^\circ\text{F}$, $\theta_2 = 49^\circ\text{F}$, $\theta_{180} = 60^\circ\text{F}$), $\beta = 0.9$ gives:

```math
V_t = 0.9 V_{t-1} + 0.1 \theta_t
```

---

## 2. Effective Window Length and Choosing $\beta$

Intuitively, $V_t$ averages roughly over the preceding $\frac{1}{1 - \beta}$ observations:

| $\beta$ Value | Approximate Window | Behavior on Temperature Data |
| :--- | :--- | :--- |
| $0.98$ | $\approx 50$ days | Very smooth curve, but shifted further right (higher latency / slower adaptation). |
| $0.9$ | $\approx 10$ days | Balanced trade-off between smoothing noise and tracking seasonal shifts. |
| $0.5$ | $\approx 2$ days | Adapts quickly to changes, but much noisier and more sensitive to outliers. |

---

## 3. Practical Takeaway

* Larger $\beta$ (closer to $1$) puts more weight on past history $V_{t-1}$ and less on the current observation $\theta_t$, producing smoother curves with more lag.
* Smaller $\beta$ reacts faster to recent changes at the cost of higher variance.
* This recurrence forms the building block for faster neural network optimizers covered next.
