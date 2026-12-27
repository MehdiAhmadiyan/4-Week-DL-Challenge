# Understanding Exponentially Weighted Averages

## 1. Expanding the Recurrence

Starting from the update rule:

```math
V_t = \beta V_{t-1} + (1 - \beta) \theta_t
```

Setting $\beta = 0.9$ and unrolling $V_{100}$ backward reveals an exponentially decaying weighted sum of past observations:

```math
\begin{aligned}
V_{100} &= 0.1 \theta_{100} + 0.9 V_{99} \\
&= 0.1 \theta_{100} + 0.1(0.9)\theta_{99} + 0.1(0.9)^2 \theta_{98} + 0.1(0.9)^3 \theta_{97} + \dots
\end{aligned}
```

Multiplying each $\theta_t$ by an exponentially decaying weight envelope and summing produces $V_{100}$. Up to bias correction (covered next), the weights sum to approximately $1$.

---

## 2. Intuition for the $\frac{1}{1-\beta}$ Window

Using $\varepsilon = 1 - \beta$, the decay factor satisfies:

```math
(1 - \varepsilon)^{1/\varepsilon} \approx \frac{1}{e} \approx 0.35
```

* **$\beta = 0.9$ ($\varepsilon = 0.1$):** $(0.9)^{10} \approx 0.35 \approx \frac{1}{e}$, so weights remain substantial for roughly $10$ days before decaying sharply.
* **$\beta = 0.98$ ($\varepsilon = 0.02$):** $(0.98)^{50} \approx \frac{1}{e}$, corresponding to roughly $50$ days of effective averaging.

This rule of thumb explains why larger $\beta$ yields smoother curves with greater lag.

---

## 3. Memory-Efficient Implementation

Rather than allocating separate variables $V_0, V_1, V_2, \dots$ or storing a sliding buffer of the last $N$ values, overwrite a single scalar/vector in place:

```text
V := 0
Repeat {
    Get next theta_t
    V := beta * V + (1 - beta) * theta_t
}
```

* **Advantages:** Minimal memory (a single variable), simple one-line update, and low compute overhead.
* **Trade-off:** An explicit moving window over the exact last $10$ or $50$ entries can be slightly more accurate, but costs more memory and implementation complexity.
