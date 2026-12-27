# Bias Correction in Exponentially Weighted Averages

## 1. Why the Initial Estimate Is Biased Low

Starting an exponentially weighted average from $V_0 = 0$ underestimates early values—especially when $\beta$ is close to $1$ (such as $\beta = 0.98$). For the London temperature example with $\theta_1 \approx 40^\circ\text{F}$:

```math
\begin{aligned}
V_1 &= 0.98 V_0 + 0.02 \theta_1 = 0.02 \theta_1 \approx 0.8 \\
V_2 &= 0.98 V_1 + 0.02 \theta_2 = 0.0196 \theta_1 + 0.02 \theta_2
\end{aligned}
```

Because the weights on $\theta_1$ and $\theta_2$ sum to only $0.0396$ (far less than $1$), the unadjusted curve starts well below the true trend (the purple curve lagging below the green curve).

---

## 2. Bias Correction Formula

Replace $V_t$ with the bias-corrected estimate:

```math
\frac{V_t}{1 - \beta^t}
```

For $t = 2$ and $\beta = 0.98$:

```math
1 - \beta^2 = 1 - (0.98)^2 = 0.0396
```

```math
\frac{V_2}{1 - \beta^2} = \frac{0.0196 \theta_1 + 0.02 \theta_2}{0.0396}
```

Dividing by $1 - \beta^t$ normalizes the weights so they form a proper convex average during the warm-up phase.

---

## 3. Behavior Over Time and Practical Usage

* **Large $t$:** As $t$ grows, $\beta^t \to 0$, so $1 - \beta^t \to 1$ and the corrected and uncorrected curves overlap.
* **In deep learning optimizers:** Many implementations skip explicit bias correction once warm-up is short, whereas algorithms like Adam explicitly include it to stabilize early updates.
