# Adam Optimization Algorithm

## 1. Overview

**Adam** (Adaptive Moment Estimation) combines **momentum** (exponentially weighted average of gradients, or first moment) with **RMSprop** (exponentially weighted average of squared gradients, or second moment). It generalizes well across a wide range of deep learning architectures.

---

## 2. Algorithm and Implementation

Initialize first- and second-moment accumulators to zeros matching the shapes of $W$ and $b$:

```text
v_dW = 0, s_dW = 0, v_db = 0, s_db = 0
```

On iteration $t$:

1. Compute $dW, db$ using the current mini-batch.
2. Update momentum (first moment) estimates:

```math
v_{dW} = \beta_1 v_{dW} + (1 - \beta_1) dW, \qquad v_{db} = \beta_1 v_{db} + (1 - \beta_1) db
```

3. Update RMSprop (second moment) estimates (element-wise squaring):

```math
s_{dW} = \beta_2 s_{dW} + (1 - \beta_2) dW^2, \qquad s_{db} = \beta_2 s_{db} + (1 - \beta_2) db^2
```

4. Apply bias correction:

```math
\begin{aligned}
v_{dW}^{\text{corrected}} &= \frac{v_{dW}}{1 - \beta_1^t}, & v_{db}^{\text{corrected}} &= \frac{v_{db}}{1 - \beta_1^t} \\
s_{dW}^{\text{corrected}} &= \frac{s_{dW}}{1 - \beta_2^t}, & s_{db}^{\text{corrected}} &= \frac{s_{db}}{1 - \beta_2^t}
\end{aligned}
```

5. Update parameters:

```math
\begin{aligned}
W &:= W - \alpha \frac{v_{dW}^{\text{corrected}}}{\sqrt{s_{dW}^{\text{corrected}}} + \varepsilon} \\
b &:= b - \alpha \frac{v_{db}^{\text{corrected}}}{\sqrt{s_{db}^{\text{corrected}}} + \varepsilon}
\end{aligned}
```

---

## 3. Hyperparameter Choices

| Hyperparameter | Typical Default | Role |
| :--- | :--- | :--- |
| $\alpha$ | Needs tuning | Learning rate; primary hyperparameter to search over. |
| $\beta_1$ | $0.9$ | Decay rate for first moment ($dW$, $db$ / momentum). |
| $\beta_2$ | $0.999$ | Decay rate for second moment ($dW^2$, $db^2$ / RMSprop). |
| $\varepsilon$ | $10^{-8}$ | Numerical stability constant; rarely needs tuning. |
