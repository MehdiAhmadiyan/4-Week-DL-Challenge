# Gradient Descent with Momentum

## 1. Why Momentum?

On elongated cost contours (where learning should be slower vertically to damp oscillations and faster horizontally toward the minimum), standard gradient descent zig-zags back and forth, limiting how large a learning rate $\alpha$ you can safely use.

**Gradient descent with momentum** computes an exponentially weighted average of gradients and uses that smoothed velocity to update parameters.

---

## 2. Algorithm and Implementation

Initialize velocity accumulators to zero matrices/vectors matching $W$ and $b$:

```text
v_dW = 0, v_db = 0
On iteration t:
    Compute dW, db on the current mini-batch (or full batch)
    v_dW = beta * v_dW + (1 - beta) * dW
    v_db = beta * v_db + (1 - beta) * db
    W = W - alpha * v_dW
    b = b - alpha * v_db
```

### Physics Intuition
* $dW, db$ act like **acceleration**, pushing updates along the slope.
* $v_{dW}, v_{db}$ act like **velocity**, averaging out opposing vertical oscillations while reinforcing consistent horizontal motion.
* $\beta$ acts like **friction**, preventing unbounded acceleration.

---

## 3. Hyperparameters and Practical Notes

* **Default $\beta$:** $0.9$ (roughly averaging the last $\sim 10$ gradient steps) is a strong starting point.
* **Bias correction:** Usually omitted in practice because after about $10$ iterations the moving average has warmed up.
* **Alternative convention:** Some references write $v_{dW} = \beta v_{dW} + dW$ (omitting $1 - \beta$). Both work, though omitting $1 - \beta$ scales $v_{dW}$ by $\frac{1}{1-\beta}$, meaning the effective $\alpha$ tuning shifts when $\beta$ changes.
