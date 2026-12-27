# Learning Rate Decay

## 1. Why Decay the Learning Rate?

With mini-batch gradient descent (e.g., batch size $64$ or $128$), updates remain somewhat noisy near a minimum. A fixed learning rate $\alpha$ can cause the parameters to keep wandering around the optimum instead of settling tightly.

**Learning rate decay** gradually lowers $\alpha$ over training:

* **Early epochs:** Larger $\alpha$ supports fast initial progress.
* **Later epochs:** Smaller $\alpha$ shrinks step sizes so oscillations tighten around the minimum.

---

## 2. Standard Decay Formula and Example

A common schedule indexed by `epoch_num` (one pass through the dataset) is:

```math
\alpha = \frac{1}{1 + \mathrm{decay} \cdot \mathrm{epoch}} \, \alpha_0
```

With $\alpha_0 = 0.2$ and `decay_rate = 1`:

| Epoch | $\alpha$ |
| :--- | :--- |
| $1$ | $0.1$ |
| $2$ | $0.067$ |
| $3$ | $0.05$ |
| $4$ | $0.04$ |

---

## 3. Alternative Schedules and Practical Notes

* **Exponential decay:** $\alpha = 0.95^{\mathrm{epoch}} \cdot \alpha_0$
* **Inverse square-root decay:** $\alpha = \frac{k}{\sqrt{\mathrm{epoch}}} \cdot \alpha_0$ or $\alpha = \frac{k}{\sqrt{t}} \cdot \alpha_0$ (where $t$ is the mini-batch index)
* **Discrete staircase:** Step $\alpha$ down in fixed intervals (e.g., halving every few epochs)
* **Manual decay:** Adjusting $\alpha$ by hand while monitoring long-running training jobs (practical only for a few runs)

In practice, tuning a good constant $\alpha$ often has the biggest impact first, while learning rate decay is a secondary refinement once the baseline converges cleanly.
