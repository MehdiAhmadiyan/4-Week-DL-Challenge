# Understanding Mini-Batch Gradient Descent

## 1. Cost Curves: Batch vs. Mini-Batch

* **Batch gradient descent:** Each update processes the full dataset, so cost $J$ should decrease monotonically on almost every iteration (an upward jump usually signals a bug or a learning rate $\alpha$ that is too large).
* **Mini-batch gradient descent:** Plotting $J^{\{t\}}$ (computed on mini-batch $(X^{\{t\}}, Y^{\{t\}})$) against mini-batch index $t$ shows a **noisy downward trend**. Oscillations happen because some mini-batches are easier or harder (e.g., containing noisier or mislabeled examples) than others.

---

## 2. Extremes and the Sweet Spot

| Regime | Mini-Batch Size | Characteristics |
| :--- | :--- | :--- |
| **Batch GD** | $m$ | Low noise and direct progress, but each iteration is too slow when $m$ is large. |
| **Stochastic GD (SGD)** | $1$ | Fast per-example updates, but very noisy (often oscillates around the minimum) and loses most vectorization speedup. |
| **Mini-batch GD** | $1 < \text{size} < m$ | Best practical speed: retains strong vectorization while updating parameters frequently. |

---

## 3. Guidelines for Choosing Mini-Batch Size

* **Small training sets ($m \le 2000$):** Batch gradient descent is usually fine.
* **Typical sizes (powers of 2):** Common choices are $64$ ($2^6$), $128$ ($2^7$), $256$ ($2^8$), and $512$ ($2^9$), with $1024$ ($2^{10}$) occasionally used. Powers of 2 often align better with hardware/memory layouts.
* **Memory constraint:** Ensure $(X^{\{t\}}, Y^{\{t\}})$ fits comfortably inside CPU/GPU memory; exceeding memory causes throughput to drop sharply.
* **Hyperparameter tuning:** Treat mini-batch size as a tunable hyperparameter and test a few powers of 2 to find the fastest convergence.
