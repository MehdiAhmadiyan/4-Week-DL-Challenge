# Batch Norm at Test Time

## 1. Why Test Time Needs a Different Estimate

During training, **Batch Norm** computes $\mu$ and $\sigma^2$ across all $m$ examples in the current mini-batch:

```math
\begin{aligned}
\mu &= \frac{1}{m} \sum_{i=1}^{m} z^{(i)} \\
\sigma^2 &= \frac{1}{m} \sum_{i=1}^{m} (z^{(i)} - \mu)^2 \\
z_{\text{norm}}^{(i)} &= \frac{z^{(i)} - \mu}{\sqrt{\sigma^2 + \varepsilon}} \\
\tilde{z}^{(i)} &= \gamma \, z_{\text{norm}}^{(i)} + \beta
\end{aligned}
```

At **test time**, predictions are often made one example at a time (or on small batches), so computing a fresh mini-batch mean and variance is either undefined or meaningless.

---

## 2. Estimating $\mu$ and $\sigma^2$ via Exponentially Weighted Averages

To handle inference cleanly, maintain running estimates of $\mu$ and $\sigma^2$ for each layer across training mini-batches using an **exponentially weighted average** (just like tracking a moving average of per-batch statistics).

At test time, freeze those learned/running estimates and apply the same normalization formula:

```math
\begin{aligned}
z_{\text{norm}} &= \frac{z - \mu_{\text{running}}}{\sqrt{\sigma_{\text{running}}^2 + \varepsilon}} \\
\tilde{z} &= \gamma \, z_{\text{norm}} + \beta
\end{aligned}
```

---

## 3. Practical Notes

* **Running average vs. full pass:** Tracking an exponentially weighted average during training is the standard default; in principle, you could also pass the entire training set through the frozen network at the end to compute $\mu$ and $\sigma^2$.
* **Framework defaults:** Deep learning libraries typically track and apply these test-time statistics automatically once the model is switched to evaluation/inference mode.
