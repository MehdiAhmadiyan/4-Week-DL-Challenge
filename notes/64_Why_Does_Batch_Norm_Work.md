# Why Does Batch Norm Work?

## 1. Normalizing Hidden Activations

Just as normalizing input features $X$ speeds up optimization by making loss contours less elongated, **Batch Norm** stabilizes the distributions of intermediate pre-activations $z^{[l]}$ inside hidden layers so gradients behave more consistently.

---

## 2. Reducing Covariate Shift Across Layers

**Covariate shift** occurs when the input distribution to a model changes (for example, a cat detector trained mostly on black cats evaluated on colored cats), requiring re-adaptation even if the underlying mapping stays similar.

In a deep neural network, each layer $l$ receives activations from earlier layers. As parameters in layers $1, \dots, l-1$ update, the distribution of $z^{[l]}$ shifts continuously:

* Batch Norm anchors the mean and variance of $z^{[l]}$ (or scales/shifts them to the distribution governed by $\gamma^{[l]}$ and $\beta^{[l]}$).
* This weakens tight coupling between early and later layers, giving deeper parameters a steadier target distribution to learn from.

---

## 3. Slight Regularization Effect

Because $\mu$ and $\sigma^2$ are estimated on each mini-batch $X^{\{t\}}$ rather than the entire dataset:

* The normalization adds small multiplicative and additive noise to $\tilde{z}^{[l]}$, somewhat analogous to **dropout**.
* Downstream units cannot over-rely on any single hidden unit, producing a mild regularization effect.
* **Batch-size nuance:** Larger mini-batches (e.g., $512$ vs. $64$) have less noisy statistics, so this regularization effect weakens.
* Treat Batch Norm primarily as an optimization and stabilization technique; pair it with dropout if stronger regularization is needed.
