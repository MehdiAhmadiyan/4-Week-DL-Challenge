# Normalizing Activations in a Network (Batch Norm)

## 1. From Input Normalization to Hidden Layers

Normalizing input features $X$ (subtracting mean $\mu$ and dividing by variance $\sigma^2$) rounds out elongated cost contours and speeds up optimization. In deeper networks, parameters in later layers (such as $W^{[3]}, b^{[3]}$) depend on activations from earlier layers.

**Batch normalization** (Batch Norm, introduced by Ioffe and Szegedy) applies normalization inside hidden layers—typically to the pre-activations $z^{[l]}$ rather than post-activations $a^{[l]}$—to make training faster, stabilize gradients, and widen the range of hyperparameters that work well.

---

## 2. Batch Norm Equations (Per Layer)

Given intermediate values $z^{(1)}, \dots, z^{(m)}$ for a mini-batch at layer $l$ (omitting $[l]$ for brevity):

```math
\begin{aligned}
\mu &= \frac{1}{m} \sum_{i=1}^{m} z^{(i)} \\
\sigma^2 &= \frac{1}{m} \sum_{i=1}^{m} (z^{(i)} - \mu)^2 \\
z_{\text{norm}}^{(i)} &= \frac{z^{(i)} - \mu}{\sqrt{\sigma^2 + \varepsilon}} \\
\tilde{z}^{(i)} &= \gamma \, z_{\text{norm}}^{(i)} + \beta
\end{aligned}
```

Use $\tilde{z}^{\[l](i)}$ in place of $z^{\[l](i)}$ for subsequent computations in the network.

---

## 3. Role of $\gamma$, $\beta$, and $\varepsilon$

* **Numerical stability ($\varepsilon$):** Prevents division by zero if $\sigma^2$ is very small.
* **Learnable scale and shift ($\gamma, \beta$):** Updated alongside network weights by gradient descent, Momentum, RMSprop, or Adam. They let the network keep any mean or variance it needs—for instance, preserving nonlinearity in `sigmoid` or `tanh` instead of forcing all values into the linear middle region.
* **Identity recovery:** If $\gamma = \sqrt{\sigma^2 + \varepsilon}$ and $\beta = \mu$, then $\tilde{z}^{(i)} = z^{(i)}$, so the layer can recover the unnormalized values if beneficial.
