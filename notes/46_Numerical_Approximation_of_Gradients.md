# Numerical Approximation of Gradients

## 1. Two-Sided vs. One-Sided Finite Differences

Before implementing full gradient checking for backpropagation, we can approximate the derivative $g(\theta) = f'(\theta)$ numerically using a **two-sided difference** around $\theta$:

```math
\frac{f(\theta + \varepsilon) - f(\theta - \varepsilon)}{2\varepsilon} \approx g(\theta)
```

Compared to a **one-sided difference**, $\frac{f(\theta + \varepsilon) - f(\theta)}{\varepsilon}$, the two-sided quotient uses points on both sides of $\theta$, giving a substantially more accurate estimate at roughly twice the computational cost.

---

## 2. Worked Example: $f(\theta) = \theta^3$ at $\theta = 1$

Let $\varepsilon = 0.01$, so $\theta - \varepsilon = 0.99$ and $\theta + \varepsilon = 1.01$:

* **Analytical derivative:** $g(\theta) = 3\theta^2 \implies g(1) = 3$.
* **Two-sided approximation:**

```math
\frac{(1.01)^3 - (0.99)^3}{2(0.01)} = 3.0001 \qquad (\text{error} = 0.0001)
```

* **One-sided approximation (for comparison):** $\approx 3.0301$ ($\text{error} = 0.03$).

---

## 3. Asymptotic Error Order

As $\varepsilon \to 0$, the formal derivative is:

```math
f'(\theta) = \lim_{\varepsilon \to 0} \frac{f(\theta + \varepsilon) - f(\theta - \varepsilon)}{2\varepsilon}
```

* **Two-sided difference error:** $O(\varepsilon^2)$ (e.g., $0.01^2 = 0.0001$).
* **One-sided difference error:** $O(\varepsilon)$ (e.g., $0.01$).

Because $\varepsilon$ is small, $O(\varepsilon^2)$ is far tighter, making the two-sided formula the standard choice for gradient checking.
