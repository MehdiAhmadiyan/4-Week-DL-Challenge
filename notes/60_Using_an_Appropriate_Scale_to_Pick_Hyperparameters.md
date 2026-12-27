# Using an Appropriate Scale to Pick Hyperparameters

## 1. When Linear Uniform Sampling Works

Uniform random sampling over a linear range is reasonable when values have similar relative sensitivity across the interval:

* **Hidden units ($n^{[l]}$):** e.g., sampling integers or numbers uniformly between $50$ and $100$.
* **Number of layers ($L$):** e.g., sampling from a small discrete set such as $\{2, 3, 4\}$.

---

## 2. Logarithmic Scale Sampling (e.g., Learning Rate $\alpha$)

For a hyperparameter like the learning rate $\alpha \in [0.0001, 1]$, linear uniform sampling puts roughly $90\%$ of samples in $[0.1, 1]$ and leaves only $10\%$ for $[0.0001, 0.1]$. Instead, sample uniformly on a **log scale** between $10^a$ and $10^b$:

```math
a = \log_{10}(\text{low}), \qquad b = \log_{10}(\text{high})
```

```math
r \sim \mathrm{Uniform}(a, b), \qquad \alpha = 10^r
```

For $\alpha \in [10^{-4}, 10^0]$:

```python
r = -4 * np.random.rand()
alpha = 10 ** r
```

---

## 3. Sampling Exponentially Weighted Average Parameters ($\beta$)

When tuning $\beta$ across $[0.9, 0.999]$, sensitivity is highly nonlinear near $1$: moving $\beta$ from $0.9$ to $0.9005$ barely changes the window ($\approx 10$), whereas moving from $0.999$ to $0.9995$ shifts the effective window from $\approx 1000$ to $\approx 2000$.

Sample $1 - \beta$ on a **log scale** instead:

```math
1 - \beta \in [0.001, 0.1] = [10^{-3}, 10^{-1}]
```

```math
r \sim \mathrm{Uniform}(-3, -1), \qquad \beta = 1 - 10^r
```

This allocates resolution evenly across orders of magnitude of the averaging window $\frac{1}{1 - \beta}$. Even if a hyperparameter uses a less-than-ideal scale initially, coarse-to-fine search can still refine the most promising region.
